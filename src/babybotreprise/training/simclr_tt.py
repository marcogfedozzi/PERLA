import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


from torchrl.envs.transforms import CatTensors
from functools import partial

from typing import Dict, Optional, List, Tuple

#from torchrl.envs.transforms import RenameTransform

from typing import Type
import copy
from babybotreprise.training.utils import _LightningModule
import logging


"""
Look here https://pytorch.org/docs/stable/optim.html#weight-averaging-swa-and-ema
for a torch lib implementation of EMA
"""

# utils
@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return tensor

    world_size = torch.distributed.get_world_size()
    if world_size == 1:
        return tensor
    
    tensors_gather = [torch.empty_like(tensor) for _ in range(world_size)]

    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    return torch.cat(tensors_gather, dim=0)

class _LossModule(nn.Module):
    def __init__(self, temperature: float):
        super().__init__()

        self.T = temperature

class SimCLR_TT_Loss(_LossModule):
    """ SimCLR-TT code from https://github.com/trieschlab/CLTT/tree/release
    Schneider, Felix, et al. "Contrastive learning through time." SVRHM 2021 Workshop@ NeurIPS. 2021.
    """

    def __init__(self, batch_size, temperature, num_negatives, is_bidirectional: bool = True, parent_module: Optional[_LightningModule] = None):
        """Initialize the SimCLR_TT_Loss class"""
        super().__init__(temperature)

        self.sim_func = lambda x: F.cosine_similarity(x[:, None], x[None, :], dim=-1)
        self._parent = parent_module

        self.batch_size = batch_size

        self.mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        #self.sim_func = sim_func

        self.num_negatives = num_negatives

        if self.num_negatives is not None and self.num_negatives > 0:
            assert self.num_negatives < 2*batch_size-1, f"num_negatives must be smaller than 2*batch_size-1. Got {num_negatives} over {2*batch_size-1}" 
            self._get_negative_samples = partial(self._pick_N_negative_samples, num_negatives=self.num_negatives)
        else:
            self._get_negative_samples = lambda x: x

        self.is_bidirectional = is_bidirectional

        if self.is_bidirectional:
            self.N = 2 * self.batch_size
            self._get_positive_samples = self._cat_positive_samples
        else:
            self.N = batch_size
            self._get_positive_samples = lambda sim: torch.diag(sim, self.batch_size)

    
    def _pick_N_negative_samples(self, negative_samples, num_negatives):
         # if we specify N negative samples: do random permutation of negative sample losses,
        # such that we do consider different positions in the batch
        negative_samples = torch.take_along_dim(
            negative_samples, torch.rand(*negative_samples.shape).argsort(dim=1), dim=1)
        # cut off array to only consider N_negative samples per positive pair
        negative_samples = negative_samples[:, :num_negatives]
        # so what we are doing here is basically using the batch to sample N negative
        # samples.

    def _cat_positive_samples(self, sim):

        # get the entries corresponding to the positive pairs (note that self x self is excluded
        # by the mask and not picked up here)
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)

        return torch.cat((sim_i_j, sim_j_i), dim=0).reshape(self.N, 1)

    def mask_correlated_samples(self, batch_size):
        """
        mask_correlated_samples takes the int batch_size
        and returns an torch tensor of size [2*batchsize, 2*batchsize]
        which masks the entries that are the same image or
        the corresponding positive contrast
        """
        mask = torch.ones(2 * batch_size, 2 * batch_size, dtype=torch.bool)
        mask = mask.fill_diagonal_(0)

        # fill off-diagonals corresponding to positive samples
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def forward(self, x, x_pair):
        """
        Given a positive pair, we treat the other 2(N - 1)
        augmented examples within a minibatch as negative examples.
        to control for negative samples we just cut off losses
        """

        z = torch.cat((x, x_pair), dim=0)

        sim = self.sim_func(z) / self.T

        positive_samples = self._get_positive_samples(sim)

        # we take all of the negative samples
        negative_samples = sim[self.mask].reshape(self.N, -1)

        negative_samples = self._get_negative_samples(negative_samples)
           
        # the following is more or less a trick to reuse the cross-entropy function for the loss
        # Think of the loss as a multi-class problem and the label is 0
        # such that only the positive similarities are picked for the numerator
        # and everything else is picked for the denominator in cross-entropy
        labels = torch.zeros(self.N, device=positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= self.N
    
        return loss
    
class MoCo_TT_Loss(_LossModule):
    """https://github.com/facebookresearch/moco/blob/main/moco/builder.py"""

    def __init__(self, embedding_size, temperature, queue_size: int = 65536):

        super().__init__(temperature)

        self.criterion = nn.CrossEntropyLoss(reduction="mean")

        self.C = embedding_size
        self.K = queue_size

        self.register_buffer("queue", torch.randn(self.C, self.K))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        self.queue:     torch.Tensor = F.normalize(self.queue, dim=1)
        self.queue_ptr: torch.Tensor


    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        # gather keys before updating queue
        #keys = concat_all_gather(keys)
        keys = concat_all_gather(keys)

        batch_size = keys.shape[0]

        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0  # for simplicity

        # replace the keys at ptr (dequeue and enqueue)
        self.queue[:, ptr : ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K  # move pointer

        self.queue_ptr[0] = ptr

    def forward(self, x_q, x_k):
        """
        Input:
            x_q: a batch of query images
            x_k: a batch of key images
        Output:
            logits, targets
        """

        # compute logits
        # Einstein sum is more intuitive
        # positive logits: Nx1
        l_pos = torch.einsum("nc,nc->n", [x_q, x_k]).unsqueeze(-1)
        # negative logits: NxK
        l_neg = torch.einsum("nc,ck->nk", [x_q, self.queue.clone().detach()])

        # logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)

        # apply temperature
        logits /= self.T

        # labels: N, positive key indicators
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=x_q.device)

        # dequeue and enqueue
        # TODO: change the collection strategy here referring to the trainer one in the LitModule
        self._dequeue_and_enqueue(x_k)

        return self.criterion(logits, labels)
    

class _Lit_SimCLR_TT(_LightningModule):
    def __init__(self, 
                 loss: _LossModule,
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
                 optimizer: Type[torch.optim.Optimizer],
                 **kwargs):

        super().__init__(optimizer=optimizer,
                         lr_scheduler=lr_scheduler)

        self.save_hyperparameters(
            {"optimizer": optimizer, "lr_scheduler": lr_scheduler}, 
            ignore=["loss"])

        self.loss = loss
    
    def setup(self, stage):

        if self.trainer.world_size > 1:
            logging.info("Running in DDP mode - activating all_gather for SimCLR_TT")

            self._shuffle_batch = self._batch_shuffle_ddp
            self._unshuffle_batch = self._batch_unshuffle_ddp
        else:
            self._shuffle_batch = self._batch_shuffle_local
            self._unshuffle_batch = self._batch_unshuffle_local

        return super().setup(stage)

    @classmethod
    @torch.no_grad()
    def set_batch_size(cls, x: TensorDict, batch_size: int):
        x.batch_size = batch_size
        x["input"].batch_size = batch_size

    @torch.no_grad()
    def _batch_shuffle_local(self, x):
        """
        Batch shuffle, for making use of BatchNorm.
        *** Only support single GPU. ***
        # NOTE: this works identically to the DDP version, but rewritten to avoid unnecessary
        # all_gather calls, which would be no-ops in single GPU mode.
        """
        batch_size = x.shape[0]

        # random shuffle index
        idx_shuffle = torch.randperm(batch_size).to(self.device)

        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)

        # shuffled index for this gpu
        return x[idx_shuffle], idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle_local(self, x, idx_unshuffle):
        """
        Undo batch shuffle.
        *** Only support single GPU. ***
        """
        return x[idx_unshuffle]
    
    @torch.no_grad()
    def _batch_shuffle_ddp(self, x):
        """
        Batch shuffle, for making use of BatchNorm.
        *** Only support DistributedDataParallel (DDP) model. ***
        """
        # gather from all gpus
        batch_size_this = x.shape[0]
        x_gather = self.all_gather(x, sync_grads=False)
        self.set_batch_size(x_gather, [batch_size_this*self.trainer.world_size,])
        batch_size_all = x_gather.shape[0]
        

        num_acc = batch_size_all // batch_size_this

        # random shuffle index
        idx_shuffle = torch.randperm(batch_size_all).to(self.device)

        # broadcast to all gpus
        
        self.trainer.strategy.broadcast(idx_shuffle, src=0)

        # index for restoring
        idx_unshuffle = torch.argsort(idx_shuffle)

        # shuffled index for this gpu
        acc_idx = self.trainer.global_rank
        idx_this = idx_shuffle.view(num_acc, -1)[acc_idx]

        return x_gather[idx_this], idx_unshuffle
    

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x, idx_unshuffle):
        """
        Undo batch shuffle.
        *** Only support DistributedDataParallel (DDP) model. ***
        """
        # gather from all gpus
        batch_size_this = x.shape[0]
        x_gather = self.all_gather(x, sync_grads=False)
        self.set_batch_size(x_gather, [batch_size_this*self.trainer.world_size,])

        batch_size_all = x_gather.shape[0]

        num_acc = batch_size_all // batch_size_this

        # restored index for this gpu
        acc_idx = self.trainer.global_rank
        idx_this = idx_unshuffle.view(num_acc, -1)[acc_idx]

        return x_gather[idx_this]

    @property
    def is_training(self):
        try :
            return self.trainer.training
        except RuntimeError:
            return False
        
    def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Debug
        z = torch.cat((x[("embedding", "zq")], x[("embedding", "zk")]), dim=0).detach()
        sim = F.cosine_similarity(z[:, None], z[None, :], dim=-1)
        positive_samples = self.loss._get_positive_samples(sim)
        negative_samples = sim[self.loss.mask].reshape(self.loss.N, -1)
        _d = {
            "pos_cs_mean": torch.mean(positive_samples).item(),
            "pos_cs_std": torch.std(positive_samples).item(),
            "neg_cs_mean": torch.mean(negative_samples).item(),
            "neg_cs_std": torch.std(negative_samples).item(),
        }
        """

        return self.loss(x[("embedding", "zq")], x[("embedding", "zk")]), {}
    
    def _step_return(self, loss, batch):
        return {"loss": loss, 
                "features_q": batch[("embedding", "zq")].detach(),
                "features_k": batch[("embedding", "zk")].detach()
                }

    def forward(self, x: TensorDict) -> TensorDict:
        raise NotImplementedError("Using non implemented forward method")
    
def get_eye_encoder(vis_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
                        dominant_eye: str = "left", suffix="q") -> List[TensorDictModule]:
        
    H = "h"+suffix
    Z = "z"+suffix

    if module_wrapper is None:
        module_wrapper = lambda x: x

    if dominant_eye not in ["left", "right"]:
        eyes_encoder = [
            CatTensors(in_keys=[("input", "eye_left"), ("input", "eye_right")], out_key=("input", "eyes"), del_keys=False),
            TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eyes")], out_keys=[("embedding", H)]),
        ]
    else:
        eyes_encoder = [
            TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eye_"+dominant_eye)], out_keys=[("embedding", H)]),
        ]
    
    eyes_encoder.append(
            TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
        )
    
    return eyes_encoder

def get_ppc_encoder(ppc_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
                        ppc_key: str = "qpos", suffix="q") -> List[TensorDictModule]:
        
    H = "h"+suffix
    Z = "z"+suffix

    if module_wrapper is None:
        module_wrapper = lambda x: x

    ppc_encoder_modules = [
            TensorDictModule(module_wrapper(ppc_encoder), in_keys=[("input", ppc_key)], out_keys=[("embedding", H)]),
            TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
        ]
    
    return ppc_encoder_modules

@torch.no_grad()
def set_td_batchsize(td: TensorDict, batch_size: int):

    td.batch_size = batch_size

    for k, v in td.items():
        if isinstance(v, TensorDict):
            set_td_batchsize(v, batch_size)


class _Lit_SimCLR_TT_Twin(_Lit_SimCLR_TT):
    
    def __init__(self, 
                 loss: _LossModule,
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
                 optimizer: Type[torch.optim.Optimizer],
                 detach_k_net: bool = False,
                 **kwargs):
        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, **kwargs)

        self.save_hyperparameters({
            "lr_scheduler": lr_scheduler,
            "detach_k_net": detach_k_net})

        self.q_net = self._make_qnet(**kwargs)

        # Q: should I give the possibility to detach k_net?
        if detach_k_net:
            self.k_net = copy.deepcopy(self.q_net)
            for param in self.k_net.parameters():
                param.requires_grad = False
        
        else:
            self.k_net = self.q_net

    def _make_qnet(self, **kwargs) -> TensorDictModule:
        raise NotImplementedError("_make_qnet not implemented for _Lit_SimCLR_TT_Twin")
    
    @property
    def module(self):
        return self.q_net
    
    @module.setter
    def module(self, value):
        raise NotImplementedError("Setting module is not implemented for LitVis_SimCLR_TT")

    def setup(self, stage):

        self.q_net = self.q_net.to(self.device)
        self.k_net = self.k_net.to(self.device)

        return super().setup(stage)
    
    def forward(self, x: TensorDict):

        x = x.reshape(-1)
        x_k = TensorDict(batch_size=x.batch_size, device=x.device)
        x_k["input"] = x["target"]
        x_k, idx_unshuffle = self._shuffle_batch(x_k) # shuffle for making use of BN

        x = self.q_net(x)
        x_k = self.k_net(x_k)
        x_k = self._unshuffle_batch(x_k, idx_unshuffle) # undo shuffle
        x[("embedding","zk")] = x_k[("embedding","zq")]

        return x
    
class LitVis_SimCLR_TT(_Lit_SimCLR_TT_Twin):
    def __init__(self, 
                 vis_encoder: nn.Module,
                 projector: nn.Module,
                 loss: SimCLR_TT_Loss,
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
                 optimizer: Type[torch.optim.Optimizer], 
                 detach_k_net: bool = False,
                 dominant_eye: str = "left",
                 **kwargs):

        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
                         vis_encoder=vis_encoder, projector=projector, dominant_eye=dominant_eye,
                          **kwargs)

        self.save_hyperparameters({"dominant_eye": dominant_eye})

    def _make_qnet(self, vis_encoder, projector,module_wrapper=None, dominant_eye="left",  **kwargs) -> TensorDictModule:
        return TensorDictSequential(
            *get_eye_encoder(vis_encoder, projector,module_wrapper=None, dominant_eye=dominant_eye, suffix="q"),
        )

class LitPPC_SimCLR_TT(_Lit_SimCLR_TT_Twin):
    """
    SimCLR for proprioception through time.
    """

    def __init__(self,
                 ppc_encoder: nn.Module,
                 projector: nn.Module,
                 loss: SimCLR_TT_Loss,
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
                 optimizer: Type[torch.optim.Optimizer], 
                 detach_k_net: bool = False,
                 ppc_key: str = "qpos",
                 **kwargs):
        
        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net, 
                         ppc_encoder=ppc_encoder, projector=projector,
                         **kwargs)
    
    def _make_qnet(self, ppc_encoder, projector, ppc_key="qpos", **kwargs) -> TensorDictModule:
        return TensorDictSequential(
            *get_ppc_encoder(ppc_encoder, projector, module_wrapper=None, ppc_key=ppc_key, suffix="q"),
        )


class LitPPCVis_SimCLR_TT(_Lit_SimCLR_TT_Twin):
    """
    SimCLR for proprioception + vision through time.
    This module contains a SimCLR "twin" net for each modality (vision and proprioception).
    The loss is computed by aligning the embeddings across both modality and time.
    [z_vis_t x z_ppc_t, z_vis_t+1 x z_ppc_t+1, z_vis_t x z_vis_t+1, z_ppc_t x z_ppc_t+1]
    """

    def __init__(self, 
                loss: _LossModule, 
                lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                optimizer: Type[torch.optim.Optimizer], 
                vis_encoder: nn.Module,
                projector: nn.Module,
                ppc_encoder: nn.Module,
                ppc_projector: nn.Module,
                ppc_key: str = "qpos",
                dominant_eye: str = "left",
                detach_k_net = False,
                **kwargs):
                  
        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
                         vis_encoder=vis_encoder, projector=projector, dominant_eye=dominant_eye,
                         ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
                         **kwargs)

    def _make_qnet(self, 
                   vis_encoder, vis_projector, dominant_eye,
                   ppc_encoder, ppc_projector, ppc_key,
                   module_wrapper=None, **kwargs):
        
        # Note: as each branch has a different input key, I can simply make it a sequential module
        # and it will manage routing inputs automatically.
        return TensorDictSequential(
            *get_eye_encoder(vis_encoder, vis_projector,
                                 module_wrapper=module_wrapper, dominant_eye=dominant_eye, suffix="vq"),
            *get_ppc_encoder(ppc_encoder, ppc_projector,
                                 module_wrapper=module_wrapper, ppc_key=ppc_key, suffix="pq"))
    

    def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        # TODO: check existing multimodal SimCLR implementations

        _vis_loss = self.loss(x[("embedding", "zvq")], x[("embedding", "zvk")])
        _ppc_loss = self.loss(x[("embedding", "zpq")], x[("embedding", "zpk")])
        _vis_ppc_loss = self.loss(x[("embedding", "zvq")], x[("embedding", "zpq")]) 

        return _vis_loss + _ppc_loss + _vis_ppc_loss, {"vis_loss": _vis_loss, "ppc_loss": _ppc_loss, "vis_ppc_loss": _vis_ppc_loss}

########################################################
    
class LitVis_SimCLR_TT_EMA(_Lit_SimCLR_TT):
    def __init__(self, 
                 vis_encoder: nn.Module,
                 projector: nn.Module,
                 loss: SimCLR_TT_Loss,
                 optimizer: Type[torch.optim.Optimizer], 
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                 ema_decay: float = 0.999,
                 dominant_eye: str = "left",
                 **kwargs):

        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, **kwargs)

        self.save_hyperparameters({
            "optimizer": optimizer, "lr_scheduler": lr_scheduler,
            "loss": loss, "ema_decay": ema_decay,
            "dominant_eye": dominant_eye})

        self.loss = loss
        self._optim = optimizer

        self.dominant_eye = dominant_eye


        self.q_net = TensorDictSequential(
            *get_eye_encoder(vis_encoder, projector,
                                 module_wrapper=None, 
                                 dominant_eye=dominant_eye, suffix="q"),
        )

        self.k_net = TensorDictSequential(
            *get_eye_encoder(vis_encoder, projector,
                                 module_wrapper=partial(AveragedModel, multi_avg_fn=get_ema_multi_avg_fn(decay=ema_decay)), 
                                 dominant_eye=dominant_eye, suffix="k"),
        )

        for param in self.k_net.parameters():
            param.requires_grad = False

    def forward(self, x: TensorDict):
        x = x.reshape(-1)

        x = self.q_net(x)

        with torch.no_grad():
            x, idx_unshuffle = self._batch_shuffle_ddp(x)
            x = self.k_net(x)
            x = self._batch_unshuffle_ddp(x, idx_unshuffle)
            
        return x
    
    def on_before_zero_grad(self, optimizer):
        for k_n, q_n in zip(self.k_net, self.q_net):
            k_n.update_parameters(q_n)


################ 
    
def main():
    import matplotlib.pyplot as plt
    from functools import partial
    from babybotreprise.training.nets import VisionEncoder, ProprioEncoder
    from torchrl.modules import MLP

    """
    module = LitPPCVis_SimCLR_TT(
        vis_encoder=VisionEncoder(
            input_channels=3, embedding_size=32, hidden_channels=[64, 128],
            activation_fn=nn.ReLU,
            conv_block=[
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
                partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
            ]
        ),

        ppc_encoder=ProprioEncoder([64, 32], 32, activation_fn=nn.ReLU, normalization=nn.LayerNorm),

        projector=MLP(64, 128, 2, 64, activation_class=nn.ReLU, 
                      norm_class=nn.LayerNorm, 
                      norm_kwargs=dict(normalized_shape=64)),

        loss=SimCLR_TT_Loss(
            batch_size=32,
            temperature=0.5,
            num_negatives=10,
            is_bidirectional=True
        ),

        optimizer=torch.optim.Adam
    )
    """
    module = LitVis_SimCLR_TT_EMA(
        vis_encoder=VisionEncoder(
            input_channels=3, embedding_size=64, hidden_channels=[64, 128],
            activation_fn=nn.ReLU,
            conv_block=[
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
                partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
            ]
        ),

        projector=MLP(64, 128, 2, 64, activation_class=nn.ReLU, 
                      norm_class=nn.LayerNorm, 
                      norm_kwargs=dict(normalized_shape=64)),

        loss=SimCLR_TT_Loss(
            batch_size=32,
            temperature=0.5,
            num_negatives=10,
            is_bidirectional=True
        ),

        optimizer=torch.optim.Adam,
        lr_scheduler=partial(torch.optim.lr_scheduler.ConstantLR, factor=1),
    )

    data = TensorDict({
        "input" : TensorDict({
            "eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
            "eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
            "qpos":         torch.randn(2, 32, 68).clip(-torch.pi, torch.pi),
        }, batch_size=[2, 32]), 
        "next" : TensorDict({
            "input" : TensorDict({
                "eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
                "eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
                "qpos":         torch.randn(2, 32, 68).clip(-torch.pi, torch.pi),
            }, batch_size=[2, 32])
        }, batch_size=[2, 32])
        },
        batch_size=[2, 32])
    
    #trainer = pl.Trainer(fast_dev_run=3)

    data = module(data)

    print(data)

if __name__ == '__main__':
    main()
