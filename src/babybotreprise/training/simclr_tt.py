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

from typing import Type, OrderedDict
import copy
from babybotreprise.training.utils import _LightningModule
import logging

# DEBUGGING

import matplotlib.pyplot as plt
import PIL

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

class MultiHeadSimCLR_TT_Loss(_LossModule):
    """A loss designed to function like a SimCLR loss, but adapted to multiple heads.
    Notice that each head is expected to have two entries, x and x_k. 
    By default, positive pairs are:
    - x^i with x^j_k for i==j
    - x^i with x^j for i!=j
    - x^i_k with x^j_k for i!=j
    where i,j are head indices.
    
    SimCLR-TT code from https://github.com/trieschlab/CLTT/tree/release
    Schneider, Felix, et al. "Contrastive learning through time." SVRHM 2021 Workshop@ NeurIPS. 2021.
    """

    def __init__(self, batch_size, temperature, num_negatives, is_bidirectional: bool = True, num_heads: int = 2):
        super().__init__(temperature)


        self.batch_size = batch_size
        self.is_bidirectional = is_bidirectional
        self.num_heads = num_heads # How many heads we are expecting, allows computing the mask just once
        self.num_negatives = num_negatives

        self.sim_func = lambda x: F.cosine_similarity(x[:, None], x[None, :], dim=-1)

        self.negative_samples_mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

        if self.num_negatives is not None and self.num_negatives > 0:
            assert self.num_negatives < 2*batch_size-1, f"num_negatives must be smaller than 2*batch_size-1. Got {num_negatives} over {2*batch_size-1}" 
            self._pick_negatives = partial(self._pick_N_negative_samples, num_negatives=self.num_negatives)
        else:
            self._pick_negatives = lambda x: x


        if self.is_bidirectional:
            self.N = 2 * self.num_heads * self.batch_size
            self.positive_samples_mask = self.negative_samples_mask.logical_not().fill_diagonal_(0)
        else:
            self.N = self.num_heads * self.batch_size
            self.positive_samples_mask = torch.triu(self.negative_samples_mask.logical_not(), 1)

    
    def _pick_N_negative_samples(self, negative_samples, num_negatives):
         # if we specify N negative samples: do random permutation of negative sample losses,
        # such that we do consider different positions in the batch
        negative_samples = torch.take_along_dim(
            negative_samples, torch.rand(*negative_samples.shape).argsort(dim=1), dim=1)
        # cut off array to only consider N_negative samples per positive pair
        negative_samples = negative_samples[:, :num_negatives]
        # so what we are doing here is basically using the batch to sample N negative
        # samples.
        return negative_samples

    def mask_correlated_samples(self, batch_size):
        """
        mask_correlated_samples takes the int batch_size
        and returns an torch tensor of size [num_heads*2*batchsize, num_heads*2*batchsize]
        which masks the entries that are the same image or
        the corresponding positive contrast
        """
        total_size = self.num_heads * 2 * batch_size
        mask = torch.ones(total_size, total_size, dtype=torch.bool)
        mask.fill_diagonal_(0)

        # fill off-diagonals corresponding to positive samples
        # This fills the diagonals of each block in the diagonal of the
        # block matrix, with each block of size 2*batch_size x 2*batch_size 
        for head_idx in range(self.num_heads):
            head_offset = head_idx * 2 * batch_size
            for i in range(batch_size):
                mask[head_offset + i, head_offset + batch_size + i] = 0
                mask[head_offset + batch_size + i, head_offset + i] = 0

            # cross-head positives
            for other_head_idx in range(head_idx, self.num_heads):
                if other_head_idx == head_idx:
                    continue
                other_head_offset = other_head_idx * 2 * batch_size
                for i in range(batch_size):
                    # x^i with x^j for i!=j
                    mask[head_offset + i, other_head_offset + i] = 0
                    mask[other_head_offset + i, head_offset + i] = 0
                    # x^i_k with x^j_k for i!=j
                    mask[head_offset + batch_size + i, other_head_offset + batch_size + i] = 0
                    mask[other_head_offset + batch_size + i, head_offset + batch_size + i] = 0

        return mask
    
    def _get_positive_samples(self, sim):
        return sim[self.positive_samples_mask].reshape(self.N, -1)
    
    def _get_negative_samples(self, sim):
        return self._pick_negatives(sim[self.negative_samples_mask].reshape(self.N, -1))
    
    
    def forward(self, *args: Tuple[torch.Tensor]) -> torch.Tensor:
        """
        Given a positive pair, we treat the other 2(N - 1)
        augmented examples within a minibatch as negative examples.
        to control for negative samples we just cut off losses
        """
        # Q: should I remove this to save an extra check and just assume the user won't mess this up?
        # Actully, if python is run with -o flag assertions are skipped, good enough for now
        assert len(args) == self.num_heads * 2, f"Expected {self.num_heads*2} inputs, got {len(args)}"

        z = torch.cat((args), dim=0)

        z = F.normalize(z, dim=1)
        sim = self.sim_func(z) / self.T

        positive_samples = self._get_positive_samples(sim)
        negative_samples = self._get_negative_samples(sim)
           
        # the following is more or less a trick to reuse the cross-entropy function for the loss
        # Think of the loss as a multi-class problem and the label is 0
        # such that only the positive similarities are picked for the numerator
        # and everything else is picked for the denominator in cross-entropy
        labels = torch.zeros(self.N, device=positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= self.N
     
        return loss

class SimCLR_TT_Loss(MultiHeadSimCLR_TT_Loss):
    def __init__(self, batch_size, temperature, num_negatives, is_bidirectional: bool = True):
        super().__init__(batch_size=batch_size, temperature=temperature, num_negatives=num_negatives,
                         is_bidirectional=is_bidirectional, num_heads=1)
    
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
        l_neg = torch.einsum("nc,ck->nk", [x_q, self.queue.detach().clone()])

        # logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)

        # apply temperature
        logits /= self.T

        # labels: N, positive key indicators
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=x_q.device)

        # dequeue and enqueue
        self._dequeue_and_enqueue(x_k)

        return self.criterion(logits, labels)
    

class _Lit_SimCLR_TT(_LightningModule):
    def __init__(self, 
                 loss: _LossModule,
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
                 optimizer: Type[torch.optim.Optimizer],
                 projector_optimizer: Type[torch.optim.Optimizer] = None,
                 **kwargs):

        super().__init__(optimizer=optimizer,
                         lr_scheduler=lr_scheduler)
        # Switch to manual optimization to allow for separate optimizers for encoder and projector
        self.automatic_optimization = False
        self.save_hyperparameters(
            {"optimizer": optimizer, "projector_optimizer": projector_optimizer, "lr_scheduler": lr_scheduler}, 
            ignore=["loss"])

        # store loss
        self.loss = loss

        # optimizer classes and kwargs for later optimizer construction
        self._optimizer_class = optimizer
        self._projector_optimizer_class = projector_optimizer if projector_optimizer is not None else optimizer
    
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
    def _set_batch_size_gathered(cls, x: TensorDict, world_size: int, single_bath_size: int):

        x.batch_size = [world_size, single_bath_size]
        return x.reshape(-1)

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
        batch_size_all = batch_size_this*self.trainer.world_size

        x_gather = self.all_gather(x, sync_grads=False) # [world_size, batch_size_this, ...]
        
        x_gather = self._set_batch_size_gathered(x_gather, self.trainer.world_size, batch_size_this)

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
        x_gather = self._set_batch_size_gathered(x_gather, self.trainer.world_size, batch_size_this)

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

    def configure_optimizers(self):
        """Create separate optimizers for encoder-like and projector-like modules.

        Heuristic: module name containing 'projector' is treated as projector; module
        name containing 'encoder' treated as encoder. If no projector params found,
        fall back to a single optimizer for all trainable parameters.
        """
        enc_params = []
        proj_params = []


        # inspect all submodules once, removing duplicate modules from traversal
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if "projector" in name:
                proj_params.append(param)
            
            else: # put everything that does not match the "projector" in the same param group of the encoder
                enc_params.append(param)
           

        opt_enc = self._optimizer_class(params=enc_params)

        # fallback: single optimizer if no projector params found
        if len(proj_params) == 0:
            return [opt_enc,]
        
        opt_proj = self._projector_optimizer_class(params=proj_params)

        # TODO: add support for separate lr schedulers for encoder and projector
        opts = [opt_enc, opt_proj]
        lr_scheduler_configs = [{
					"scheduler": opt,
					"interval": "epoch",
					"frequency": 1,
					"monitor": "val_loss/loss",
					"strict": False # wait for val_loss to be available without stopping training
					} for opt in opts]
        #

        return opts #, lr_scheduler_configs
        
    def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Debug
        z = torch.cat((x[("embedding", "zq")], x[("embedding", "zk")]), dim=0).detach()
        sim = F.cosine_similarity(z[:, None], z[None, :], dim=-1)
        positive_samples = self.loss._get_positive_samples(sim)
        negative_samples = self.loss._get_negative_samples(sim)
        _d = {
            "pos_cs_mean": torch.mean(positive_samples).item(),
            "pos_cs_std": torch.std(positive_samples).item(),
            "neg_cs_mean": torch.mean(negative_samples).item(),
            "neg_cs_std": torch.std(negative_samples).item(),
        }
        """

        return self.loss(x[("embedding", "zq")], x[("embedding", "zk")]), {}

    def _optim(self, loss: torch.Tensor):
        opts = self.optimizers()
        for opt in opts:
            opt.zero_grad()
        
        self.manual_backward(loss)

        for opt in opts:
            opt.step()

    def _step_return(self, loss: torch.Tensor, batch: TensorDict) -> Dict[str, torch.Tensor]:
        # Generic version for any number of modalities

        out = {f"features_{key[1:]}": batch[("embedding", key)].detach().cpu() for key in batch[("embedding",)].keys() if key[0] == "h"}
        out.update({f"projection_{key[1:]}": batch[("embedding", key)].detach().cpu() for key in batch[("embedding",)].keys() if key[0] == "z"})
        out.update({"loss": loss})
        
        return out
    
    # def _step_return(self, loss, batch):
    #     return {"loss": loss, 
    #             "features_q": batch[("embedding", "zq")].detach(),
    #             "features_k": batch[("embedding", "zk")].detach()
    #             }

    def forward(self, x: TensorDict) -> TensorDict:
        raise NotImplementedError("Using non implemented forward method")
    
def get_eye_encoder(vis_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
                        dominant_eye: str = "left", suffix: str = None, h_suffix: str = None, z_suffix: str = None) -> List[TensorDictModule]:
        
    assert suffix is not None or (h_suffix is not None and z_suffix is not None), \
        "Either provide suffix or h_suffix and z_suffix separately"
    H = "h"+ (suffix if h_suffix is None else h_suffix)
    Z = "z"+ (suffix if z_suffix is None else z_suffix)

    if module_wrapper is None:
        module_wrapper = lambda x: x

    eyes_encoder = OrderedDict()

    if dominant_eye not in ["left", "right"]:
        eyes_encoder.update({
            "cat_eyes": CatTensors(in_keys=[("input", "eye_left"), ("input", "eye_right")], out_key=("input", "eyes"), del_keys=False),
            "vis_encoder": TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eyes")], out_keys=[("embedding", H)]),
        })
    else:
        eyes_encoder.update({
            "vis_encoder": TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eye_"+dominant_eye)], out_keys=[("embedding", H)]),
        })

    eyes_encoder.update({
            "vis_projector": TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
        })
    
    return eyes_encoder

def get_ppc_encoder(ppc_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
                        ppc_key: str = "qpos", suffix: str = None, h_suffix: str = None, z_suffix: str = None) -> List[TensorDictModule]:
    
    assert suffix is not None or (h_suffix is not None and z_suffix is not None), \
        "Either provide suffix or h_suffix and z_suffix separately"

    H = "h"+ (suffix if h_suffix is None else h_suffix)
    Z = "z"+ (suffix if z_suffix is None else z_suffix)

    if module_wrapper is None:
        module_wrapper = lambda x: x

    ppc_encoder_modules = OrderedDict({
        "ppc_encoder": TensorDictModule(module_wrapper(ppc_encoder), in_keys=[("input", ppc_key)], out_keys=[("embedding", H)]),
        "ppc_projector": TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
    })
    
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

        x_k = TensorDict(batch_size=x.batch_size, device=x.device)
        x_k["input"] = x["target"]
        x_k, idx_unshuffle = self._shuffle_batch(x_k) # shuffle for making use of BN

        x = self.q_net(x)
        x_k = self.k_net(x_k)
        x_k = self._unshuffle_batch(x_k, idx_unshuffle) # undo shuffle
        #x[("embedding","zk")] = x_k[("embedding","zq")]
        for k in x_k["embedding"].keys():
            if k[-1] == "q":
                new_k = k[:-1] + "k"
                x[("embedding", new_k)] = x_k[("embedding", k)]


        return x

    
    def _compute_metrics(self, x: TensorDict,
                         keys: Dict[str, Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        def _cs_stats(a_q: torch.Tensor, a_k: torch.Tensor):
            """Lightweight per-component stats.

            To avoid expensive global reductions every validation step we keep only
            simple aggregated statistics and the fraction of "weak" anchors.
            """
            z = torch.cat((a_q.detach(), a_k.detach()), dim=0)
            sim = F.cosine_similarity(z[:, None], z[None, :], dim=-1)

            # positives/negatives as used by the loss; reshape to per-anchor rows
            pos = self.loss._get_positive_samples(sim).reshape(self.loss.N, -1)
            neg = self.loss._get_negative_samples(sim).reshape(self.loss.N, -1)

            # flattened aggregates (cheap)
            pos_flat = pos.reshape(-1)
            neg_flat = neg.reshape(-1)

            # per-anchor median (used to detect anchors with consistently weak positives)
            pos_per_median = pos.median(dim=1).values

            # fraction of anchors whose median positive similarity is below threshold
            weak_thresh = 0.1
            pos_weak_frac = float((pos_per_median < weak_thresh).float().mean().item())

            return {
                "pos_cs_mean": float(pos_flat.mean().item()),
                "neg_cs_mean": float(neg_flat.mean().item()),
                "pos_cs_std": float(pos_flat.std().item()),
                "neg_cs_std": float(neg_flat.std().item()),
                # fraction of anchors with weak positives (new lightweight metric)
                "pos_weak_frac": pos_weak_frac,
            }

        #stats_vis = _cs_stats(x[("embedding", "zvvq")], x[("embedding", "zvvk")])
        #stats_ppc = _cs_stats(x[("embedding", "zppq")], x[("embedding", "zppk")])
        #stats_visppc = _cs_stats(x[("embedding", "zvpq")], x[("embedding", "zpvq")])
        #stats_visppc_next = _cs_stats(x[("embedding", "zvpk")], x[("embedding", "zpvk")])

        metrics = {}
        for key, t in keys.items():
            _m = _cs_stats(x[("embedding", t[0])], x[("embedding", t[1])])
            metrics.update({f"{key}_{k}": v for k, v in _m.items()})

        # flatten diagnostic stats into metrics dict with clear keys
        #metrics.update({f"vis_{k}": v for k, v in stats_vis.items()})
        #metrics.update({f"ppc_{k}": v for k, v in stats_ppc.items()})
        #metrics.update({f"visppc_{k}": v for k, v in stats_visppc.items()})
        #metrics.update({f"visppc_next_{k}": v for k, v in stats_visppc_next.items()})
    
        return metrics
            
    
class LitVis_SimCLR_TT(_Lit_SimCLR_TT_Twin):
    def __init__(self, 
                 vis_encoder: nn.Module,
                 projector: nn.Module,
                 loss: _LossModule,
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
                 loss: _LossModule,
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
            get_ppc_encoder(ppc_encoder, projector, module_wrapper=None, ppc_key=ppc_key, suffix="q"),
        )


class LitVisPPC_SimCLR_TT(_Lit_SimCLR_TT_Twin):
    """
    SimCLR for proprioception + vision through time.
    This module contains a SimCLR "twin" net for each modality (vision and proprioception).
    The loss is computed by aligning the embeddings across both modality and time.
    [z_vis_t x z_ppc_t, z_vis_t+1 x z_ppc_t+1, z_vis_t x z_vis_t+1, z_ppc_t x z_ppc_t+1]

    See Yuan, Xin,et al.,  “Multimodal Contrastive Training for Visual Representation Learning,” 6995–7004, 2021
    for an impementation of a multimodal contrastive loss, using different projection heads for inter and intra
    modal comparison.
    """

    def __init__(self, 
                loss: _LossModule, 
                lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                optimizer: Type[torch.optim.Optimizer], 
                vis_encoder: nn.Module,
                vis_projector: nn.Module,
                ppc_encoder: nn.Module,
                ppc_projector: nn.Module,
                visppc_projector: nn.Module,
                ppcvis_projector: nn.Module,
                ppc_key: str = "qpos",
                dominant_eye: str = "left",
                detach_k_net = False,
                intramodal_weight: float = 1.0,
                intermodal_weight: float = 1.0,
                **kwargs):
                  
        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
                         vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
                         ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
                         visppc_projector=visppc_projector, ppcvis_projector=ppcvis_projector,
                         intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
                         **kwargs)

        self.intra_w = intramodal_weight
        self.inter_w = intermodal_weight
    

    def _make_qnet(self, 
                   vis_encoder, vis_projector, dominant_eye,
                   ppc_encoder, ppc_projector, ppc_key,
                   visppc_projector, ppcvis_projector,
                   module_wrapper=None, **kwargs):
        
        # Since each branch has a different input key, a sequential module will manage routing inputs automatically.
        _modules = OrderedDict()
        # Vision branch + intra modality projector
        _modules.update(
            get_eye_encoder(vis_encoder, vis_projector,
                module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vvq"),
        )
        # Vsion-to-proprio inter-modality projector
        _modules.update({
            "vis2ppc_projector": TensorDictModule(visppc_projector, in_keys=[("embedding", "hvq")], out_keys=[("embedding", "zvpq")]),
        })
        # Proprioception branch + intra modality projector
        _modules.update(
            get_ppc_encoder(ppc_encoder, ppc_projector,
                module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="ppq")
        )
        # Proprio-to-vision inter-modality projector
        _modules.update({
            "ppc2vis_projector": TensorDictModule(ppcvis_projector, in_keys=[("embedding", "hpq")], out_keys=[("embedding", "zpvq")]),
        })   
        return TensorDictSequential(_modules)
    
    def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        # TODO: check existing multimodal SimCLR implementations
        # TODO: separate computation is inefficient, should use a MultiHeadSimCLR_TT_Loss instead
        # but it is useful for logging individual losses for now
        # compute each loss component
        _vis_loss = self.loss(x[("embedding", "zvvq")], x[("embedding", "zvvk")])
        _ppc_loss = self.loss(x[("embedding", "zppq")], x[("embedding", "zppk")])
        _vis_ppc_loss = self.loss(x[("embedding", "zvpq")], x[("embedding", "zpvq")])
        _vis_ppc_loss_next = self.loss(x[("embedding", "zvpk")], x[("embedding", "zpvk")])

        metrics = self._compute_metrics(x, keys={
            "vis": ("zvvq", "zvvk"),
            "ppc": ("zppq", "zppk"),
            "vis_ppc": ("zvpq", "zpvq"),
            "vis_ppc_next": ("zvpk", "zpvk"),
        })

        metrics.update({
            "vis_loss": _vis_loss, "ppc_loss": _ppc_loss,
            "vis_ppc_loss": _vis_ppc_loss, "vis_ppc_loss_next": _vis_ppc_loss_next,
        })

        # diagnostics: compute pos/neg cosine-similarity stats per component
       
        # Validation-only: richer distribution diagnostics (quantiles, per-row medians, proportions)
        # Validation-only: keep only a very small set of lightweight distro indicators
        return (self.intra_w*(_vis_loss + _ppc_loss) + self.inter_w*(_vis_ppc_loss + _vis_ppc_loss_next)) / 4, metrics



class LitVisPPC_Diff_SimCLR_TT(_Lit_SimCLR_TT_Twin):
    """
    The same concept of a multimodal SimCLR through time as in LitVisPPC_SimCLR_TT, but instead of trying to push closer
    the representation from different modalities, push together their temporal differences, 
    which should be more directly related to the underlying dynamics and thus easier to align across modalities. 
    """
    
    def __init__(self, 
                loss: _LossModule, 
                lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                optimizer: Type[torch.optim.Optimizer], 
                vis_encoder: nn.Module,
                vis_projector: nn.Module,
                ppc_encoder: nn.Module,
                ppc_projector: nn.Module,
                visdiff_projector: nn.Module,
                ppcdiff_projector: nn.Module,
                ppc_key: str = "qpos",
                dominant_eye: str = "left",
                detach_k_net = False,
                intramodal_weight: float = 1.0,
                intermodal_weight: float = 1.0,
                **kwargs):
                  
        super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
                         vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
                         ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
                         intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
                         **kwargs)

        
        self.intra_w = intramodal_weight
        self.inter_w = intermodal_weight
        self.d_net = self._make_dnet(visdiff_projector, ppcdiff_projector)
        
    def setup(self, stage):
        self.d_net = self.d_net.to(self.device)

        return super().setup(stage)
    
    def forward(self, x: TensorDict):

        x_k = TensorDict(batch_size=x.batch_size, device=x.device)
        x_k["input"] = x["target"]
        x_k, idx_unshuffle = self._shuffle_batch(x_k) # shuffle for making use of BN

        x = self.q_net(x)
        x_k = self.k_net(x_k)
        x_k = self._unshuffle_batch(x_k, idx_unshuffle) # undo shuffle

        for k in x_k["embedding"].keys():
            if k[-1] == "q":
                new_k = k[:-1] + "k"
                x[("embedding", new_k)] = x_k[("embedding", k)]

        # Differential branch
        
        for k in x_k["embedding"].keys():
            if k[-1] == "q" and k[0] == "h":
                new_k = k[:-1] + "d"
                x[("embedding", new_k)] = x_k[("embedding", k)] - x[("embedding", k)]

        x = self.d_net(x)

        return x

    def _make_qnet(self, 
                   vis_encoder, vis_projector, dominant_eye,
                   ppc_encoder, ppc_projector, ppc_key,
                   module_wrapper=None, **kwargs):
        
        # Since each branch has a different input key, a sequential module will manage routing inputs automatically.
        _modules = OrderedDict()
        # Vision branch + intra modality projector
        _modules.update(
            get_eye_encoder(vis_encoder, vis_projector,
                module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq"),
        )
        
        # Proprioception branch + intra modality projector
        _modules.update(
            get_ppc_encoder(ppc_encoder, ppc_projector,
                module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
        )
       
        return TensorDictSequential(_modules)
    
    def _make_dnet(self, visdiff_projector, ppcdiff_projector):
        _modules = OrderedDict()
        # Vision differential projector
        _modules.update({
            "visdiff_projector": TensorDictModule(visdiff_projector, in_keys=[("embedding", "hvd")], out_keys=[("embedding", "zvd")]),
        })
         # Proprioception differential projector
        _modules.update({
            "ppcdiff_projector": TensorDictModule(ppcdiff_projector, in_keys=[("embedding", "hpd")], out_keys=[("embedding", "zpd")]),
        })
        return TensorDictSequential(_modules)
        
    def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # compute each loss component
        _vis_loss = self.loss(x[("embedding", "zvq")], x[("embedding", "zvk")])
        _ppc_loss = self.loss(x[("embedding", "zpq")], x[("embedding", "zpk")])
        _vis_ppc_diff_loss = self.loss(x[("embedding", "zvd")], x[("embedding", "zpd")])

        metrics = self._compute_metrics(x, keys={
            "vis": ("zvq", "zvk"),
            "ppc": ("zpq", "zpk"),
            "vis_ppc_diff": ("zvd", "zpd"),
        })
        metrics.update({
            "vis_loss": _vis_loss, "ppc_loss": _ppc_loss,
            "vis_ppc_diff_loss": _vis_ppc_diff_loss,
        })

        return (self.intra_w*(_vis_loss + _ppc_loss) + self.inter_w*(_vis_ppc_diff_loss)) / 3, metrics

########################################################
    
class LitVis_SimCLR_TT_EMA(_Lit_SimCLR_TT):
    def __init__(self, 
                 vis_encoder: nn.Module,
                 projector: nn.Module,
                 loss: _LossModule,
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
