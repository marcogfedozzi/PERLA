import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder

from torchrl.envs.transforms import CatTensors
from typing import Type

class _LitAutoencoder(pl.LightningModule):
    def __init__(self, 
                 optimizer: Type[torch.optim.Optimizer], 
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                 vis_loss_fn: Type[torch.nn.Module], 
                 use_target=True, dominant_eye="left", **kwargs):
        
        super().__init__(**kwargs)

        self.module = nn.Identity()

        self.save_hyperparameters({
            "optimizer": optimizer, "lr_scheduler": lr_scheduler,
            "vis_loss_fn": vis_loss_fn, 
            "use_target": use_target, "dominant_eye": dominant_eye})
        
        self._optim = optimizer
        self._lr_scheduler = lr_scheduler


        self.vis_loss_fn = vis_loss_fn()
        self.dominant_eye = dominant_eye


        self.tgt_key = "target" if use_target else "input"
    
    def setup(self, stage):

        if stage == "fit":
            dl = self.trainer.datamodule.train_dataloader()
        elif stage == "validate":
            dl = self.trainer.datamodule.val_dataloader()
        elif stage == "test":
            dl = self.trainer.datamodule.test_dataloader()
        
        self.forward(next(iter(dl))) # init lazy modules

        return super().setup(stage)

    def forward(self, x: TensorDict):

        return self.module(x.reshape(-1)) # collapse the batch size
    

    def training_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('train_loss/loss', loss, sync_dist=True)

        return loss
    
    def validation_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('val_loss/loss', loss, sync_dist=True)

        return loss
    
    
    def test_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('test_loss/loss', loss, sync_dist=True)

        return loss

    def configure_optimizers(self):
        optimizer = self._optim(self.parameters())
        lr_scheduler = self._lr_scheduler(optimizer)

        return {"optimizer": optimizer, 
                "lr_scheduler": {
                    "scheduler": lr_scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                    "monitor": "val_loss/loss",
                    "strict": False # wait for val_loss to be available without stopping training
                    }
                }

    def _compute_loss(self, x: TensorDict):
        loss = self.vis_loss_fn(x[("output", "eye_"+self.dominant_eye)], x[(self.tgt_key, "eye_"+self.dominant_eye)])
        return loss
    
class _LitBinocularAutoencoder(_LitAutoencoder):

    def _compute_loss(self, x: TensorDict):
        loss = 0
        for eye in ["left", "right"]:
            loss += self.vis_loss_fn(x[("output", "eye_"+eye)], x[(self.tgt_key, "eye_"+eye)]) / 2

        return loss

class _LitPVAutoencoder(_LitAutoencoder):
    def __init__(self,  optimizer: Type[torch.optim.Optimizer], 
                 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
                 vis_loss_fn: Type[torch.nn.Module], ppc_loss_fn: Type[torch.nn.Module],
                 relative_weight_vision: float = 0.5, use_target=True, **kwargs):
        
        super().__init__(optimizer=optimizer, 
                         lr_scheduler=lr_scheduler, 
                         use_target=use_target, 
                         vis_loss_fn=vis_loss_fn, **kwargs)

        self.save_hyperparameters({
            "optimizer": optimizer, "vis_loss_fn": vis_loss_fn, 
            "use_target": use_target, "relative_weight_vision": relative_weight_vision})
        
        self.ppc_loss_fn = ppc_loss_fn()

        assert relative_weight_vision >= 0, "Relative weight of vision must be non-negative"

        self.alpha = relative_weight_vision

        if self.alpha > 1:
            self.alpha = self.alpha / (1 + self.alpha)

    def _compute_loss(self, x: TensorDict):
        v_loss = 0
        p_loss = 0
        
        for eye in ["left", "right"]:
            #v_loss += nn.functional.mse_loss(x[("output", "eye_"+eye)], x[(self.tgt_key, "eye_"+eye)]) / 2
            v_loss += self.vis_loss_fn(x[("output", "eye_"+eye)], x[(self.tgt_key, "eye_"+eye)]) / 2

        #p_loss =  nn.functional.mse_loss(x[("output", "qpos")], x[(self.tgt_key, "qpos")])
        p_loss =  self.ppc_loss_fn(x[("output", "qpos")], x[(self.tgt_key, "qpos")])

        loss = self.alpha * v_loss + (1-self.alpha) * p_loss

        return loss, v_loss, p_loss
    

    def training_step(self, batch: TensorDict, batch_idx):
        loss, v_loss, p_loss = self._compute_loss(self(batch))
        self.log('train_loss/loss',     loss)
        self.log('train_loss/v_loss', v_loss)
        self.log('train_loss/p_loss', p_loss)

        return loss
    
    def validation_step(self, batch: TensorDict, batch_idx):
        loss, v_loss, p_loss = self._compute_loss(self(batch))
        self.log('val_loss/loss',     loss)
        self.log('val_loss/v_loss', v_loss)
        self.log('val_loss/p_loss', p_loss)

        return loss
    
    
    def test_step(self, batch: TensorDict, batch_idx):
        loss, v_loss, p_loss = self._compute_loss(self(batch))
        self.log('test_loss/loss',     loss)
        self.log('test_loss/v_loss', v_loss)
        self.log('test_loss/p_loss', p_loss)

        return loss
    


class LitMonocularAutoencoder(_LitAutoencoder):
    def __init__(self, 
                 vis_encoder: nn.Module, vis_decoder: nn.Module,
                 dominant_eye: str = 'left', **kwargs):
        
        super().__init__(**kwargs)

        self.dominant_eye = dominant_eye

        self.module = TensorDictSequential(

            TensorDictModule(vis_encoder, in_keys=[("input", "eye_"+self.dominant_eye)], out_keys=[("embedding", "h")]), 

            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_"+self.dominant_eye)]),
        )
    
    
class LitBinocularAutoencoder(_LitBinocularAutoencoder):
    def __init__(self, vis_encoder: nn.Module, vis_decoder: nn.Module, **kwargs):

        super().__init__(**kwargs)

        self.module = TensorDictSequential(

            TensorDictModule(vis_encoder, in_keys=[("input", "eye_left")], out_keys=[("embedding", "left")]),
            TensorDictModule(vis_encoder, in_keys=[("input", "eye_right")], out_keys=[("embedding", "right")]),
            CatTensors(in_keys=[("embedding", "left"), ("embedding", "right")], out_key=("embedding", "h")),
            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_left")]),
            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_right")]),
        )


class LitStackedBinocularAutoencoder(_LitBinocularAutoencoder):
    def __init__(self, vis_encoder: nn.Module, vis_decoder: nn.Module, **kwargs):

        super().__init__(**kwargs)

        self.module = TensorDictSequential(
            CatTensors(in_keys=[("input", "eye_left"), ("input", "eye_right")], out_key=("input", "eyes"), dim=1, del_keys=False),
            TensorDictModule(vis_encoder, in_keys=[("input", "eyes")], out_keys=[("embedding", "h")]),
            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eyes")]),
            TensorDictModule(lambda x: (x[:,:x.shape[1]//2], x[:,x.shape[1]//2:]), 
                             in_keys=[("output", "eyes")], 
                             out_keys=[("output","eye_left"), ("output","eye_right")]),
        )

class LitBinocularPPCAutoencoder(_LitPVAutoencoder):
    def __init__(self, 
                 ppc_encoder: nn.Module, ppc_decoder: nn.Module, 
                 vis_encoder: nn.Module, vis_decoder: nn.Module, 
                 relative_weight_vision: float = 0.5,
                 **kwargs):

        super().__init__(relative_weight_vision=relative_weight_vision, **kwargs)

        self.module = TensorDictSequential(

            TensorDictModule(vis_encoder, in_keys=[("input", "eye_left")],  out_keys=[("embedding", "left")]),
            TensorDictModule(vis_encoder, in_keys=[("input", "eye_right")], out_keys=[("embedding", "right")]),
            TensorDictModule(ppc_encoder, in_keys=[("input", "qpos")],      out_keys=[("embedding", "qpos")]),

            CatTensors(in_keys=[("embedding", "left"), ("embedding", "right"), ("embedding", "qpos")], out_key=("embedding", "h")),

            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_left")]),
            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_right")]),
            TensorDictModule(ppc_decoder, in_keys=[("embedding", "h")], out_keys=[("output","qpos")]),
        )

class LitStackedBinocularPPCAutoencoder(_LitPVAutoencoder):
    def __init__(self, 
                 ppc_encoder: nn.Module, ppc_decoder: nn.Module, 
                 vis_encoder: nn.Module, vis_decoder: nn.Module, 
                 relative_weight_vision: float = 0.5,
                 **kwargs):

        super().__init__(relative_weight_vision=relative_weight_vision, **kwargs)

        self.module = TensorDictSequential(
            CatTensors(in_keys=[("input", "eye_left"), ("input", "eye_right")], out_key=("input", "eyes"), dim=1, del_keys=False),
            TensorDictModule(vis_encoder, in_keys=[("input", "eyes")], out_keys=[("embedding", "eyes")]),
            TensorDictModule(ppc_encoder, in_keys=[("input", "qpos")],      out_keys=[("embedding", "qpos")]),

            CatTensors(in_keys=[("embedding", "eyes"), ("embedding", "qpos")], out_key=("embedding", "h")),

            TensorDictModule(vis_decoder, in_keys=[("embedding", "h")], out_keys=[("output","eyes")]),
            TensorDictModule(lambda x: (x[:, :x.shape[1]//2], x[:, x.shape[1]//2:]), 
                             in_keys=[("output", "eyes")], 
                             out_keys=[("output","eye_left"), ("output","eye_right")]),
            TensorDictModule(ppc_decoder, in_keys=[("embedding", "h")], out_keys=[("output","qpos")]),
        )
    
################ 
    
def main():
    import matplotlib.pyplot as plt
    from functools import partial

    module = LitMonocularAutoencoder(
        vis_encoder=VisionEncoder(
            input_channels=3, embedding_size=32, hidden_channels=[64, 128],
            activation_fn=nn.ReLU,
            conv_block=[
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
                partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
            ]
        ),

        vis_decoder=VisionDecoder(
            output_channels=3, embedding_size=32, hidden_channels=[64, 32],
            activation_fn=nn.ReLU,
            output_activation_fn=nn.Tanh,
            conv_block=[
                partial(nn.ConvTranspose2d, kernel_size=3, stride=2, padding=1, output_padding=1),
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1),
            ]
        ),

        dominant_eye="eye_left"
    )

    data = TensorDict({
        "input" : TensorDict({
            "eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
            "eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
        }, batch_size=[2, 32])
    }, batch_size=[2, 32])

    import torchrl.envs.transforms as T

    import tensordict

    

    data = T.BatchSizeTransform(reshape_fn=lambda data: data.reshape(-1))(data) #reshape_fn=lambda data: data.reshape(-1))

    print(data.shape, data.batch_size)

    #print(module)

    out = module(data)

    print(out)

    print(out.shape, out.batch_size)


    out = out[("output", "eye_left")][0].detach().permute(1, 2, 0).cpu().numpy()
    out = (out + 1) / 2
    plt.imshow(out)
    plt.show()

if __name__ == '__main__':
    main()
