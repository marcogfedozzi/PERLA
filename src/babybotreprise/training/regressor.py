import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder

from babybotreprise.training.autoencoder import _LitPVAutoencoder

from typing import Type

class LitHandXposRegressor(pl.LightningModule):
    def __init__(self, autoencoder_class: Type[pl.LightningModule], 
                load_path: str, 
                head: nn.Module,
                optimizer: torch.optim.Optimizer, 
                handedness: str = "left",
                *args, **kwargs):
        
        super().__init__(*args, **kwargs)

        self.save_hyperparameters(ignore=["head", "optimizer"])

        self._optim = optimizer

        _autoencoder  = autoencoder_class.load_from_checkpoint(load_path)
        _autoencoder.freeze()

        self.out_keys = []

        self.target_keys = [] # used to compute loss

        for hand in ("left", "right"):
            if handedness in (hand, "both"):
                self.target_keys.append(("input", "eef", hand+"_hand", "xpos")) 
                self.out_keys.append(("output", "eef", hand+"_hand", "xpos"))

        layers = []

        # NOTE: while I could simply use the autoencoder as a module,
        # and just specify the correct in_keys for the head,
        # that would compute the output for the entire autoencoder,
        # which is not necessary and would be inefficient.
        # Instead here only the modules up until the hidden space are used.

        for m in _autoencoder.module:
            m: TensorDictModule
            layers.append(m)
            if ("embedding", "h") in m.out_keys:
                break

        self.backbone = TensorDictSequential(*layers)
            
        self.head = TensorDictModule(head, in_keys=[("embedding", "h")], out_keys=self.out_keys)

    def forward(self, x: TensorDict) -> TensorDict:
        x = self.backbone(x)
        x = self.head(x)
        return x

    def training_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('train_loss/loss', loss)

        return loss
    
    def validation_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('val_loss/loss', loss)

        return loss
    
    def test_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('test_loss/loss', loss)

        return loss

    def configure_optimizers(self):
        optimizer = self._optim(self.parameters())
        return optimizer

    def _compute_loss(self, x: TensorDict):

        loss = 0
        for tgt_k, out_k in zip(self.target_keys, self.out_keys):
            loss += nn.functional.mse_loss(x[out_k], x[tgt_k]) / len(self.out_keys)
        
        return loss