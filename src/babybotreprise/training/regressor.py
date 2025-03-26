import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder, ProprioEncoder, ProprioDecoder

from babybotreprise.training.autoencoder import _LitPVAutoencoder

from typing import Type
import logging

def _extract_subnets(module: TensorDictSequential):

    vis_encoder, vis_decoder, ppc_encoder, ppc_decoder = [None,]*4

    for mod in module:
        mod: TensorDictModule
        for k in mod.in_keys:
            if k[0] == "input":
                if "eye" in k[1]:
                    vis_encoder = mod
                elif "qpos" in k[1]:
                    ppc_encoder = mod
        

        for k in mod.out_keys:
            if k[0] == "output":
                if "eye" in k[1]:
                    vis_decoder = mod
                elif "qpos" in k[1]:
                    ppc_decoder = mod

    return vis_encoder, vis_decoder, ppc_encoder, ppc_decoder

class LitHandXposRegressor(pl.LightningModule):
    def __init__(self, 
                autoencoder: _LitPVAutoencoder,
                #autoencoder_class: Type[pl.LightningModule], 
                load_path: str, 
                head: nn.Module,
                optimizer: torch.optim.Optimizer, 
                handedness: str = "left",
                *args, **kwargs):
        
        super().__init__(*args, **kwargs)

        self.save_hyperparameters(ignore=["autoencoder", "head", "optimizer"])

        self._optim = optimizer

        vis_encoder, vis_decoder, ppc_encoder, ppc_decoder = _extract_subnets(autoencoder.module)

        try:
            sd = torch.load(load_path, weights_only=True)
        except Exception as e:
            logging.warning("Error encountered when loading the state dict: "+str(e)+"\nRetrying loading with weights_only=False...")
            sd = torch.load(load_path, weights_only=False)

        autoencoder.load_state_dict(sd['state_dict'])
        """
        autoencoder  = type(autoencoder).load_from_checkpoint(
            load_path,
            vis_encoder=vis_encoder, vis_decoder=vis_decoder,
            ppc_encoder=ppc_encoder, ppc_decoder=ppc_decoder
            )
        """
        autoencoder.freeze()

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

        for m in autoencoder.module:
            m: TensorDictModule
            layers.append(m)
            if ("embedding", "h") in m.out_keys:
                break

        layers.append(TensorDictModule(head, in_keys=[("embedding", "h")], out_keys=self.out_keys))

        self.module = TensorDictSequential(*layers)

        #self.backbone = TensorDictSequential(*layers)
        #    
        #self.head = TensorDictModule(head, in_keys=[("embedding", "h")], out_keys=self.out_keys)

        

    def forward(self, x: TensorDict) -> TensorDict:
        x = x.reshape(-1)
        self.module(x)
        #x = self.backbone(x)
        #x = self.head(x)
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