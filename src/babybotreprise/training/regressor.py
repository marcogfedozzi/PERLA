import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder, ProprioEncoder, ProprioDecoder

from babybotreprise.training.autoencoder import _LitPVAutoencoder

from typing import Type, List, Dict
import logging
import os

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
                heads: Dict[str, TensorDictModule],
                optimizer: torch.optim.Optimizer, 
                *args, **kwargs):
        
        super().__init__(*args, **kwargs)

        self.save_hyperparameters(ignore=["autoencoder", "head", "optimizer"])

        self._optim = optimizer

        ckpt_path = self._find_checkpoint(load_path)

        logging.info(f"Loading checkpoint from {ckpt_path}")

        try:
            sd = torch.load(ckpt_path, weights_only=True)
        except Exception as e:
            logging.warning("Error encountered when loading the state dict: "+str(e)+"\nRetrying loading with weights_only=False...")
            sd = torch.load(ckpt_path, weights_only=False)

        autoencoder.load_state_dict(sd['state_dict'])
        autoencoder.freeze()

        self.out_keys = []

        self.target_keys = [] # used to compute loss

        for n, h in heads.items():
            out_keys = h.out_keys
            in_keys = []
            for ok in out_keys:
                in_keys.append(("input", ok[1:]))
            
            
            self.out_keys += out_keys
            self.target_keys += in_keys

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

        layers += heads.values()

        self.module = TensorDictSequential(*layers)

    
    def _find_checkpoint(self, path):

        def epoch_num(name: str):
            return int(name.split("=")[1].split('-')[0])
        
        last = sorted(filter(lambda f: f.is_dir(), os.scandir(path)), key=lambda f: epoch_num(f.name))[-1]

        fullpath = os.path.join(path, last)

        ckptname = sorted(filter(lambda f: f.is_file(), os.scandir(fullpath)), key=lambda f: f.name)[-1]

        return os.path.join(fullpath, ckptname)


    def forward(self, x: TensorDict) -> TensorDict:
        x = x.reshape(-1)
        self.module(x)
        #x = self.backbone(x)
        #x = self.head(x)
        return x
    
    def _log_loss(self, loss, loss_dict, stage):
        
        self.log(f'{stage}_loss/loss', loss)
        for out_k, l in loss_dict.items():
            self.log(f'{stage}_loss/{"/".join(out_k)}', l)

    def training_step(self, batch: TensorDict, batch_idx):
        loss, loss_dict = self._compute_loss(self(batch))
        self._log_loss(loss, loss_dict, "train")

        return loss
    
    def validation_step(self, batch: TensorDict, batch_idx):
        loss, loss_dict = self._compute_loss(self(batch))        
        self._log_loss(loss, loss_dict, "val")


        return loss
    
    def test_step(self, batch: TensorDict, batch_idx):
        loss, loss_dict = self._compute_loss(self(batch))        
        self._log_loss(loss, loss_dict, "test")

        return loss

    def configure_optimizers(self):
        optimizer = self._optim(self.parameters())
        return optimizer

    def _compute_loss(self, x: TensorDict):

        loss = 0
        all_losses = {}
        for tgt_k, out_k in zip(self.target_keys, self.out_keys):
            _l = nn.functional.mse_loss(x[out_k], x[tgt_k])
            loss +=  _l / len(self.out_keys)
            all_losses[out_k] = _l.detach()
        
        return loss, all_losses