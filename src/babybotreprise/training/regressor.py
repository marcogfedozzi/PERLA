import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder, ProprioEncoder, ProprioDecoder
from babybotreprise.training.utils import get_wandb_config, _LightningModule
from babybotreprise.training.autoencoder import _LitPVAutoencoder

from typing import Type, List, Dict, Tuple
import logging
import os
import hydra
from functools import partial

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

class LitHandXposRegressor(_LightningModule):
    def __init__(self, 
                project_name: str, run_id: str, entity_name: str,
                embedding_key: str | Tuple[str, str],
                load_path: str, 
                heads: Dict[str, TensorDictModule],
                optimizer: Type[torch.optim.Optimizer],
                lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                *args, **kwargs):
        
        super().__init__(optimizer=optimizer, lr_scheduler=lr_scheduler)

        self.save_hyperparameters(ignore=["autoencoder", "heads"])

        cfg = get_wandb_config(project_name, entity_name, run_id)
        backbone: pl.LightningModule = hydra.utils.instantiate(cfg["module"])

        ckpt_path = self._find_checkpoint(load_path)

        logging.info(f"Loading checkpoint from {ckpt_path}")

        try:
            #torch.serialization.add_safe_globals([partial])
            sd = torch.load(ckpt_path, weights_only=True)
        except Exception as e:
            logging.warning("Error encountered when loading the state dict: "+str(e)+"\nRetrying loading with weights_only=False...")
            sd = torch.load(ckpt_path, weights_only=False)

        backbone.load_state_dict(sd['state_dict'])
        backbone.freeze()

        self.out_keys = []

        self.target_keys = [] # used to compute loss


        for n, h in heads.items():
            out_keys = h.out_keys
            in_keys = []
            for ok in out_keys:
                _ik = list(ok)
                _ik[0] = "input"
                in_keys.append(tuple(_ik))
            
            
            self.out_keys += out_keys
            self.target_keys += in_keys

        layers = []

        # NOTE: while I could simply use the autoencoder as a module,
        # and just specify the correct in_keys for the head,
        # that would compute the output for the entire autoencoder,
        # which is not necessary and would be inefficient.
        # Instead here only the modules up until the hidden space are used.

        # Tapullo: TODO, align SimCLR_TT backbone so that q_net is module
        if backbone.get_submodule("q_net") is not None:
            _module = backbone.q_net
        else:
            _module = backbone.module

        for m in _module:
            m: TensorDictModule
            layers.append(m)
            if embedding_key in m.out_keys:
                break

        layers += heads.values()

        self.module = TensorDictSequential(*layers)

    
    def _find_checkpoint(self, path):
        """Return the full path to the **last** (not the *best*) checkpoint in the given directory."""

        def epoch_num(name: str):
            return int(name.split("=")[1].split('-')[0])
        
        last = sorted(filter(lambda f: f.is_dir(), os.scandir(path)), key=lambda f: epoch_num(f.name))[-1]

        fullpath = os.path.join(path, last)

        ckptname = sorted(filter(lambda f: f.is_file(), os.scandir(fullpath)), key=lambda f: f.name)[-1]

        return os.path.join(fullpath, ckptname)

    def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        loss = 0
        all_losses = {}
        for tgt_k, out_k in zip(self.target_keys, self.out_keys):
            _l = nn.functional.mse_loss(x[out_k], x[tgt_k])
            loss +=  _l / len(self.out_keys)
            all_losses[out_k] = _l.detach()
        
        return loss, all_losses