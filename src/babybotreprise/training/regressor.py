import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder, ProprioEncoder, ProprioDecoder
from babybotreprise.training.utils import get_wandb_config, _LightningModule, ObjectVisibleChecker
from babybotreprise.training.autoencoder import _LitPVAutoencoder

from typing import Type, List, Dict, Tuple, OrderedDict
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

        # NOTE: while I could simply use the autoencoder as a module,
        # and just specify the correct in_keys for the head,
        # that would compute the output for the entire autoencoder,
        # which is not necessary and would be inefficient.
        # Instead here only the modules up until the hidden space are used.

        partial_backbone: TensorDictSequential = backbone.module.select_subsequence(out_keys=[embedding_key,])

        proj_heads = TensorDictSequential(OrderedDict(heads))

        self.module = TensorDictSequential({"backbone": partial_backbone, "head": proj_heads})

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
    
class Toy2DRegressor(LitHandXposRegressor):
    """
    Differntly from other implementations, here the input batch (and the loss) is masked so that only
    those observations in which the toy is visible are kept, to avoid trying to regress to values that would
    not be contained in the 
    """
    
    def __init__(self, 
                project_name: str, run_id: str, entity_name: str,
                embedding_key: str | Tuple[str, str],
                load_path: str, 
                heads: Dict[str, TensorDictModule],
                optimizer: Type[torch.optim.Optimizer],
                lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
                vis_checker_params: Dict = {},
                *args, **kwargs):

        super().__init__(project_name=project_name, 
                         run_id=run_id, entity_name=entity_name, 
                         embedding_key=embedding_key, 
                         load_path=load_path, heads=heads, 
                         optimizer=optimizer, lr_scheduler=lr_scheduler, 
                         *args, **kwargs)

        # get dominant eye from backbone, to make sure the projection is aligned with the input 
        # NOTE: only use one eye here
        self.dominant_eye = None
        for k in self.module["backbone"].in_keys:
            if "left" in k[1]:
                self.dominant_eye = "left"
                break
            elif "right" in k[1]:
                self.dominant_eye = "right"
                break
                
        if not self.dominant_eye:
            raise ValueError(f"No laterality for vision observation found in the in_keys of the backbone: {self.module['backbone'].in_keys}")
        
                
        self.vis_checker = ObjectVisibleChecker(**vis_checker_params)
    
    def forward(self, x: TensorDict) -> TensorDict:
        # 0. get ouput
        x = self.module(x)

        # 1. update values for masking
        self.vis_checker.target_pos = x["toy", "xpos"]
        self.vis_checker.eye_pos    = x["eef", self.dominant_eye+"_eye", "xpos"]
        self.vis_checker.eye_quat   = x["eef", self.dominant_eye+"_eye", "xquat"]

        # 2. compute mask (and update 2D coordinates)
        self.vis_checker.compute_mask(x)
        
        # 3. set the (normalized) 2D position for each frame
        x = x.set(("input", "toy", "pos2d"), self.vis_checker.normalized_target_pos_2d)

        # 4. set the mask
        x = x.set("mask", self.vis_checker.mask)

        return x
    

    def _compute_loss(self, x: TensorDict)  -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        loss = 0
        all_losses = {}
        mask = x["mask"].float()

        if mask.sum() == 0:
            # Catch the case in which we have no visible targets, returning a 0 loss
            # to effectively have 0 backprop
            return (x[out_k] * 0).sum()

        for tgt_k, out_k in zip(self.target_keys, self.out_keys):
            unred_loss = nn.functional.l1_loss(x[out_k], x[tgt_k], reduce=None)
            masked_loss = unred_loss * mask
            red_loss = masked_loss.sum() / mask.sum()
            loss +=  red_loss / len(self.out_keys)
            all_losses[out_k] = red_loss.detach()
        
        return loss, all_losses
    