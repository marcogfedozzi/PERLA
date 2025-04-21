__all__ = ["instantiate_transforms", "instantiate_callbacks", "instantiate_logger"]

import hydra
import os
import torchrl.envs.transforms as T
from omegaconf import DictConfig, open_dict
from typing import List, Dict, Optional
import logging
import lightning.pytorch as pl
import torch
from tensordict import TensorDict
import babybotreprise as bbr

# See: https://github.com/ashleve/lightning-hydra-template/blob/main/src/utils/instantiators.py

def instantiate_transforms(transform_cfg: DictConfig, input_td: Optional[TensorDict] = None) -> T.Compose:
	"""Instantiates transforms from config.

	:param transform_cfg: A DictConfig object containing transform configurations.
	:return: A list of instantiated transforms.
	"""
	transforms: List[T.Transform] = []

	if not transform_cfg:
		logging.warning("No transform configs found! Skipping..")
		return transforms

	if not isinstance(transform_cfg, DictConfig):
		raise TypeError("Callbacks config must be a DictConfig!")

	with bbr.utils.DuplicateFilter(logger=logging.getLogger()):
		for _, cb_conf in transform_cfg.items():
			if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:

				logging.info(f"Instantiating transform <{cb_conf._target_}>")

				if "ObservationNorm" in cb_conf._target_ and (cb_conf.get("loc") is None or cb_conf.get("scale") is None):
					
					logging.warning("ObservationNorm with None loc and/or scale detected. Setting them to 0 and 1 for now, call 'init_transforms' to properly initialize them later")
					
					with open_dict(cb_conf):
						cb_conf.loc = 0
						cb_conf.scale = 1
				
				transforms.append(hydra.utils.instantiate(cb_conf))

	return T.Compose(*transforms)

def init_transforms(transforms: T.Compose, input_td: TensorDict) -> None:
	"""Initializes transforms with the given input tensor dictionary, if needed.

	:param transforms: A Compose object containing the transforms to be initialized.
	:param input_td: A TensorDict object containing the input data.
	"""
	
	for trsf in transforms.transforms:
		if isinstance(trsf, T.ObservationNorm) and trsf.loc == 0 and trsf.scale == 1:
			assert input_td is not None, "ObservationNorm requires input_td to be passed in the config if loc and/or scale are not provided"
			assert len(trsf.in_keys) == 1, "ObservationNorm is computed for each in_key individually"

			# compute loc and scale
			if len(input_td.batch_size) > 1:
				input_td = input_td.reshape(-1) # to single batch dimension

			loc = input_td[trsf.in_keys[0]].mean((0,2,3), keepdim=True).squeeze(0)
			scale = input_td[trsf.in_keys[0]].std((0,2,3), keepdim=True).squeeze(0)
			
			trsf.loc = loc
			trsf.scale = scale

			logging.info(f"ObservationNorm {trsf.in_keys[0]} loc: {loc}, scale: {scale}")


def instantiate_callbacks(callbacks_cfg: DictConfig, input_td: TensorDict, datamodule: pl.LightningDataModule) -> List[pl.Callback]:
	"""Instantiates callbacks from config.

	:param callbacks_cfg: A DictConfig object containing callback configurations.
	:return: A list of instantiated callbacks.
	"""
	callbacks: List[pl.Callback] = []

	if not callbacks_cfg:
		logging.warning("No callback configs found! Skipping..")
		return callbacks

	if not isinstance(callbacks_cfg, DictConfig):
		raise TypeError("Callbacks config must be a DictConfig!")

	for _, cb_conf in callbacks_cfg.items():
		if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
			logging.info(f"Instantiating callback <{cb_conf._target_}>")
			kwargs = {}
			
			if "LogGeneratedVideoCallback" in cb_conf._target_:
				kwargs["input_td"] = input_td
				kwargs["loc"], kwargs["scale"] = datamodule.norm_loc_scale

			clb = hydra.utils.instantiate(cb_conf, _partial_=True)#, **kwargs, _convert_="partial"))
			callbacks.append(clb(**kwargs))


	return callbacks

def instantiate_logger(cfg: DictConfig, module: pl.LightningModule = None, td: TensorDict = None):
	_, run_name = bbr.utils.get_scene_name(**dict(cfg.datamodule.scene_params), datadir=cfg.datamodule.datapath)
	logging.info(f"Logging {run_name} run")
	if cfg.logger._target_.split('.')[-1] == "WandbLogger":
		import wandb
		wandb.finish()
		logging.info("Closing existing WandB instance")

	logger = hydra.utils.instantiate(cfg.logger, name=run_name, _partial_=True)
	logger = logger(config=dict(cfg))
	
	if module is not None:
		logger.watch(module, log_freq=500)

	return logger