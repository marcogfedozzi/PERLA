__all__ = ["instantiate_transforms", "instantiate_callbacks", "instantiate_logger"]

import hydra
import os
import torchrl.envs.transforms as T
from omegaconf import DictConfig
from typing import List, Dict
import logging
import lightning.pytorch as pl
import torch
from tensordict import TensorDict
import babybotreprise as bbr

# See: https://github.com/ashleve/lightning-hydra-template/blob/main/src/utils/instantiators.py

def instantiate_transforms(transform_cfg: DictConfig):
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

	for _, cb_conf in transform_cfg.items():
		if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
			logging.info(f"Instantiating transform <{cb_conf._target_}>")
			transforms.append(hydra.utils.instantiate(cb_conf))

	return T.Compose(*transforms)


<<<<<<< HEAD
def instantiate_callbacks(callbacks_cfg: DictConfig, td: TensorDict) -> List[pl.Callback]:
=======
def instantiate_callbacks(callbacks_cfg: DictConfig, input_td: TensorDict) -> List[pl.Callback]:
>>>>>>> dataset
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

			callbacks.append(hydra.utils.instantiate(cb_conf, **kwargs))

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