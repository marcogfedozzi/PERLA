__all__ = ["instantiate_transforms", "instantiate_callbacks", "instantiate_logger", "_LightningModule", "init_transforms"]

import hydra
import torchrl.envs.transforms as T
from omegaconf import DictConfig, open_dict
from typing import List, Dict, Optional
import logging
import lightning.pytorch as pl
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import babybotreprise as bbr
from typing import Type, Tuple, Callable
from functools import partial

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

				logging.debug(f"Instantiating transform <{cb_conf._target_}>")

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


def instantiate_callbacks(callbacks_cfg: DictConfig) -> List[pl.Callback]:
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
			logging.debug(f"Instantiating callback <{cb_conf._target_}>")

			callbacks.append(hydra.utils.instantiate(cb_conf))#, **kwargs, _convert_="partial"))


	return callbacks

def instantiate_logger(cfg: DictConfig, module: pl.LightningModule = None):
	from omegaconf import OmegaConf

	_, run_name = bbr.utils.get_scene_name(**dict(cfg.datamodule.scene_params), datadir=cfg.datamodule.datapath)
	if cfg.logger._target_.split('.')[-1] == "WandbLogger":
		import wandb
		wandb.finish()
		logging.info("Closing existing WandB instance")
		get_run_name = lambda logger: logger.name + "_" + logger.experiment.id
	else:
		get_run_name = lambda logger: run_name
	
	if cfg.logger.get("name") is not None:
		cfg_hash = cfg_fingerprint(cfg)
		with open_dict(cfg.logger):
			cfg.logger.name = f"{cfg_hash}_{cfg.logger.name}"
		

	#logger = hydra.utils.instantiate(cfg.logger, name=run_name, _partial_=True)
	logger = hydra.utils.instantiate(cfg.logger, _partial_=True)

	logger = logger(config=OmegaConf.to_container(cfg, resolve=True))

	logging.info(f"Logging {get_run_name(logger)} run")
	
	# TODO: add module to watch only after its initialization
	if module is not None:
		logger.watch(module, log_freq=500)

	return logger

def cfg_fingerprint(cfg: DictConfig, length: int = 8) -> str:
	import hashlib
	import json
	from omegaconf import OmegaConf
	"""Return a deterministic short hex fingerprint for an OmegaConf DictConfig.
	Canonicalizes the config (resolve=True, sorted keys) and truncates a blake2b hex digest.
	Length is number of hex chars (default 8)."""

	cont = OmegaConf.to_container(cfg, resolve=True)
	# canonical JSON representation (sorted keys) for deterministic hashing
	j = json.dumps(cont, sort_keys=True, separators=(",", ":"), default=str)
	h = hashlib.blake2b(j.encode("utf-8"), digest_size=max(1, (length + 1) // 2))
	return h.hexdigest()[:length]

def get_wandb_config(project_name: str, entity_name: str, run_id: str) -> DictConfig:
	"""Get the wandb config from a run.

	:param project_name: The name of the project.
	:param entity_name: The name of the entity.
	:param run_id: The id of the run.
	:return: A DictConfig object containing the config.
	"""
	import wandb
	api = wandb.Api()
	run = api.run(f"{entity_name}/{project_name}/{run_id}")
	return run.config

class _LightningModule(pl.LightningModule):
	"""A base class for Lightning modules with a custom logger."""

	def __init__(self, 
				optimizer: Type[torch.optim.Optimizer],
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],  *args, **kwargs):
		super().__init__()

		self.module = torch.nn.Identity()
		
		# store optimizer class separately to avoid shadowing the `_optim` method
		self._optimizer_class = optimizer
		self._lr_scheduler = lr_scheduler

		self.save_hyperparameters({"optimizer": optimizer, "lr_scheduler": lr_scheduler})

		self.training_step 		= partial(self._step, stage="train", _maybe_optim=self._optim)
		self.validation_step 	= partial(self._step, stage="val")
		self.test_step 			= partial(self._step, stage="test")
		
	def setup(self, stage):

		logging.debug(f"### Module setup for stage {stage} ###")

		if stage == "fit":
			dl = self.trainer.datamodule.train_dataloader()
		elif stage == "validate":
			dl = self.trainer.datamodule.val_dataloader()
		elif stage == "test":
			dl = self.trainer.datamodule.test_dataloader()

		batch: TensorDict = next(iter(dl))
		logging.debug(f"\tBatch Collected: {batch.shape}")
		logging.debug(batch)

		# In this moment the model and dataloader might be on different devices
		# note that self.device does not reflect the actual device of the params yet
		device = next(iter(self.parameters())).device
		batch = batch.to(device)

		self.forward(batch) # init lazy modules
		logging.debug(f"\tForward pass executed")

		return super().setup(stage)
	
	def _step(self, batch: TensorDict, batch_idx, stage: str, 
		   		_maybe_optim: Callable[[torch.Tensor], None] = lambda loss: None) -> Dict[str, torch.Tensor]:
	#def _step(self, batch: TensorDict, batch_idx: int, stage: str) -> Dict[str, torch.Tensor]:
		"""Generic step for training, validation and testing."""

		#opts = self.optimizers() if stage == "train" else None
		batch = self(batch)
		loss, loss_dict = self._compute_loss(batch)
		_maybe_optim(loss)
		self._log_loss(loss, loss_dict, stage)

		return self._step_return(loss, batch)
	
	def _optim(self, loss: torch.Tensor):

		"""Not implemented unless the module is set to manual optimization."""
		return

	def _log_loss(self, loss, loss_dict, stage):

		# sync_dist = (stage in ("val", "test"))
		sync_dist = False
		
		self.log(f'{stage}_loss/loss', loss, sync_dist=sync_dist)
		for out_k, l in loss_dict.items():
			self.log(f'{stage}_loss/{out_k if isinstance(out_k, str) else "/".join(out_k)}', l, sync_dist=sync_dist)


	def configure_optimizers(self):
		optimizer = self._optimizer_class(self.parameters())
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

	def forward(self, x: TensorDict) -> TensorDict:
		self.module(x)
		return x

	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		"""Compute the loss given the input tensor dictionary.

		Returns the batch loss and a dictionary of individual losses, useful - gor example-
		to later log individual components of loss.
		"""

		logging.warning("Using non implemented _compute_loss method")
		return torch.empty((0)), {}

	def _step_return(self, loss: torch.Tensor, batch: TensorDict) -> Dict[str, torch.Tensor]:
		return {"loss": loss}