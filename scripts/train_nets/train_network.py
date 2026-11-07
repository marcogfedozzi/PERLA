# This script can be used to train any network, be it pretraining of VM-CLTT (or anything else)
# or training a linear probe on top of an existing backbone
# This is because this code is oblivious to the actual training conducted, as long as there 
# are a datamodule and module defined in with PyTorch Lightning interfaces

import hydra
from omegaconf import DictConfig
import logging

import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger


import perla
from perla.training.utils import _LightningModule


@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):
	perla.utils.set_logging(cfg.loglevel)

	torch.set_float32_matmul_precision('medium')
	torch.backends.cudnn.benchmark = True

	pl.seed_everything(cfg.seed)

	transforms  = perla.training.utils.instantiate_transforms(cfg.transforms)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	callbacks = perla.training.utils.instantiate_callbacks(cfg.callbacks)

	module: _LightningModule = hydra.utils.instantiate(cfg.module)

	# Init model lazy modules
	if cfg.compile_model:
		module.compile()
	
	logger = perla.training.utils.instantiate_logger(cfg, module)

	trainer: pl.Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

	trainer.fit(module, datamodule=datamodule)

	try:
		trainer.test(module, datamodule=datamodule, ckpt_path="best")
	except Exception as e:
		logging.error(f"Testing failed with error: {e}")

	if isinstance(logger, WandbLogger):
		# Close the logger to avoid overwriting existing config
		import wandb
		wandb.finish()


if __name__ == "__main__":

	perla.utils.register_resolvers()

	main()