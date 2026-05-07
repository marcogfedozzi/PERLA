import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger

import babybotreprise as bbr
from babybotreprise.training.autoencoder import _LitAutoencoder

import hydra
from omegaconf import DictConfig

import logging


@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	torch.set_float32_matmul_precision('medium')
	torch.backends.cudnn.benchmark = True

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	callbacks = bbr.training.utils.instantiate_callbacks(cfg.callbacks)

	module: _LitAutoencoder = hydra.utils.instantiate(cfg.module)

	print(module.q_net)
	print("---")
	print(module.k_net)
	
	for q_n in module.q_net:
		print(q_n)
	for k_n in module.k_net:
		print(k_n)

	return

	# Init model lazy modules
	if cfg.compile_model:
		module.compile()
	
	logger = bbr.training.utils.instantiate_logger(cfg, module)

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

	bbr.utils.register_resolvers()

	main()