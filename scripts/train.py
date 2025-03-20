import torch
from torch import nn
import lightning.pytorch as pl

import babybotreprise as bbr

import hydra
from omegaconf import DictConfig

import os
from omegaconf import OmegaConf

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)
	callbacks   = bbr.training.utils.instantiate_callbacks(cfg.callbacks)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)
	
	module:     pl.LightningModule      = hydra.utils.instantiate(cfg.module)

	trainer:    pl.Trainer              = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks)
	

	datamodule.prepare_data()
	datamodule.setup("fit")
	for i in datamodule.train_dataloader():
		print(i)
		break


	return
	trainer.fit(module, datamodule=datamodule)

if __name__ == "__main__":

	bbr.utils.register_resolvers()
	main()