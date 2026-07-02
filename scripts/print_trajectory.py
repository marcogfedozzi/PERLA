import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger

import babybotreprise as bbr
from babybotreprise.training.autoencoder import _LitAutoencoder

import hydra
from omegaconf import DictConfig
from tensordict.nn import TensorDictModule
import logging


@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	torch.set_float32_matmul_precision('medium')
	torch.backends.cudnn.benchmark = True

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	datamodule.setup("fit")
	dl = datamodule.train_dataloader()

	N_BATCHES = 10
	for idx, batch_td in enumerate(dl):
		if idx >= N_BATCHES: break

		print(batch_td)
		print('='*10)

	return


if __name__ == "__main__":

	bbr.utils.register_resolvers()

	main()