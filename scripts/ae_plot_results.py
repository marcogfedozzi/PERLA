# Script to plot the test loss of trained AEs at specific intervals, as well as the ability to reconstruct 
# test, val and training sequences

import os
import torch
import lightning.pytorch as pl
from babybotreprise.training.autoencoder import LitStackedBinocularPPCAutoencoder
import hydra
import babybotreprise as bbr
from omegaconf import DictConfig

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):
	attn_names = ["323iy4qm", "lq5ms7zo", "h63f80bu", "2txk40u3", "kk6ddqxk"]
	rand_names = ["1nda98cs", "tux960oh", "xtxnet70", "g5jn2gdu", "6nsf4i1j"]

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)
	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	datamodule.prepare_data()
	datamodule.setup("test")

	def epoch_num(name: str):
		return int(name.split("=")[1].split('-')[0])

	test_losses = []

	for name in attn_names:

		path = os.path.join(os.getcwd(), "models", "ppcvis-singleconfig", name, "checkpoints")

		last = sorted(filter(lambda f: f.is_dir(), os.scandir(path)), key=lambda f: epoch_num(f.name))[-1]

		fullpath = os.path.join(path, last)

		print(fullpath)

		ckptname = sorted(filter(lambda f: f.is_file(), os.scandir(fullpath)), key=lambda f: f.name)[-1]

		ckptpath = os.path.join(fullpath, ckptname)

		autoencoder  = LitStackedBinocularPPCAutoencoder.load_from_checkpoint(ckptpath)
		autoencoder.freeze()

		trainer = pl.Trainer(default_root_dir=os.path.join(os.getcwd(), "models"))

		out = trainer.test(autoencoder, datamodule=datamodule)

		test_losses.append(out)

	print(test_losses)


if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()