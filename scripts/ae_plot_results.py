# Script to plot the test loss of trained AEs at specific intervals, as well as the ability to reconstruct 
# test, val and training sequences

import os
import torch
import numpy as np
import lightning.pytorch as pl
from babybotreprise.training.autoencoder import LitStackedBinocularPPCAutoencoder
import hydra
import babybotreprise as bbr
from omegaconf import DictConfig
from babybotreprise.training.autoencoder import _LitAutoencoder
from lightning.pytorch.loggers import WandbLogger


import logging

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	names = {
		"attn": ["323iy4qm", "lq5ms7zo", "h63f80bu", "2txk40u3", "kk6ddqxk"],
		"rand_multi": ["1nda98cs", "tux960oh", "xtxnet70", "g5jn2gdu", "6nsf4i1j"]
	}

	test_losses = {"attn": {}, "rand_multi": {}}

	torch.set_float32_matmul_precision('medium')

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)
	callbacks   = bbr.training.utils.instantiate_callbacks(cfg.callbacks)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	datamodule.prepare_data()
	datamodule.setup("test")
	for i, td in enumerate(datamodule.test_dataloader()):
		if i == 3:
			td = td[0]
			break

	module:     _LitAutoencoder      = hydra.utils.instantiate(cfg.module)


	datamodule.prepare_data()
	datamodule.setup("test")
	for i, td in enumerate(datamodule.test_dataloader()):
		if i == 3:
			td = td[0]
			break

	def epoch_num(name: str):
		return int(name.split("=")[1].split('-')[0])
	
	for name_type, name_list in names.items():

		test_losses[name_type] = {k: np.zeros((len(name_list))) for k in ("loss", "v_loss", "p_loss")}

		for i, name in enumerate(name_list):

			path = os.path.join(os.getcwd(), "models", "ppcvis-singleconfig", name, "checkpoints")

			last = sorted(filter(lambda f: f.is_dir(), os.scandir(path)), key=lambda f: epoch_num(f.name))[-1]

			fullpath = os.path.join(path, last)

			print(fullpath)

			ckptname = sorted(filter(lambda f: f.is_file(), os.scandir(fullpath)), key=lambda f: f.name)[-1]

			ckptpath = os.path.join(fullpath, ckptname)

			try:
				sd = torch.load(ckptpath, weights_only=True)
			except Exception as e:
				sd = torch.load(ckptpath, weights_only=False)

			module.load_state_dict(sd['state_dict'])
			module.freeze()

			# Init model lazy modules
			with torch.no_grad():
				module.eval()
				module(torch.empty_like(td)) # init lazy modules
				module.train()

			if cfg.compile_model:
				module.module.compile()

			import omegaconf
			with omegaconf.open_dict(cfg):
				cfg.logger.offline = True
				cfg.logger.log_model = False
			
			logger = bbr.training.utils.instantiate_logger(cfg)

			trainer:    pl.Trainer              = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

			out = trainer.test(module, datamodule=datamodule)

			for k in test_losses[name_type]:
				test_losses[name_type][k][i] = out[0][f"test_loss/{k}"]

			if isinstance(logger, WandbLogger):
				# Close the logger to avoid overwriting existing config
				import wandb
				wandb.finish()
	
	for name_type, loss in test_losses.items():
		for k in loss:
			print("### "+name_type+" ###")
			print(f"{k}: Mean: {loss[k].mean()} Std: {loss[k].std()}")
			print("------------")


if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()