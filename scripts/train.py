import torch
from torch import nn
import lightning.pytorch as pl

import babybotreprise as bbr

import hydra
from omegaconf import DictConfig

import os
from omegaconf import OmegaConf
import torchvision
import numpy as np

class GenerateCallback(pl.Callback):
	def __init__(self, input_td, every_n_epochs=1):
		super().__init__()
		self.input_td = input_td  # Images to reconstruct during training
		# Only save those images every N epochs (otherwise tensorboard gets quite large)
		self.every_n_epochs = every_n_epochs

	def on_train_epoch_end(self, trainer, pl_module):
		if trainer.current_epoch % self.every_n_epochs == 0:
			# Reconstruct images
			input_td = self.input_td.to(pl_module.device)
			with torch.no_grad():
				pl_module.eval()
				out_td = pl_module(input_td)
				pl_module.train()

			input_seq 	= out_td[("input",  "eye_left")].detach().cpu().numpy()
			output_seq 	= out_td[("output", "eye_left")].detach().cpu().numpy()

			# Convert to uint8
			input_seq 	= ((input_seq+1)/2  * 255).astype(np.uint8)
			output_seq 	= ((output_seq+1)/2 * 255).astype(np.uint8)
				
			trainer.logger.log_video("Reconstructions", videos=[input_seq, output_seq], step=trainer.global_step, fps=[10,10])

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)
	callbacks   = bbr.training.utils.instantiate_callbacks(cfg.callbacks)
	logger = hydra.utils.instantiate(cfg.logger)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)
	
	datamodule.prepare_data()
	datamodule.setup("validate")
	td = next(iter(datamodule.val_dataloader()))[0, :100]  # Get a single image to reconstruct
	callbacks.append(GenerateCallback(input_td=td, every_n_epochs=10))


	module:     pl.LightningModule      = hydra.utils.instantiate(cfg.module)
	 

	trainer:    pl.Trainer              = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)



	trainer.fit(module, datamodule=datamodule)

	#results = trainer.test(module, dataloaders=datamodule.val_dataloader(), ckpt_path="best")




if __name__ == "__main__":

	bbr.utils.register_resolvers()
	main()