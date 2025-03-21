import torch
from torch import nn
import lightning.pytorch as pl

import babybotreprise as bbr

import hydra
from omegaconf import DictConfig

import os
from omegaconf import OmegaConf
import torchvision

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
            # Plot and add to tensorboard
            imgs = torch.stack([input_td[("input", "eye_left")], out_td[("output", "eye_lft")]], dim=1).flatten(0, 1)
            grid = torchvision.utils.make_grid(imgs, nrow=2, normalize=True, value_range=(-1, 1))
            trainer.logger.experiment.add_image("Reconstructions", grid, global_step=trainer.global_step)

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)
	callbacks   = bbr.training.utils.instantiate_callbacks(cfg.callbacks)
	logger = hydra.utils.instantiate(cfg.logger)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)
	
	module:     pl.LightningModule      = hydra.utils.instantiate(cfg.module)
     

	trainer:    pl.Trainer              = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

	datamodule.prepare_data()
	datamodule.setup("fit")

	"""
	print(len(datamodule.train_dataloader()))
     
	for i, td in enumerate(datamodule.train_dataloader()):
		print(i, td[("index", "buffer_ids")], td[("index", "index")])
      
	return
    """
	

	trainer.fit(module, datamodule=datamodule)

	results = trainer.test(module, dataloaders=datamodule.val_dataloader(), ckpt_path="best")




if __name__ == "__main__":

	bbr.utils.register_resolvers()
	main()