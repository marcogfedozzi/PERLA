import lightning.pytorch as pl

import babybotreprise as bbr
import torch

import hydra
from omegaconf import DictConfig

from babybotreprise.training.callbacks import LogGeneratedVideoCallback



@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	torch.set_float32_matmul_precision('medium')

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)
	callbacks   = bbr.training.utils.instantiate_callbacks(cfg.callbacks)

	_, run_name = bbr.utils.get_scene_name(**dict(cfg.datamodule.scene_params), datadir=cfg.datamodule.datapath)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	datamodule.prepare_data()
	datamodule.setup("validate")
	td = next(iter(datamodule.val_dataloader()))[0, :100]  # Get a sequence
	callbacks.append(LogGeneratedVideoCallback(input_td=td, every_n_epochs=10))	 

	module:     pl.LightningModule      = hydra.utils.instantiate(cfg.module)
	
	with torch.no_grad():
		module.eval()
		module(torch.empty_like(td)) # init lazy modules
		module.train()

	logger = hydra.utils.instantiate(cfg.logger, name=run_name, _partial_=True)
	logger = logger(config=dict(cfg))
	logger.watch(module, log_freq=500)

	trainer:    pl.Trainer              = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

	trainer.fit(module, datamodule=datamodule)

	trainer.test(module, datamodule=datamodule, ckpt_path="best")




if __name__ == "__main__":

	bbr.utils.register_resolvers()
	main()