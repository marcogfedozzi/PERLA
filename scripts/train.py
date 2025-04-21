import lightning.pytorch as pl

import babybotreprise as bbr
import torch

import hydra
from omegaconf import DictConfig

from babybotreprise.training.callbacks import LogGeneratedVideoCallback
from babybotreprise.training.autoencoder import _LitAutoencoder

from lightning.pytorch.loggers import WandbLogger
import logging

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	torch.set_float32_matmul_precision('medium')
	torch.backends.cudnn.benchmark = True

	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	datamodule.prepare_data()
	datamodule.setup("fit")
	for i, input_td in enumerate(datamodule.train_dataloader()):
		if i >= 5:
			break
	#input_td = next(iter(datamodule.train_dataloader()))
	print(input_td[("input", "eye_left")])

	return
	bbr.training.utils.init_transforms(datamodule.transforms, input_td)

	datamodule.setup("test")
	input_td =[]
	for i, td in enumerate(datamodule.test_dataloader()):
		input_td.append(td[0])

		if i >= 5:
			break
	
	input_td = torch.cat(input_td, dim=0)
	logging.info("Collected test data for visualization")

	callbacks   = bbr.training.utils.instantiate_callbacks(cfg.callbacks, input_td=td, datamodule=datamodule)

	module:     _LitAutoencoder      = hydra.utils.instantiate(cfg.module)

	# Init model lazy modules
	with torch.no_grad():
		module.eval()
		module.to(input_td.device) # move to device
		module(torch.empty_like(td)) # init lazy modules
		module.train()

	#print(module); return

	if cfg.compile_model:
		# Init model lazy modules
		with torch.no_grad():
			module.eval()
			module(torch.empty_like(td)) # init lazy modules
			module.train()

		module.module.compile()

	logger_kwargs = {}
	if cfg.logger.get("log_model", False):
		logger_kwargs = dict(module=module, td=td)
	
	logger = bbr.training.utils.instantiate_logger(cfg,**logger_kwargs)

	trainer:    pl.Trainer              = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

	trainer.fit(module, datamodule=datamodule)

	trainer.test(module, datamodule=datamodule, ckpt_path="best")

	if isinstance(logger, WandbLogger):
		# Close the logger to avoid overwriting existing config
		import wandb
		wandb.finish()



if __name__ == "__main__":

	bbr.utils.register_resolvers()
	main()