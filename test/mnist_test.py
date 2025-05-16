import torch
import hydra
from omegaconf import DictConfig

import babybotreprise as bbr

import lightning.pytorch as pl
from babybotreprise.training.autoencoder import _LitAutoencoder

from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor

from tensordict import TensorDict, MemoryMappedTensor
from lightning.pytorch.loggers import WandbLogger


import torchrl.envs.transforms as T

from typing import Callable, Optional, Tuple, List
import logging


class CustomDatamodule(pl.LightningDataModule):
	"""Datamoduler for the FashionMNIST dataset."""

	def __init__(self, ds_type, batch_size: int = 64, seed: int = 42):
		super().__init__()
		self.batch_size = batch_size

		self.ds_type = ds_type

		self._generator = torch.Generator().manual_seed(seed)

		self.norm_trsf = T.ObservationNorm(0, 1, in_keys=[("input", "eye_left")])

		#self._collate_fn = lambda x: x

	def prepare_data(self):
		"""Download the data if not already downloaded."""
		full_ds = self.ds_type(
			root="tmp-data",
			train=True,
			download=True,
			transform=T.Compose(
				ToTensor(),
				self.norm_trsf
			)
		)

		self.train_ds, self.val_ds = torch.utils.data.random_split(
			full_ds, [0.8, 0.2], generator=self._generator
		)

		self.test_ds = self.ds_type(
			root="tmp-data",
			train=False,
			download=True,
			transform=T.Compose(
				ToTensor(),
				self.norm_trsf
			)
		)

	def _collate_fn(self, batch: TensorDict) -> TensorDict:
		return batch


	def setup(self, stage: str):

		def _make_data(ds):
			"""Init dataset"""

			data_td = TensorDict(
				{
					("input", "eye_left"): MemoryMappedTensor.empty(
						(len(ds), *ds[0][0].squeeze().shape),
						dtype=torch.float32,
					),
					"targets": MemoryMappedTensor.empty((len(ds),), dtype=torch.int64),
				},
				batch_size=len(ds)
			)

			for i, (img, label) in enumerate(ds):
				data_td[i] = TensorDict({("input", "eye_left"): img, "targets": label}, [])

			return data_td
		

		if stage in ("fit", "validate"):
			
			self.val_data = _make_data(self.val_ds)

			if stage == "fit":
				self.train_data = _make_data(self.train_ds)
			
		elif stage == "test":
			self.test_data = _make_data(self.test_ds)

		
		self.on_before_batch_transfer = self._init_norm_transform_func

	def _init_norm_transform_func(self, batch: TensorDict, dataloader_idx: int):
		logging.info("Initializing transforms with batch data")

		_loc = torch.as_tensor(self.norm_trsf.loc)
		_scale = torch.as_tensor(self.norm_trsf.scale)

		if torch.allclose(_loc, torch.zeros(1).to(_loc)) and \
			torch.allclose(_scale, torch.ones(1).to(_scale)):
			
			assert len(self.norm_trsf.in_keys) == 1, "ObservationNorm is computed for each in_key individually"

			if len(batch.batch_size) > 1:
				batch = batch.reshape(-1)
			
			# The following code works for both images and 1D data
			# in either shape (B, C, H, W) or (B, C), or any (B, C, ...)
			# by computing loc and scale over all dimensions except the channels
			dims = list(range(batch[self.norm_trsf.in_keys[0]].ndim))
			dims.remove(1)
			dims = tuple(dims)

			loc 	= batch[self.norm_trsf.in_keys[0]].mean(dims, keepdim=True).squeeze(0)
			scale 	= batch[self.norm_trsf.in_keys[0]].std( dims, keepdim=True).squeeze(0)
			
			self.norm_trsf.loc = loc
			self.norm_trsf.scale = scale

			# Since this batch was retrieved without the proper transform
			# we need to manually apply it here
			batch[self.norm_trsf.in_keys[0]] = self.norm_trsf(batch[self.norm_trsf.in_keys[0]])

		# Reset to avoid repeated calls
		self.on_before_batch_transfer = super().on_before_batch_transfer

		return batch
	

	@property
	def norm_loc_scale(self):
		loc = {("input", "eye_left"): self.norm_trsf.loc}
		scale = {("input", "eye_left"): self.norm_trsf.scale}

		return loc, scale


	def train_dataloader(self):
		return torch.utils.data.DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, collate_fn=self._collate_fn)

	def val_dataloader(self):
		return torch.utils.data.DataLoader(self.val_data, batch_size=self.batch_size, shuffle=True, collate_fn=self._collate_fn)

	def test_dataloader(self):
		return torch.utils.data.DataLoader(self.test_data, batch_size=self.batch_size, shuffle=False, collate_fn=self._collate_fn)

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="cifar_test")
def main(cfg: DictConfig):

	bbr.utils.set_logging(cfg.loglevel)
	
	torch.set_float32_matmul_precision('medium')
	torch.backends.cudnn.benchmark = True

	pl.seed_everything(cfg.seed)

	ds_type = getattr(datasets, cfg.dataset_type)

	datamodule=CustomDatamodule(ds_type=ds_type, batch_size=cfg.batch_size, seed=cfg.seed)

	callbacks = bbr.training.utils.instantiate_callbacks(cfg.callbacks)

	module: _LitAutoencoder = hydra.utils.instantiate(cfg.module)

	# Init model lazy modules
	if cfg.compile_model:
		module.compile()

	logger = bbr.training.utils.instantiate_logger(cfg)

	trainer: pl.Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

	trainer.fit(module, datamodule=datamodule)

	#trainer.test(module, datamodule=datamodule, ckpt_path="best")

	if isinstance(logger, WandbLogger):
		# Close the logger to avoid overwriting existing config
		import wandb
		wandb.finish()



if __name__ == "__main__":
	# Test the model
	bbr.utils.register_resolvers()

	main()