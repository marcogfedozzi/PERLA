import PIL.Image
import torch
import hydra
import PIL
from omegaconf import DictConfig

import babybotreprise as bbr

import lightning.pytorch as pl
from babybotreprise.training.autoencoder import _LitAutoencoder

from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor

from tensordict import TensorDict, MemoryMappedTensor
from lightning.pytorch.loggers import WandbLogger
from torch import Tensor


import torchrl.envs.transforms as T

from typing import Callable, Optional, Tuple, List
import logging

class PrintCallback(pl.Callback):
	def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
		if batch_idx % 100:
			return
		
		_b = batch[("input", "eye_left")]
		print("Train: ", _b.min(), _b.max(), _b.mean(), _b.std())
	
	def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx = 0):
		_b = batch[("input", "eye_left")]
		print("Val: ", _b.min(), _b.max(), _b.mean(), _b.std())

class CustomDatamodule(pl.LightningDataModule):
	"""Datamoduler for the FashionMNIST dataset."""

	def __init__(self, ds_type, batch_size: int = 64, seed: int = 42):
		super().__init__()
		self.batch_size = batch_size

		self.ds_type = ds_type

		self._generator = torch.Generator()
		if seed is not None:
			self._generator = self._generator.manual_seed(seed)

		self.loc, self.scale = None, None


		#self._collate_fn = lambda x: x

	def prepare_data(self):
		"""Download the data if not already downloaded."""

		import inspect

		def has_keyword_arg(func, arg_name):
			sig = inspect.signature(func)
			return arg_name in sig.parameters
		
		kwargs = dict(
			root="tmp-data",
			download=True,
		)

		if has_keyword_arg(self.ds_type, "train"):

			full_ds = self.ds_type(
				train=True,
				**kwargs,
			)

			self.train_ds, self.val_ds = torch.utils.data.random_split(
				full_ds, [0.8, 0.2], generator=self._generator
			)

			self.test_ds = self.ds_type(
				train=False,
				**kwargs,
			)
		elif has_keyword_arg(self.ds_type, "split"):

			self.train_ds = self.ds_type(
				split="train",
				**kwargs,
			)
			self.val_ds = self.ds_type(
				split="valid",
				**kwargs,
			)
			self.test_ds = self.ds_type(
				split="test",
				**kwargs,
			)

		else:
			full_ds = self.ds_type(**kwargs)

			self.train_ds, self.val_ds, self.test_ds = torch.utils.data.random_split(
				full_ds, [0.6, 0.2, 0.2], generator=self._generator
			)



	def _collate_fn(self, batch: TensorDict) -> TensorDict:

		return batch


	def setup(self, stage: str):

		def _make_data(ds):
			"""Init dataset"""

			assert self.loc is not None and self.scale is not None, \
				"loc and scale must be set before calling _make_data"

			data_td = TensorDict(
				{
					("input", "eye_left"): MemoryMappedTensor.empty(
						(len(ds), *ToTensor()(ds[0][0]).squeeze().shape),
						dtype=torch.float32,
					),
					"targets": MemoryMappedTensor.empty((len(ds),), dtype=torch.int64),
				},
				batch_size=len(ds)
			)

			_trsf = T.Compose(
				ToTensor(),
				T.ObservationNorm(self.loc, self.scale, in_keys=[("input", "eye_left")], standard_normal=True)
			)

			for i, (img, label) in enumerate(ds):
				data_td[i] = TensorDict({("input", "eye_left"): _trsf(img), "targets": label}, [])

			return data_td
	
		def _get_loc_scale(ds):
			"""Get loc and scale of the dataset"""

			_t = ToTensor()
			_data = torch.empty((len(ds), *_t(ds[0][0]).squeeze().shape), dtype=torch.float32)

			for i, (img, label) in enumerate(ds):
				_data[i] = _t(img)

			dims = list(range(_data[0].ndim))
			
			dims.remove(1)
			dims = tuple(dims)

			loc 	= _data.mean(dims, keepdim=True).squeeze(0)
			scale 	= _data.std( dims, keepdim=True).squeeze(0)


			return loc, scale
		

		if stage in ("fit", "validate"):

			if self.loc is None or self.scale is None:
				self.loc, self.scale = _get_loc_scale(self.train_ds)

			if stage == "fit":
				self.train_data = _make_data(self.train_ds)
			
			self.val_data = _make_data(self.val_ds)

			
		elif stage == "test":
			self.test_data = _make_data(self.test_ds)

	@property
	def norm_loc_scale(self):
		loc = {("input", "eye_left"): self.loc}
		scale = {("input", "eye_left"): self.scale}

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

	seed = cfg.seed
	if isinstance(seed, str):
		seed = None if seed.lower() == "none" else int(seed)
	if seed is not None:
		pl.seed_everything(seed)

	ds_type = getattr(datasets, cfg.dataset_type)


	datamodule=CustomDatamodule(ds_type=ds_type, batch_size=cfg.batch_size, seed=seed)

	callbacks = bbr.training.utils.instantiate_callbacks(cfg.callbacks)
	#callbacks.append(PrintCallback())

	module: _LitAutoencoder = hydra.utils.instantiate(cfg.module)


	# Init model lazy modules
	if cfg.compile_model:
		module.compile()

	logger = bbr.training.utils.instantiate_logger(cfg)

	trainer: pl.Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

	trainer.fit(module, datamodule=datamodule)

	trainer.test(module, datamodule=datamodule, ckpt_path="best")

	if isinstance(logger, WandbLogger):
		# Close the logger to avoid overwriting existing config
		import wandb
		wandb.finish()



if __name__ == "__main__":
	# Test the model
	bbr.utils.register_resolvers()

	main()