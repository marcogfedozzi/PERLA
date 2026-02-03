import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import lightning.pytorch as pl

import numpy as np
import cv2 as cv
from functools import partial
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List
from lightning.pytorch.utilities import rank_zero_only
import PIL
from babybotreprise.training.utils import _LightningModule
import random


class LogGeneratedVideoCallback(pl.Callback):
	def __init__(self, every_n_epochs=1, unwrap_images=True, use_target=False, log_input_only=False):
		super().__init__()

		self.input_td = None  # Images to reconstruct during training
		# Only save those images every N epochs (otherwise tensorboard gets quite large)
		self.every_n_epochs = every_n_epochs

		self.unwrap_images = unwrap_images
		self._process_img = self.unwrap_lp if unwrap_images else self._to_img

		self.ref = "target" if use_target else "input"
		self.loc = 0
		self.scale = 1
		self._log_output = not log_input_only
		self._log_target = use_target


	def _sanitize_loc_scale(self, val):
		if not isinstance(val, Dict):
			val = {(self.ref,k): val for k in self.input_td[self.ref].keys()}
		return val
	
	@classmethod
	def _data_stats(cls, td:TensorDict, ref: str, key: str):
		return [ref,
			td[(ref,  key)].min().item(),
			td[(ref,  key)].max().item(),
			td[(ref,  key)].mean().item(),
			td[(ref,  key)].std().item()]

	@rank_zero_only
	def on_train_epoch_end(self, trainer, pl_module):
		if trainer.current_epoch % self.every_n_epochs == 0:
			# Reconstruct images
			if self.input_td is None:
				self.input_td = self._get_input_td(trainer.datamodule).to(pl_module.device)

				loc, scale = trainer.datamodule.norm_loc_scale

				self.loc = self._sanitize_loc_scale(loc)
				self.scale = self._sanitize_loc_scale(scale)

			input_td = self.input_td

			with torch.no_grad():
				pl_module.eval()
				input_td = pl_module(input_td)
				pl_module.train()

			for k in input_td["input"].keys():

				if input_td[("input",  k)].ndim == 4:
					_data = []
					_data.append(self._data_stats(input_td, "input", k))

					if self._log_target:
						_data.append(self._data_stats(input_td, "target", k))

					if self._log_output:
						_data.append(self._data_stats(input_td, "output", k))

					trainer.logger.log_table(key=f"Statistics {k}",
							 columns=["reference", "img_min", "img_max", "img_mean", "img_std"],
							 data=_data, step=trainer.global_step)
					
					print(f"Logged statistics for {k} at step {trainer.global_step}: {_data}")
					
					_in = input_td[(self.ref,  k)] * self.scale[(self.ref,k)] + self.loc[(self.ref,k)]
					_in = self._to_img(_in)
					_videos = [_in]

					if self._log_output:
						_out = input_td[("output",  k)] * self.scale[(self.ref,k)] + self.loc[(self.ref,k)]
						_out = self._to_img(_out)
						_videos.append(_out)

					trainer.logger.log_video(f"Reconstructions {k}", 
								videos=_videos, 
								step=trainer.global_step, fps=[10,]*len(_videos),
								format=["gif"]*len(_videos))
					
					if self.unwrap_images:
						_uw_videos = [self.unwrap_lp(_in)]

						if self._log_output:
							_uw_videos.append(self.unwrap_lp(_out))

						trainer.logger.log_video(f"Unwrapped Reconstructions {k}", 
									videos=_uw_videos, 
									step=trainer.global_step, fps=[10,]*len(_uw_videos),
									format=["gif"]*len(_uw_videos))
					
	def _to_img(self, imgs):
		imgs = imgs.detach().cpu().numpy()
		#imgs = ((imgs+1)/2  * 255).astype(np.uint8)
		imgs = (imgs*255).astype(np.uint8)
		return imgs

	def unwrap_lp(self, imgs):
		#imgs = imgs.detach().cpu().numpy().transpose(0, 2, 3, 1)
		#imgs = ((imgs+1)/2  * 255).astype(np.uint8)

		imgs = imgs.transpose(0, 2, 3, 1)

		b, h, w, c = imgs.shape

		out_imgs = np.zeros((b, h, h, c), dtype=np.uint8)
		for i in range(b):
			out_imgs[i] = cv.warpPolar(imgs[i],
										maxRadius=h//2,
										dsize=(h, h),
										center=(h // 2, h / 2),
										flags=cv.WARP_POLAR_LOG + cv.WARP_INVERSE_MAP + cv.WARP_FILL_OUTLIERS
									)
		
		return out_imgs.transpose(0, 3, 1, 2)  # (b, c, h, w)

	
	def _get_input_td(self, datamodule):
		dl = datamodule.val_dataloader()
		
		input_td =[]

		for i, td in enumerate(dl):
			input_td.append(td[0])

			if i >= 5:
				break
				
		return torch.cat(input_td, dim=0)
	
class LogStatsCallback(pl.Callback):
	"""
	Logs statistics of the input, target and output tensors during training.
	"""
	def __init__(self, use_target=False, take_k_per_batch:int = 20):
		super().__init__()
		#self.every_n_epochs = every_n_epochs

		self._buffer = TensorDict()
		#if isinstance(keys, str):
		#	self._keys = [keys,]	
		#elif isinstance(keys, tuple):
		#	self._keys = [keys,] # consider a tuple as a single nested key
		#else:
		#	self._keys = keys

		self._val_buffer = []
		self._use_target = use_target
		self._t = take_k_per_batch

		self._in_keys = []
		self._out_keys = []

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module: _LightningModule, outputs, batch: TensorDict, batch_idx, dataloader_idx = 0):
		# if batch_idx == 0: # the first batch has 
		# 	return
		#for k in self._keys:
		#	if k in batch.keys(include_nested=True) and not "output" in k:
		#		_keys.append(k)
		if len(self._in_keys) == 0:
			for k in pl_module.module.out_keys:
				if k[0] == "output":
					j = tuple(["input"] + list(k[1:]))

					if j in batch.keys(include_nested=True):
						self._in_keys.append(j)
						self._out_keys.append(k)

			for k in pl_module.module.in_keys:
				self._in_keys.append(k)

		_local_batch = batch.detach().select(*self._in_keys).reshape(-1)
		idxs = torch.randperm(_local_batch.shape[0])

		self._val_buffer.append(_local_batch[idxs[:self._t]]) # take T random samples to avoid OOM

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module: _LightningModule):
		# Aggregate all batches
		val_td: TensorDict = torch.cat(self._val_buffer, dim=0) # this consumes too much CUDA memory 
		self._val_buffer = []
		
		with torch.no_grad():
			val_td = pl_module(val_td)
			# Here I should compute the output of the model on the validation set
			# BUT I would mess with the frozen backbone if I call model.eval() and then model.train()
			# 
		_data = []
		for k in self._in_keys + self._out_keys:
			_data.append(self._data_stats(val_td, k))

		trainer.logger.log_table(key=f"Validation Statistics {k}",
					columns=["reference", "min", "max", "mean", "std"],
					data=_data, step=trainer.global_step)
	
	@classmethod
	def _data_stats(cls, td:TensorDict, key: str | Tuple[str]):
		_td = torch.transpose(td[key], 0, 1) # put channel first
		_td = _td.reshape(_td.shape[0], -1) # (C, Nx...), flatten all but channel dim
		return ['/'.join(key) if isinstance(key, tuple) else key,
			"\n".join((map(lambda t: str(t.item()), _td.amin(dim=1)))),
			"\n".join((map(lambda t: str(t.item()), _td.amax(dim=1)))),
			"\n".join((map(lambda t: str(t.item()), _td.mean(dim=1)))),
			"\n".join((map(lambda t: str(t.item()), _td.std(dim=1 ))))]
	
	

class LogPacMap(pl.Callback):
	"""
	https://pypi.org/project/pacmap/
	"""
	
	def __init__(self, every_n_epochs: int = 1, pacmap_kwargs={}):
		super().__init__()
		import pacmap # delay import until needed

		self.every_n_epochs = every_n_epochs

		self.pacmap = partial(pacmap.PaCMAP, **dict(pacmap_kwargs))

		self.features_q = {}
		self.features_k = {}
		self._last_logged_epoch = 0

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):
		for key in outputs.keys():
			if not key.startswith("features_"):
				continue

			if not key.endswith("q"):
				continue

			tgt_key = key[:-1] + "k"
			if not key in self.features_q:
				self.features_q[key] = []
				self.features_k[tgt_key] = []

			if not tgt_key in outputs:
				continue

			self.features_q[key].append(outputs[key].detach().cpu().numpy())
			self.features_k[tgt_key].append(outputs[tgt_key].detach().cpu().numpy())
	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		self.features_q = {k: np.concatenate(v, axis=0) for k, v in self.features_q.items()}
		self.features_k = {k: np.concatenate(v, axis=0) for k, v in self.features_k.items()}

		# Fit the concatenation of all features_q OR fit only one modality and transform the others?
		# IT makes less sense to try and fit all features together, as they likely differ (in the beginning) and we
		# would "average out" these differences in the representation.
		# So we fit only one modality and transform the others.
		# Here we pick the first modality available.
		fitting_q = next(iter(self.features_q.values()))

		embedding = self.pacmap()
		embedding.fit(fitting_q)

		repr_q = {}
		repr_k = {}
		for k, v in self.features_q.items():
			repr_q[k] = embedding.transform(v)
		for k, v in self.features_k.items():
			repr_k[k] = embedding.transform(v)

		for k, rq in repr_q.items():
			self._log_pacmap(trainer, rq, repr_k[k[:-1]+"k"], key=k)

		

	def _log_pacmap(self, trainer, repr_q, repr_k, key:str):
		fig, ax = plt.subplots(1,1)
		ax.scatter(repr_q[:, 0], repr_q[:, 1], s=1, c=np.arange(repr_q.shape[0]), cmap=plt.get_cmap("Blues"), alpha=0.5)
		ax.scatter(repr_k[:, 0], repr_k[:, 1], s=1, c=np.arange(repr_k.shape[0]), cmap=plt.get_cmap("Oranges"), alpha=0.5)
		ax.axis("off")
		ax.axis("equal")
		ax.set_xticks([])
		ax.set_yticks([])

		fig.canvas.draw()

		trainer.logger.log_image("val/PaCMAP/"+key, 
			[PIL.Image.frombytes('RGBA', fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),],
				step=trainer.global_step,
		)
	
	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.features_q = {}
		self.features_k = {}

