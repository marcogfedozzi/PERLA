import torch
from torch import Tensor
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
import lightning.pytorch as pl

import numpy as np
import cv2 as cv
from functools import partial
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional
from lightning.pytorch.utilities import rank_zero_only
import PIL
from babybotreprise.training.utils import _LightningModule
import logging
from PIL import Image, ImageDraw, ImageFont



class LogGeneratedVideoCallback(pl.Callback):
	def __init__(self, every_n_epochs=1, unwrap_images=True, use_target=False, log_input_only=False):
		super().__init__()

		self.input_td_list = None  # Images to reconstruct during training
		# Only save those images every N epochs (otherwise tensorboard gets quite large)
		self.every_n_epochs = every_n_epochs
		self._last_logged_epoch = 0

		self.unwrap_images = unwrap_images
		self._process_img = self.unwrap_lp if unwrap_images else self._to_img

		self.ref = "target" if use_target else "input"
		self.loc = 0
		self.scale = 1
		self._log_output = not log_input_only
		self._log_target = use_target




	def _sanitize_loc_scale(self, td: TensorDict, val):
		if not isinstance(val, Dict):
			val = {(self.ref,k): val for k in td[self.ref].keys()}
		return val
	
	@classmethod
	def _data_stats(cls, td:TensorDict, ref: str, key: str):
		return [ref,
			td[(ref,  key)].min().item(),
			td[(ref,  key)].max().item(),
			td[(ref,  key)].mean().item(),
			td[(ref,  key)].std().item()]
	

	
	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch: TensorDict, batch_idx, dataloader_idx = 0):
		"""Fill input td with this batch IIF batch_idx is 1
		
		Only keep the elements of the tensor from a specific buffer (e.g. 0).
		"""

		assert  ("index", "buffer_ids") in batch.keys(include_nested=True) and \
						("index", "index") in batch.keys(include_nested=True) ,\
						"Expected to receive trajectory and time indexes of batch under key 'index'"

		# TODO: handle case in which ("index", "buffer_ids") is not present
		self.input_td_list.append((batch[batch[("index", "buffer_ids")] == 0]).detach())
	
	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.input_td_list = []

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch
		
		# Reconstruct images
		_unsorted_input_td: TensorDict = torch.cat(self.input_td_list)
		_, indexes = torch.sort(_unsorted_input_td[("index", "index")])

		input_td = _unsorted_input_td[indexes]

		loc, scale = trainer.datamodule.norm_loc_scale
		self.loc = self._sanitize_loc_scale(input_td, 0 if not loc else loc)
		self.scale = self._sanitize_loc_scale(input_td, 1 if not scale else scale)
		image_sets = {"input": {}, "output": {}, "uw_input": {}, "uw_output": {}}

		with torch.no_grad():
			input_td = pl_module(input_td)

		for k in input_td["input"].keys():

			if input_td[("input",  k)].ndim == 4:
				# This is an image given the number of dimensions
				#_data = []
				#_data.append(self._data_stats(input_td, "input", k))
				#
				#if self._log_target:
				#	_data.append(self._data_stats(input_td, "target", k))
				#
				#if self._log_output:
				#	_data.append(self._data_stats(input_td, "output", k))
				#
				#trainer.logger.log_table(key=f"Statistics {k}",
				#			columns=["reference", "img_min", "img_max", "img_mean", "img_std"],
				#			data=_data, step=trainer.global_step)
				
				# if possible, take only the steps with a given buffer_ids (0) and sort by index
				_input_images = input_td[(self.ref,  k)]
				if self._log_output:
					_output_images = input_td[("output",  k)]
				
				_in = _input_images * self.scale[(self.ref,k)] + self.loc[(self.ref,k)]
				_in = self._to_img(_in)
				image_sets["input"][k] = _in

				if self.unwrap_images:
						image_sets["uw_input"][k] = self.unwrap_lp(_in)

				#_videos = [_in]

				if self._log_output:
					_out = _output_images * self.scale[(self.ref,k)] + self.loc[(self.ref,k)]
					_out = self._to_img(_out)
					image_sets["output"][k] = _out

					if self.unwrap_images:
							image_sets["uw_output"][k] = self.unwrap_lp(_out)

					#_videos.append(_out)

		# input_images contains now a list of ordered frames for each key 'k'
		# where 'k' is something like 'eye_left', 'eye_right', etc.
		# Now instead of logging them separately we create a new sequence of
		# images that combines them side by side, so that in a single frame
		# we have the same image as seen by each key 'k'

		# Combine images side by side
		
		for is_name, i_set in image_sets.items():
			if not i_set:
				continue

			# Normalize images to (T, H, W, 3)
			def _normalize(imgs: np.ndarray) -> np.ndarray:
				arr = imgs
				if arr.ndim == 3:
					# (T, H, W) -> (T, 1, H, W)
					arr = arr[:,None]
				if arr.shape[1] == 1:
					arr = np.repeat(arr, 3, axis=-1)
				return arr

			# Inspect first image to get sizes
			sample = next(iter(i_set.values()))
			sample = _normalize(sample)
			num_frames, _, h, w = sample.shape

			num_modalities = len(i_set)

			# Create label strip using PIL
			label_h = max(18, int(0.06 * h))
			canvas_w = num_modalities * w
			label_img = Image.new("RGB", (canvas_w, label_h), color=(255, 255, 255))
			draw = ImageDraw.Draw(label_img)
			try:
				font = ImageFont.load_default()
			except Exception:
				font = None

			# Draw each key label centered above its column
			for idx, key in enumerate(i_set.keys()):
				x0 = idx * w
				xc = x0 + w // 2
				yc = label_h // 2
				text = str(key)
				# compute text size

				draw.text([xc,yc], text, fill=(0, 0, 0), font=font, anchor='ms')


			label_arr = np.array(label_img, dtype=np.uint8).transpose(2,0,1)

			# Prepare combined frames with space for label strip
			combined_frames = np.ones((num_frames, 3, label_h + h, canvas_w), dtype=np.uint8) * 255

			# Fill label strip for every frame
			combined_frames[:, :, :label_h, :] = label_arr[None]

			# Paste each modality into the combined frames
			for idx, (key, imgs) in enumerate(i_set.items()):
				imgs = _normalize(imgs)
				x0 = idx * w
				combined_frames[:, :, label_h:label_h + h, x0:x0 + w] = imgs

			videos = [combined_frames] # expected T, C H, W

			trainer.logger.log_video(
				is_name,
				videos=videos,
				step=trainer.global_step, fps=[4,],
				format=["mp4"],
			)
				
					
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
	
	def __init__(self, every_n_epochs: int = 1, pacmap_kwargs={}, fit_first_only=False):
		super().__init__()
		import pacmap # delay import until needed

		self.every_n_epochs = every_n_epochs

		self.pacmap = partial(pacmap.PaCMAP, **dict(pacmap_kwargs))

		self.features_q = {}
		self.features_k = {}
		self._last_logged_epoch = 0
		self.fit_first_only = fit_first_only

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

		repr_q = {}
		repr_k = {}

		if self.fit_first_only:
			fitting_q = next(iter(self.features_q.values()))

			embedding = self.pacmap()
			embedding.fit(fitting_q)
			for k, v in self.features_q.items():
				repr_q[k] = embedding.transform(v)
			for k, v in self.features_k.items():
				repr_k[k] = embedding.transform(v)

		else:
			for q, v in self.features_q.items():
				k = q[:-1] + "k"
				embedding = self.pacmap()
				embedding.fit(v)
				repr_q[q] = embedding.transform(v)	
				repr_k[k] = embedding.transform(self.features_k[k])
				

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

class LogSimilarityMatrixCallback(pl.Callback):
	"""
	Logs similarity matrices between features of different modalities.
	"""
	
	def __init__(self, every_n_epochs: int = 1, keys_to_compare: List[Tuple[str]] = [], max_display: Optional[int] = None):
		super().__init__()
		import pacmap # delay import until needed

		self.every_n_epochs = every_n_epochs

		self.features = {}
		self._last_logged_epoch = 0
		self.keys_to_compare = keys_to_compare
		self.M = max_display

		self._all_keys = set()
		for pair in keys_to_compare:
			self._all_keys.update(pair)


	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):
		if batch_idx != 1:
			return  # only log from the first batch to avoid OOM
		
		for key in outputs.keys():

			if not key.startswith("projection_"):
				continue

			clean_key = key.split("projection_")[1]

			if not clean_key in self._all_keys:
				continue

			self.features[clean_key] = outputs[key].detach().cpu()

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		for pair in self.keys_to_compare:
			if pair[0] not in self.features.keys() or pair[1] not in self.features.keys():
				continue

			feat_1 = self.features[pair[0]]
			feat_2 = self.features[pair[1]]

			z = torch.cat([feat_1, feat_2], dim=0)
			if self.M is not None and z.shape[0] > 2*self.M:
				sim = torch.nn.functional.cosine_similarity(z[:self.M, None], z[None, :self.M], dim=-1).numpy()
			else:
				sim = torch.nn.functional.cosine_similarity(z[:, None], z[None, :], dim=-1).numpy()

			fig, ax = plt.subplots(figsize=(4, 4))
			im = ax.imshow(sim, vmin=-1, vmax=1, cmap="RdBu")
			ax.set_title(f"{pair[0]} v {pair[1]}")
			fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
			fig.canvas.draw()

			trainer.logger.log_image(f"sim/{pair[0]}_{pair[1]}",[PIL.Image.frombytes('RGBA', fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),], step=trainer.global_step)
		