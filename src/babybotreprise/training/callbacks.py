import torch
from tensordict import TensorDict
import lightning.pytorch as pl

import numpy as np
from numpy.typing import NDArray
import cv2 as cv
from functools import partial
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List, Optional, Callable
from lightning.pytorch.utilities import rank_zero_only
import PIL
from babybotreprise.training.utils import _LightningModule
from babybotreprise.training.simclr_tt import _Lit_SimCLR_TT_Twin
import logging
from PIL import Image, ImageDraw, ImageFont
import torch.nn.functional as F
from torchmetrics.classification import BinaryConfusionMatrix, BinaryPrecisionRecallCurve
from torchmetrics import R2Score, Metric
from collections import defaultdict


class LogGeneratedVideoCallback(pl.Callback):
	def __init__(self, every_n_epochs=1, unwrap_images=True, log_input=True, log_target=False,  log_output=False, 
							fps=4, max_video_len=500):
		super().__init__()

		self.input_td_list = None  # Images to reconstruct during training
		# Only save those images every N epochs (otherwise tensorboard gets quite large)
		self.every_n_epochs = every_n_epochs
		self._last_logged_epoch = 0

		self.unwrap_images = unwrap_images
		self._process_img = self.unwrap_lp if unwrap_images else self._to_img
		self.max_video_len = max_video_len

		self.loc = 0
		self.scale = 1
		self._to_log = []
		self.fps = fps

		for (ref, to_log) in zip(["input", "target", "output"], [log_input, log_target, log_output]):
			if to_log:
				self._to_log.append(ref)


	def _sanitize_loc_scale(self, td: TensorDict, val):
		if not isinstance(val, Dict):
			val = {(ref,k): val for ref in self._to_log for k in td[ref].keys()}
		return val
	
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

		input_td = _unsorted_input_td[indexes[:self.max_video_len]]

		loc, scale = trainer.datamodule.norm_loc_scale
		self.loc = self._sanitize_loc_scale(input_td, 0 if not loc else loc)
		self.scale = self._sanitize_loc_scale(input_td, 1 if not scale else scale)
		image_sets = {ref: {} for ref in self._to_log}
		image_sets.update({"uw_"+ref: {} for ref in self._to_log})

		w_max = 0
		h_max = 0
		N_max = 0

		def _check_max(img, N_max, h_max, w_max):
			
			N, C, H, W = img.shape
			h_max = H if H > h_max else h_max
			w_max = W if W > w_max else w_max
			N_max = N if N > N_max else N_max

			return N_max, h_max, w_max

		#with torch.no_grad():
		#	input_td = pl_module(input_td)

		for ref in self._to_log:
			if ref not in input_td:
				continue

			for k in input_td[ref].keys():

				if input_td[(ref,  k)].ndim == 4:				
					# if possible, take only the steps with a given buffer_ids (0) and sort by index
					_images = input_td[(ref,  k)]
					
					_img = _images * self.scale[(ref,k)] + self.loc[(ref,k)]
					_img = self._to_img(_img)
					image_sets[ref][k] = _img
					N_max, h_max, w_max = _check_max(_img, N_max, h_max, w_max)

					if self.unwrap_images:
						_uw_img = self.unwrap_lp(_img)
						image_sets["uw_"+ref][k] = _uw_img
						N_max, h_max, w_max = _check_max(_uw_img, N_max, h_max, w_max)
		# input_images contains now a list of ordered frames for each key 'k'
		# where 'k' is something like 'eye_left', 'eye_right', etc.
		# Now instead of logging them separately we create a new sequence of
		# images that combines them side by side, so that in a single frame
		# we have the same image as seen by each key 'k'

		# Combine images side by side
		
		# Normalize images to (T, H, W, 3)
		def _normalize(imgs: NDArray) -> NDArray:
			arr = imgs
			if arr.ndim == 3:
				# (T, H, W) -> (T, 1, H, W)
				arr = arr[:,None]
			if arr.shape[1] == 1:
				arr = np.repeat(arr, 3, axis=-1)
			return arr

		def _pad(img: NDArray, h: int, w: int) -> NDArray:
			H = h
			W = w
			N, C, _h, _w = img.shape
			if _h == H and _w == W: return img
			if H < _h or W < _w:
				raise ValueError("_pad function can only pad images to larger size")

			padded_image = np.ones((N, C, H, W), dtype=img.dtype)
			if img.dtype == np.uint8:
				padded_image *= 255

			t = (H - _h) // 2
			l = (W - w) // 2
			
			padded_image[:,:,t:t+_h, l:l+_w] = img

			return padded_image


		
		num_modalities = 0
		for is_name, i_set in image_sets.items():
			if not i_set:
				continue
			num_modalities += len(i_set)

		num_frames, h, w = N_max, h_max, w_max

		# Create label strip using PIL
		label_h = max(18, int(0.06 * h))
		canvas_w = num_modalities * w
		label_img = Image.new("RGB", (canvas_w, label_h), color=(255, 255, 255))
		draw = ImageDraw.Draw(label_img)
		try:
			font = ImageFont.load_default(size=8)
		except Exception:
			font = None

		# Draw each key label centered above its column
		idx = 0
		for is_name, i_set in image_sets.items():
			for key in i_set.keys():
				x0 = idx * w
				xc = x0 + w // 2
				yc = label_h // 2
				text = is_name + "_" + str(key)
				# compute text size

				draw.text([xc,yc], text, fill=(0, 0, 0), font=font, anchor='ms')
				idx += 1
			
		label_arr = np.array(label_img, dtype=np.uint8).transpose(2,0,1)

		# Prepare combined frames with space for label strip
		combined_frames = np.ones((num_frames, 3, label_h + h, canvas_w), dtype=np.uint8) * 255

		# Fill label strip for every frame
		combined_frames[:, :, :label_h, :] = label_arr[None]

		# Paste each modality into the combined frames
		
		idx = 0
		for is_name, i_set in image_sets.items():
			for key, imgs in i_set.items():
				imgs = _normalize(imgs)
				imgs = _pad(imgs, h, w)
				x0 = idx * w
				combined_frames[:, :, label_h:label_h + h, x0:x0 + w] = imgs
				idx += 1
					

		videos = [combined_frames] # expected T, C H, W

		trainer.logger.log_video(
			"observation",
			videos=videos,
			step=trainer.global_step, fps=[self.fps,],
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

		#_local_batch = batch.detach().select(*self._in_keys).reshape(-1)
		_local_batch = batch.detach().cpu().reshape(-1)

		to_take = self._t

		# Use the selection mask, if present
		if "mask" in _local_batch.keys():
			_local_batch = _local_batch[_local_batch["mask"]]

			to_take = min(self._t, len(_local_batch))

		idxs = torch.randperm(_local_batch.shape[0])

		self._val_buffer.append(_local_batch[idxs[:to_take]]) # take T random samples to avoid OOM

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module: _LightningModule):
		# Aggregate all batches
		val_td: TensorDict = torch.cat(self._val_buffer, dim=0) # this consumes too much CUDA memory 
		self._val_buffer = []
		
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
	
	def __init__(self, every_n_epochs: int = 1, pacmap_kwargs={}, fit_first_only=False, fit_together=False):
		super().__init__()
		import pacmap # delay import until needed

		self.every_n_epochs = every_n_epochs

		self.pacmap = partial(pacmap.PaCMAP, **dict(pacmap_kwargs))

		self.features_q = {}
		self.features_k = {}
		self.trajectories 	= []
		self.indexes 		= []
		self._last_logged_epoch = 0
		self.fit_first_only = fit_first_only
		self.fit_together = fit_together

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):	

		for key in outputs.keys():
			if not key.startswith("features_"):
				continue

			if not key.endswith("q"):
				continue

			tgt_key = key[:-1] + "k"

			# Only keep keys that are in both q and k ("now" and "next")
			if not tgt_key in outputs:
				continue

			if not key in self.features_q:
				self.features_q[key] = []
				self.features_k[tgt_key] = []


			self.features_q[key].append(outputs[key].detach().cpu().numpy())
			self.features_k[tgt_key].append(outputs[tgt_key].detach().cpu().numpy())

		self.indexes.append(outputs["index"].detach().cpu().numpy())
		self.trajectories.append(outputs["trajectory"].detach().cpu().numpy())

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		self.features_q = {k: np.concatenate(v, axis=0) for k, v in self.features_q.items()}
		self.features_k = {k: np.concatenate(v, axis=0) for k, v in self.features_k.items()}

		indexes = np.concatenate(self.indexes)
		trajectories = np.concatenate(self.trajectories)

		# Sort features by trajectory and index, to correctly color the pacmap
		# Actually no, simply use the indexes as value for the cmap (WARN: all trajectory will have same color, should I differentiate it somehow?)


		repr_q = {}
		repr_k = {}

		if self.fit_together:
			all_q = np.concatenate(list(self.features_q.values()))
			embedding = self.pacmap()

			embedding.fit(all_q)
			
			for k, v in self.features_q.items():
				repr_q[k] = embedding.transform(v)[trajectories==0]
			for k, v in self.features_k.items():
				repr_k[k] = embedding.transform(v)[trajectories==0]

			indexes = indexes[trajectories==0]

			self._log_multi_pacmap(trainer, repr_q, repr_k, indexes=indexes)

		else:
			# Fit the concatenation of all features_q OR fit only one modality and transform the others?
			# IT makes less sense to try and fit all features together, as they likely differ (in the beginning) and we
			# would "average out" these differences in the representation.
			# So we fit only one modality and transform the others.
			# Here we pick the first modality available.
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
				self._log_pacmap(trainer, rq, repr_k[k[:-1]+"k"], key=k, indexes=indexes)

	def _draw_pacmap(self, ax, repr_q, repr_k, marker='o', key=None, indexes=None):

		
		label = key.split('_')[-1] if key else ''

		indexes = indexes if indexes is not None and len(indexes) > 0 else np.arange(repr_q.shape[0])

		ax.scatter(repr_q[:, 0], repr_q[:, 1], marker=marker, s=10, edgecolor=None, c=indexes, cmap=plt.get_cmap("Blues"), alpha=0.2, label=label)
		ax.scatter(repr_k[:, 0], repr_k[:, 1], marker=marker, s=10, edgecolor=None, c=indexes, cmap=plt.get_cmap("Oranges"), alpha=0.2, label='next_'+label)

	def _log_multi_pacmap(self, trainer, repr_q, repr_k, indexes=None):
		
			fig, ax = plt.subplots(1,1)
			ax.axis("off")
			ax.axis("equal")
			ax.set_xticks([])
			ax.set_yticks([])

			for (k, rq), mark in zip(repr_q.items(), ('.','x','^', ',', 'd', 's')): # ('o', 'X', 'D', 's')
				self._draw_pacmap(ax, rq, repr_k[k[:-1]+"k"], marker=mark, key=k, indexes=indexes)
			
			ax.legend()
			fig.canvas.draw()

			trainer.logger.log_image("val/PaCMAP/", 
				[PIL.Image.frombytes('RGBA', fig.canvas.get_width_height(),
					fig.canvas.buffer_rgba()),],
					step=trainer.global_step,
			)

			plt.close()

	
	def _log_pacmap(self, trainer, repr_q, repr_k, key:str, indexes=None):
		fig, ax = plt.subplots(1,1)
		self._draw_pacmap(ax, repr_q, repr_k, key=key, indexes=indexes)
		ax.axis("off")
		ax.axis("equal")
		ax.set_xticks([])
		ax.set_yticks([])

		ax.legend()

		fig.canvas.draw()

		trainer.logger.log_image("val/PaCMAP/"+key, 
			[PIL.Image.frombytes('RGBA', fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),],
				step=trainer.global_step,
		)

		plt.close()


	
	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):

		self.features_q = {}
		self.features_k = {}
		
		self.trajectories 	= []
		self.indexes 		= []

class LogSimilarityMatrixCallback(pl.Callback):
	"""
	Logs similarity matrices between features of different modalities.
	"""

	TARGET_PREFIX = "target_"
	
	def __init__(self, every_n_epochs: int = 1, keys_to_compare: List[Tuple[str]] = [], max_display: Optional[int] = None):
		super().__init__()
		import pacmap # delay import until needed

		self.every_n_epochs = every_n_epochs

		self.features = {}
		self._last_logged_epoch = -1e3 # log the first epoch by setting this low
		self.keys_to_compare = keys_to_compare
		self.M = max_display

		self._all_keys = set()
		for pair in keys_to_compare:
			self._all_keys.update(pair)

		self.sim = {pair: None for pair in self.keys_to_compare}


	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch: TensorDict, batch_idx, dataloader_idx = 0):
		#if batch_idx != 1:
		#	return  # only log from the first batch to avoid OOM
		#for key in outputs.keys():
#
		#	if not key.startswith(self.TARGET_PREFIX):
		#		continue
#
		#	clean_key = key.split(self.TARGET_PREFIX)[1]
#
		#	if not clean_key in self._all_keys:
		#		continue
#
		#	self.features[clean_key] = outputs[key].detach().cpu()

		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		for pair in self.keys_to_compare:
			feats = []
			for k in pair:
				feat = outputs.get(self.TARGET_PREFIX+k, None)
				if feat is None:
					break
				feats.append(feat.detach().cpu())

			if len(feats) < len(pair): continue
			
			sim = self._compute_similarity(*feats)

			if self.sim[pair] is None:
				self.sim[pair] = sim

			else:
				self.sim[pair] = (self.sim[pair]*batch_idx + sim)/(batch_idx+1) # running average



	def _compute_similarity(self, feat_1, feat_2):

		z = F.normalize(torch.cat([feat_1, feat_2], dim=0), dim=1)
		if self.M is not None and z.shape[0] > 2*self.M:
			sim = torch.nn.functional.cosine_similarity(z[:self.M, None], z[None, :self.M], dim=-1).numpy()
		else:
			sim = torch.nn.functional.cosine_similarity(z[:, None], z[None, :], dim=-1).numpy()

		return sim

		
	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		for pair, sim in self.sim.items():
			if sim is None: continue

			fig, ax = plt.subplots(figsize=(4, 4))
			im = ax.imshow(sim, vmin=-1, vmax=1, cmap="RdBu")
			ax.set_title(f"{pair[0]} v {pair[1]}")
			fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
			fig.canvas.draw()

			trainer.logger.log_image(f"val/sim/{pair[0]}_{pair[1]}",[PIL.Image.frombytes('RGBA', fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),], step=trainer.global_step)
			plt.close()

	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		# Reset all similarity average matrices
		for pair in self.sim:
			self.sim[pair] = None

class LogSimilarityMetricsCallback(pl.Callback):
	def __init__(self, every_n_epochs: int = 1):
		
		self.every_n_epochs = every_n_epochs
		self._last_logged_epoch = {k: 0 for k in ("train", "val")}

		self.batch_to_log = {k: None for k in ("train", "val")}

	@classmethod
	def _cs_stats(cls, a_q: torch.Tensor, a_k: torch.Tensor, traj_ids: torch.Tensor, time_indices: torch.Tensor, module: _Lit_SimCLR_TT_Twin):
			"""Lightweight per-component stats.

			To avoid expensive global reductions every validation step we keep only
			simple aggregated statistics and the fraction of "weak" anchors.
			"""
			z = torch.cat((a_q.detach(), a_k.detach()), dim=0)
			sim = F.cosine_similarity(z[:, None], z[None, :], dim=-1)

			# positives/negatives as used by the loss; reshape to per-anchor rows
			pos = module.loss._get_positive_samples(sim).reshape(module.loss.N, -1)
			mask = module.loss._get_dynamic_negative_mask(traj_ids, time_indices)
			neg = module.loss._get_negative_samples(sim, mask).reshape(module.loss.N, -1)

			neg = neg[torch.isfinite(neg)] # filter out -inf values corresponding to invalid negatives, which would mess up the stats

			# flattened aggregates (cheap)
			pos_flat = pos.reshape(-1)
			neg_flat = neg.reshape(-1)

			# per-anchor median (used to detect anchors with consistently weak positives)
			pos_per_median = pos.median(dim=1).values

			# fraction of anchors whose median positive similarity is below threshold
			weak_thresh = 0.1
			pos_weak_frac = float((pos_per_median < weak_thresh).float().mean().item())

			return {
				"pos_cs_mean": float(pos_flat.mean().item()),
				"neg_cs_mean": float(neg_flat.mean().item()),
				"pos_cs_std": float(pos_flat.std().item()),

				"neg_cs_std": float(neg_flat.std().item()),
				# fraction of anchors with weak positives (new lightweight metric)
				"pos_weak_frac": pos_weak_frac,
			}


	def _compute_metrics(self, x, keys, module):
		metrics = {}
		for key, t in keys.items():
			_m = self._cs_stats(x[("embedding", t[0])], x[("embedding", t[1])], x[("index","buffer_ids")], x[("index","index")],module)
			metrics.update({f"{key}_{k}": v for k, v in _m.items()})

		return metrics
	

	def on_x_batch_end(self, trainer, pl_module: _Lit_SimCLR_TT_Twin, outputs, batch: TensorDict, batch_idx, dataloader_idx = 0, stage: str = ""):
		if batch_idx != 1:
			return  # only log from the first batch to avoid OOM
		
		self.batch_to_log[stage] = batch.detach().cpu()

	def on_x_epoch_start(self, trainer, pl_module, stage):
		self.batch_to_log[stage] = None


	def on_x_epoch_end(self, trainer, pl_module: _Lit_SimCLR_TT_Twin, stage: str):
		
		if trainer.current_epoch - self._last_logged_epoch[stage] < self.every_n_epochs or self.batch_to_log[stage] is None:
			return

		self._last_logged_epoch[stage] = trainer.current_epoch
		metrics_keys = {}

		h = self.batch_to_log[stage]["embedding"]
		
		for branch, keys in pl_module.BRANCH_KEYS.items():
			if keys[0] in h.keys() and keys[1] in h.keys():
				metrics_keys[branch] = keys
		
		metrics = self._compute_metrics(self.batch_to_log[stage], keys=metrics_keys, module=pl_module)
		
		trainer.logger.log_metrics({f'{stage}_loss/{out_k if isinstance(out_k, str) else "/".join(out_k)}': l for out_k ,l in metrics.items()}, trainer.global_step)

	
	def on_validation_epoch_end(self, trainer, pl_module):
		return self.on_x_epoch_end(trainer, pl_module, "val")
	
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):
		return self.on_x_batch_end(trainer, pl_module, outputs, batch, batch_idx, dataloader_idx, "val")
	
	def on_validation_epoch_start(self, trainer, pl_module):
		return self.on_x_epoch_start(trainer, pl_module, "val")
	
	
	def on_train_epoch_end(self, trainer, pl_module):
		return self.on_x_epoch_end(trainer, pl_module, "train")
	
	def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):
		return self.on_x_batch_end(trainer, pl_module, outputs, batch, batch_idx, dataloader_idx, "train")
	
	def on_train_epoch_start(self, trainer, pl_module):
		return self.on_x_epoch_start(trainer, pl_module, "train")
	
class LogRegressed2DPosCallback(pl.Callback):
	"""
	A callback module that logs the view of one of the eyes, displaying the
	2D position of a target and generated point on it. This could represent
	either the target of attention or the controlled toy.
	"""
	
	def __init__(self, every_n_epochs=1, nrows=5, ncols=5, 
			  in_key_pos2d: str | Tuple[str] = ("input", "toy", "pos2d"), 
			  in_key_plot: str | Tuple[str] = ("input", "eye_left"),
			  ):
		
		self.every_n_epochs = every_n_epochs
		self._last_logged_epoch = 0
		self.input_td_list = []

		self.nrows = nrows
		self.ncols = ncols

		def check_keys(maybe_key_list):
			out = None
			if isinstance(maybe_key_list, (tuple, list)):
				k = list(maybe_key_list)
				assert k[0] == "input", f"Expected keys to contain a sequence of strings, the first being `input`, found {maybe_key_list} instead"
				k[0] = "output"
				out = tuple(k)
			
			return maybe_key_list, out
		
		self.in_key_pos2d, self.out_key_pos2d = check_keys(in_key_pos2d)

		self.in_key_plot = in_key_plot

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch: TensorDict, batch_idx, dataloader_idx = 0):
		# take the mask
		# store only the images with true mask element
		self.input_td_list.append(batch[batch["mask"]].detach().cpu())
	

	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.input_td_list = []

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		# select randomly only nrow x ncol images to plot
		_all_input_td: TensorDict = torch.cat(self.input_td_list)
		#sub_input_td = _all_input_td[torch.randperm(len(_all_input_td))[:self.nrows*self.ncols]]
		sub_input_td = _all_input_td[:self.nrows*self.ncols]

		imgs = sub_input_td[self.in_key_plot].numpy() # [B, H, W, 3]

		fig, axes = plt.subplots(self.nrows, self.ncols, figsize=(10,10))
		for i, ax in enumerate(axes.flatten()):
				if i >= len(imgs):
					break
				ax.axis('off')
				img = imgs[i]
				# Convert (C,H,W) to (H,W,C) if needed
				if img.ndim == 3 and img.shape[0] in (1, 3):
					img = np.transpose(img, (1, 2, 0))
					if img.shape[2] == 1:
						img = img[:, :, 0]
				# Clip values to [0,1] if floats
				if img.dtype != np.uint8:
					img = np.clip(img, 0.0, 1.0)

				ax.axis("off")
				ax.axis("equal")
				ax.set_xticks([])
				ax.set_yticks([])

				ax.imshow(img, cmap='gray' if img.ndim == 2 or (img.ndim == 3 and (img.shape[2] == 1)) else None)
				self.draw_point(ax, img, sub_input_td[self.in_key_pos2d][i].numpy(), 'r', write_title=True)

				if self.out_key_pos2d is not None and \
					self.out_key_pos2d in sub_input_td.keys(include_nested=True, leaves_only=True):

					self.draw_point(ax, img, sub_input_td[self.out_key_pos2d][i].numpy(), 'b')

		plt.tight_layout()

		fig.canvas.draw()
		
		trainer.logger.log_image(
			"val/pos2d", 
			[PIL.Image.frombytes(
				'RGBA', 
				fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),
			], 
			step=trainer.global_step
		)
		plt.close()


	def draw_point(self, ax, img, normalized_pos2d, color, write_title=False):
		h, w = img.shape[:2]
		
		# Get pixels
		px, py = (normalized_pos2d + 1) / 2
		px = round(px*w)
		py = round(py*h)

		# Draw
		ax.plot(px, py, marker="*", color=color, linewidth=2)
		if write_title:
			ax.set_title(f"x:{px} y:{py}")
			#ax.set_title(normalized_pos2d)

	

class LogClassifiedVisibilityCallback(pl.Callback):
	"""
	A callback module that logs the view of one of the eyes, displaying the
	2D position of a target and generated point on it. This could represent
	either the target of attention or the controlled toy.
	"""
	
	def __init__(self, every_n_epochs=1, in_key_mask: str | Tuple[str] = ("input", "mask")):

		self.every_n_epochs = every_n_epochs
		self._last_logged_epoch = 0

		def check_keys(maybe_key_list):
			out = None
			if isinstance(maybe_key_list, (tuple, list)):
				k = list(maybe_key_list)
				assert k[0] == "input", f"Expected keys to contain a sequence of strings, the first being `input`, found {maybe_key_list} instead"
				k[0] = "output"
				out = tuple(k)
			
			return maybe_key_list, out
		
		self.in_key_mask, self.out_key_mask = check_keys(in_key_mask)

		self._BCM = BinaryConfusionMatrix()
		self._BPR = BinaryPrecisionRecallCurve()


	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch: TensorDict, batch_idx, dataloader_idx = 0):
		# now we compute the confusion matrix and the precision and recall values

		self._BCM.update(batch[self.out_key_mask].detach().cpu(), batch[self.in_key_mask].detach().cpu())
		self._BPR.update(batch[self.out_key_mask], batch[self.in_key_mask])


	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		fig, axes = plt.subplots(1,2, figsize=(20,10))
		
		self._BCM.plot(ax=axes[0], labels=["not visible", "visible"])
		self._BPR.plot(ax=axes[1], score=True)

		self._BCM.reset()
		self._BPR.reset()
		
		plt.tight_layout()
		fig.canvas.draw()
		
		trainer.logger.log_image(
			"val/visible", 
			[PIL.Image.frombytes(
				'RGBA', 
				fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),
			], 
			step=trainer.global_step
		)

		plt.close(fig)
class LogModel(pl.Callback):
	"""Start watching the module only after its setup."""

	def __init__(self, log, log_freq, log_graph):
		self._log = log
		self._log_freq = log_freq
		self._log_graph = log_graph

	def on_fit_start(self, trainer, pl_module):
		try:
			logging.info("The Logger is starting to watch the module.")
			trainer.logger.watch(pl_module, log=self._log, log_freq=self._log_freq, log_graph=self._log_graph)
			
		except Exception as e:
			logging.warning(f"Failed to log model with {e}")

class EvalMultiModality(pl.Callback):

	def __init__(self, vis_key: str, ppc_key: str):

		self._vis_key = vis_key
		self._ppc_key = ppc_key

		self._batch = None
	
	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):
		if dataloader_idx > 0:
			return
		
		self._batch = batch.detach()

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		#if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
		#	return
		#
		#self._last_logged_epoch = trainer.current_epoch


		similarities = {}

		with torch.no_grad():
			# Multmodal symilarity
			similarities["Base-Vis"] = F.cosine_similarity(self._batch["embedding", "zvsq"], 
									   self._batch["embedding", "zvk"], dim=-1).mean().item()
			
			similarities["Base-PPC"] = F.cosine_similarity(self._batch["embedding", "zpsq"], 
									   self._batch["embedding", "zpk"], dim=-1).mean().item()

		
			# No-Proprioception similarity
			noppc_batch = self._batch.copy()

			def zero_ppc_hook(module, inputs, output_td):
				output_td["embedding", "hpq"] = torch.zeros_like(output_td["embedding", "hpq"])
				return output_td
			
			handle_ppc = pl_module.q_net.ppc_encoder.register_forward_hook(zero_ppc_hook)

			noppc_batch = pl_module(noppc_batch)
	
			similarities["NoPPC-Vis"] = similarities["Base-Vis"] - F.cosine_similarity(noppc_batch["embedding", "zvsq"], 
									   self._batch["embedding", "zvk"], dim=-1).mean().item()
			
			similarities["NoPPC-PPC"] = similarities["Base-PPC"] - F.cosine_similarity(noppc_batch["embedding", "zpsq"], 
									   self._batch["embedding", "zpk"], dim=-1).mean().item()

			handle_ppc.remove()
			
			# No-Vision similarity
			novis_batch = self._batch.copy()

			def zero_vis_hook(module, inputs, output_td):
				output_td["embedding", "hvq"] = torch.zeros_like(output_td["embedding", "hvq"])
				return output_td
			
			handle_vis = pl_module.q_net.vis_encoder.register_forward_hook(zero_vis_hook)

			novis_batch = pl_module(novis_batch)
	
			similarities["NoVis-Vis"] = similarities["Base-Vis"] - F.cosine_similarity(novis_batch["embedding", "zvsq"], 
									   self._batch["embedding", "zvk"], dim=-1).mean().item()
			
			similarities["NoVis-PPC"] = similarities["Base-PPC"] - F.cosine_similarity(novis_batch["embedding", "zpsq"], 
									   self._batch["embedding", "zpk"], dim=-1).mean().item()

			handle_vis.remove()
		
		trainer.logger.log_metrics(similarities, trainer.global_step)


class _LogHeatmap(pl.Callback):

	def __init__(self, channel_names: List[str] = [], vmin=None, vmax=None):


		self.avg_metric = {}

		self.history_output = defaultdict(list)

		self.yticklabels = channel_names or 5 # only use ticks if no list is provided

		self.plot_title = None

		self.log_prefix = "heatmap"

		self.vmin = vmin
		self.vmax = vmax

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs: TensorDict, batch: TensorDict, batch_idx, dataloader_idx = 0):
		raise NotImplementedError()
	
	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.avg_metric = {}

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		for outkey, out in self.avg_metric.items():

			self.history_output[outkey].append(out.numpy())


	@rank_zero_only
	#def on_validation_end(self, trainer, pl_module):
	def on_fit_end(self, trainer, pl_module):
		
		for outkey, out in self.avg_metric.items():
			self.log_history(trainer, self.history_output[outkey], outkey)
			


	def log_history(self, trainer, history, logname):
		try:
			import seaborn as sns
		except ImportError:
			logging.error("Failed to import seaborn for heatmap generation")
			raise ImportError()
		
		heatmap_data = np.atleast_2d(np.array(history))

		fig, ax = plt.subplots(figsize=(12, 8))

		sns.heatmap(
			heatmap_data.T, 
			cmap="viridis", 
			ax=ax,
			xticklabels=True, # Shows epoch markers
			yticklabels=self.yticklabels,     # Labels every 5th joint to keep it clean
			vmin=self.vmin, vmax=self.vmax
		)
		ax.set_title(self.plot_title)
		ax.set_ylabel("Index")
		ax.set_xlabel("Validation Epoch")
		fig.canvas.draw()
		
		trainer.logger.log_image(
			f"val/{self.log_prefix}/{logname}",
			[PIL.Image.frombytes(
				'RGBA', 
				fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),
			], 
			step=trainer.global_step # only keep the last one and override older ones
		)

		plt.close(fig)


class LogErrorHeatmap(_LogHeatmap):

	def __init__(self, every_n_epochs=1, channel_names: List[str] = [], vmin=None, vmax=None):

		super().__init__(every_n_epochs, channel_names, vmin=vmin, vmax=vmax)

		self.plot_title = "Reconstruction Error Evolution"

		self.log_prefix = "reconstruction_error"

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs: TensorDict, batch: TensorDict, batch_idx, dataloader_idx = 0):
		# update the average value for each
		for k, v in outputs.items():
			if v.ndim > 0: # loss is not avgd across channel
				v = v.detach().cpu()

				if batch_idx == 0: # initialize
					self.avg_metric[k] = v
				else: # update
					self.avg_metric[k] = ( v + self.avg_metric[k] * batch_idx ) / (batch_idx + 1)


class LogTargetHeatmap(_LogHeatmap):
	_AGGREGATION_MAP = {
		"mean": torch.mean,
		"std": torch.std,
		"abs": torch.norm,
		"range": lambda td, dims: torch.amax(td, dims) - torch.amin(td, dims),
	}

	def __init__(self, target_name: str, aggregation_operation: Callable, every_n_epochs=1, channel_names: List[str] = [], vmin=None, vmax=None):

		super().__init__(every_n_epochs, channel_names, vmin=vmin, vmax=vmax)

		self.plot_name = target_name if isinstance(target_name, str) else ' '.join(target_name)


		self.plot_title = f"{self.plot_name.title()} Evolution"
		self.log_prefix = "target_"+aggregation_operation

		self.avg_metric: 		List[torch.Tensor] = []
		self.history_output: 	List[torch.Tensor] = []

		self.tgt_n = target_name
		self.func = self._AGGREGATION_MAP[aggregation_operation]

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs: TensorDict, batch: TensorDict, batch_idx, dataloader_idx = 0):
		# update the average value for each

		self.avg_metric.append(batch[self.tgt_n].detach().cpu())

	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.avg_metric = []

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		# NOTE: we need to aggregate, with func, over all dimensions except for the channel one
		# since we do not have a time dimension here, the channel dimension will always be 1 [N,C(,H,W)]
		# H, W (or anything else) are optional and only present if the value has spatial or temporal dimensions
		# (e.g. images)

		tensor_metric = torch.cat(self.avg_metric)

		dims = list(range(0, tensor_metric.ndim))
		dims.pop(1) # aggregate along all dimensions except for channel

		aggregated_metric: torch.Tensor = self.func(tensor_metric, dim=dims)
		
		self.history_output.append(aggregated_metric.numpy())
	
	
	@rank_zero_only
	#def on_validation_end(self, trainer, pl_module):
	def on_fit_end(self, trainer, pl_module):
		logname = self.tgt_n if isinstance(self.tgt_n, str) else '_'.join(self.tgt_n)
		self.log_history(trainer, self.history_output, logname)

class LogR2Heatmap(_LogHeatmap):
	def __init__(self, in_key, out_key, channel_names: List[str] = [], vmin=-1, vmax=1):

		super().__init__(channel_names=channel_names, vmin=vmin, vmax=vmax)
		self.in_key = in_key
		self.out_key = out_key

		self.r2_metric = R2Score(multioutput='raw_values')

		self.test_r2_metric = R2Score(multioutput='variance_weighted')

	
	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs: TensorDict, batch: TensorDict, batch_idx, dataloader_idx = 0):

		r2 = self.r2_metric(batch[self.out_key].detach().cpu(), batch[self.in_key].detach().cpu())

		if self.avg_metric['r2'] is None:
			self.avg_metric['r2'] = r2
		else:
			self.avg_metric['r2'] = ( r2 + self.avg_metric['r2'] * batch_idx ) / (batch_idx + 1)

	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.avg_metric['r2'] = None

def running_average_metric(new_metric, avg_metric, idx):
	"""Computes the running average of a metric"""
	if avg_metric is None:
		return new_metric
	
	return (new_metric + avg_metric * idx) / (idx + 1)
class LogR2(pl.Callback):
	
	def __init__(self, in_key, out_key):
		self.in_key = in_key
		self.out_key = out_key

		self.val_r2_metric  = R2Score(multioutput='variance_weighted', sync_on_compute=False)
		self.test_r2_metric = R2Score(multioutput='variance_weighted', sync_on_compute=False)

	def _update_on_batch_end(self, batch: TensorDict, metric: Metric):
		preds  = batch[self.out_key]
		target = batch[self.in_key]

		metric.update(preds, target)

	def _log_on_epoch_end(self, stage: str, metric: Metric, pl_module: _LightningModule):
		metric.to(pl_module.device)

		value = metric.compute()

		pl_module.log(f"{stage}/R2", value, on_epoch=True)
		metric.reset()

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs: TensorDict, batch: TensorDict, batch_idx, dataloader_idx = 0):
		self._update_on_batch_end(batch, self.val_r2_metric)

	@rank_zero_only
	def on_test_batch_end(self, trainer, pl_module, outputs: TensorDict, batch: TensorDict, batch_idx, dataloader_idx = 0):
		self._update_on_batch_end(batch, self.test_r2_metric)
		
	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		self._log_on_epoch_end("val", self.val_r2_metric, pl_module)

	@rank_zero_only
	def on_test_epoch_end(self, trainer, pl_module):
		self._log_on_epoch_end("test", self.test_r2_metric, pl_module)