import torch
from tensordict import TensorDict
import lightning.pytorch as pl

import numpy as np
import cv2 as cv
from functools import partial
import matplotlib.pyplot as plt
from typing import Dict
from lightning.pytorch.utilities import rank_zero_only
import PIL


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


	def _sanitize_loc_scale(self, val):
		if not isinstance(val, Dict):
			val = {(self.ref,k): val for k in self.input_td[self.ref].keys()}
		return val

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

			for k in input_td[self.ref].keys():

				if input_td[(self.ref,  k)].ndim == 4:
					_data = [[input_td[(self.ref,  k)].min().item(),
								   input_td[(self.ref,  k)].max().item(),
								   input_td[(self.ref,  k)].mean().item(),
								   input_td[(self.ref,  k)].std().item()]]
					
					if self._log_output:
						_data.append([input_td[("output",  k)].min().item(),
								   input_td[("output",  k)].max().item(),
								   input_td[("output",  k)].mean().item(),
								   input_td[("output",  k)].std().item()])

					trainer.logger.log_text(key=f"Reconstruction {k}",
							 columns=["img_min", "img_max", "img_mean", "img_std"],
							 data=_data, step=trainer.global_step)
					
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
	
class LogPacMap(pl.Callback):
	"""
	https://pypi.org/project/pacmap/
	"""
	
	def __init__(self, every_n_epochs: int = 1, pacmap_kwargs={}):
		super().__init__()
		import pacmap # delay import until needed

		self.every_n_epochs = every_n_epochs

		self.pacmap = partial(pacmap.PaCMAP, **dict(pacmap_kwargs))

		self.features_q = []
		self.features_k = []
		self._last_logged_epoch = 0

	@rank_zero_only
	def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx = 0):
		self.features_q.append(outputs["features_q"].detach().cpu().numpy())
		self.features_k.append(outputs["features_k"].detach().cpu().numpy())

	@rank_zero_only
	def on_validation_epoch_end(self, trainer, pl_module):
		
		if trainer.current_epoch - self._last_logged_epoch < self.every_n_epochs:
			return

		self._last_logged_epoch = trainer.current_epoch

		self.features_q = np.concatenate(self.features_q, axis=0)
		self.features_k = np.concatenate(self.features_k, axis=0)

		embedding = self.pacmap()
		repr 		= embedding.fit_transform(self.features_q)
		repr_next 	= embedding.transform(self.features_k)

		fig, ax = plt.subplots(1,1)
		ax.scatter(repr[:, 0], repr[:, 1], s=1, c=np.arange(self.features_q.shape[0]), cmap=plt.get_cmap("Blues"), alpha=0.5)
		ax.scatter(repr_next[:, 0], repr_next[:, 1], s=1, c=np.arange(self.features_k.shape[0]), cmap=plt.get_cmap("Oranges"), alpha=0.5)
		ax.axis("off")
		ax.axis("equal")
		ax.set_xticks([])
		ax.set_yticks([])

		fig.canvas.draw()

		trainer.logger.log_image("train/PaCMAP", 
			[PIL.Image.frombytes('RGBA', fig.canvas.get_width_height(),
				fig.canvas.buffer_rgba()),],
				step=trainer.global_step,
		)
	
	@rank_zero_only
	def on_validation_epoch_start(self, trainer, pl_module):
		self.features_q = []
		self.features_k = []

