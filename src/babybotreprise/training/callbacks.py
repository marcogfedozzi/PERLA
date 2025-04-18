import torch
from tensordict import TensorDict
import lightning.pytorch as pl

import numpy as np
import cv2 as cv
from typing import Dict


class LogGeneratedVideoCallback(pl.Callback):
	def __init__(self, input_td, every_n_epochs=1, unwrap_images=True, use_target=False,
			  loc = 0, scale = 1):
		super().__init__()

		self.input_td = input_td  # Images to reconstruct during training
		# Only save those images every N epochs (otherwise tensorboard gets quite large)
		self.every_n_epochs = every_n_epochs

		self.unwrap_images = unwrap_images
		self._process_img = self.unwrap_lp if unwrap_images else self._to_img

		self.ref = "target" if use_target else "input"

		self.loc = self._sanitize_loc_scale(loc)
		self.scale = self._sanitize_loc_scale(scale)

	def _sanitize_loc_scale(self, val):
		if not isinstance(val, Dict):
			val = {(self.ref,k): val for k in self.input_td[self.ref].keys()}
		return val

	def on_train_epoch_end(self, trainer, pl_module):
		if trainer.current_epoch % self.every_n_epochs == 0:
			# Reconstruct images
			input_td = self.input_td.to(pl_module.device)
			with torch.no_grad():
				pl_module.eval()
				input_td = pl_module(input_td)
				pl_module.train()

			for k in input_td[self.ref].keys():

				if input_td[(self.ref,  k)].ndim == 4:

					trainer.logger.log_text(key=f"Reconstruction {k}",
							 columns=["img_min", "img_max", "img_mean", "img_std"],
							 data=[[input_td[(self.ref,  k)].min().item(),
								   input_td[(self.ref,  k)].max().item(),
								   input_td[(self.ref,  k)].mean().item(),
								   input_td[(self.ref,  k)].std().item()],
								   [input_td[("output",  k)].min().item(),
								   input_td[("output",  k)].max().item(),
								   input_td[("output",  k)].mean().item(),
								   input_td[("output",  k)].std().item()]],
								   step=trainer.global_step)
					
					_in = input_td[(self.ref,  k)] * self.scale[(self.ref,k)] + self.loc[(self.ref,k)]
					_out = input_td[("output",  k)] * self.scale[(self.ref,k)] + self.loc[(self.ref,k)]

					_in = self._to_img(_in)
					_out = self._to_img(_out)

					trainer.logger.log_video(f"Reconstructions {k}", 
								videos=[_in, _out], 
								step=trainer.global_step, fps=[10,10])
					
					if self.unwrap_images:
						trainer.logger.log_video(f"Unwrapped Reconstructions {k}", 
									videos=[self.unwrap_lp(_in), self.unwrap_lp(_out)], 
									step=trainer.global_step, fps=[10,10])
					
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