import torch
import lightning.pytorch as pl

import numpy as np
import cv2 as cv


class LogGeneratedVideoCallback(pl.Callback):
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

			""""
			"input_seq 	= out_td[("input",  "eye_left")].detach().cpu().numpy()
			output_seq 	= out_td[("output", "eye_left")].detach().cpu().numpy()

			# Convert to uint8
			input_seq 	= ((input_seq+1)/2  * 255).astype(np.uint8)
			output_seq 	= ((output_seq+1)/2 * 255).astype(np.uint8)"
			"""
			input_seq = self.unwrap_lp(input_td[("input", "eye_left")])
			output_seq = self.unwrap_lp(out_td[("output", "eye_left")])
				
			trainer.logger.log_video("Reconstructions", videos=[input_seq, output_seq], step=trainer.global_step, fps=[10,10])

	def unwrap_lp(self, imgs, ):
		imgs = imgs.detach().cpu().numpy().transpose(0, 2, 3, 1)
		imgs = ((imgs+1)/2  * 255).astype(np.uint8)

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