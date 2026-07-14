import logging
import cv2 as cv
from tensordict import TensorDict
from babybotreprise.envs import MIMoToysEnv
import numpy as np
import os

class _BaseEnvRenderer():

	def __init__(self, *args, **kwargs):
		pass

	def render(self, env: MIMoToysEnv, td: TensorDict):
		raise NotImplementedError("Cannot render from Interface")

	def close(self):
		pass

class NoneRenderer(_BaseEnvRenderer):
	def render(self, env, td):
		pass

class RGBRenderer(_BaseEnvRenderer):
	def __init__(self, output_path, fps, eye_name: str):
		self.output_path = output_path
		self.fps = fps
		self.eye_name = eye_name
		self.out_video = None

	@property
	def _is_init(self):
		return self.out_video is not None

	def render(self, env: MIMoToysEnv, td: TensorDict):
		# Get image
		img_out = env.render() # Check not None (render_mode=rgb_array)
		
		img_eye = env.vision.get_cartesian_image(td[self.eye_name].detach().cpu().numpy().squeeze(), self.eye_name)#.numpy()

		h_out, w_out = img_out.shape[:2]
		h_eye, w_eye = img_eye.shape[:2]

		scale = h_out / h_eye
		new_w_eye = int(w_eye * scale)

			# First POV 
		img_eye_resized = cv.resize(img_eye, (new_w_eye, h_out), interpolation=cv.INTER_NEAREST)
		
		combined_img = cv.cvtColor(np.concatenate([img_out, img_eye_resized], axis=1), cv.COLOR_RGB2BGR)

		if not self._is_init:
			fourcc = cv.VideoWriter_fourcc(*'mp4v')
			height, width = combined_img.shape[:2]
			self.out_video = cv.VideoWriter(self.output_path, fourcc, self.fps, (width, height))
			logging.info(f"Starting RGBRenderer at {self.output_path}")

		self.out_video.write(combined_img)
		
	def close(self):
		self.out_video.release()
		self.out_video = None
		logging.info("Closing RGBRenderer")

class HumanRenderer(_BaseEnvRenderer):
	def render(self, env: MIMoToysEnv, td: TensorDict):
		env.render()

	def close(self):
		pass

class EnvRenderer():
	"""
	Context manager dispatching a renderer depending on the env render mode
	"""

	def __init__(self, env: MIMoToysEnv, 
			  video_path = "videos_local",
			  logging_name = "render",
			  frame_skip = 1,
			  dominant_eye = "left"
			  ):
		
		self.renderer = None

		if env.env.render_mode == "rgb_array":
			self.renderer = RGBRenderer(
				output_path = os.path.join(video_path, logging_name) + ".mp4",
				fps = round(1.0 / (5e-3 * frame_skip)),
				eye_name = "eye_" + dominant_eye
			)

		elif env.env.render_mode == "human":
			self.renderer = HumanRenderer()

		elif env.env.render_mode is None:
			self.renderer = NoneRenderer()
		else:
			raise RuntimeError(f"No renderer supported for render modality:{env.env.render_mode}")

	def __enter__(self):
		return self.renderer

	def __exit__(self, exc_type, exc_val, exc_tb):
		self.renderer.close()