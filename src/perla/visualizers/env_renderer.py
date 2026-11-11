import logging
import cv2 as cv
from tensordict import TensorDict
from perla.envs import MIMoToysEnv
import numpy as np
import os
from typing import Callable, Optional, Dict, Tuple
import mujoco

class _BaseEnvRenderer():

	def __init__(self, env: MIMoToysEnv, *args, **kwargs):
		self.env = env

	def render(self, *args, **kwargs):
		raise NotImplementedError("Cannot render from Interface")

	def close(self):
		pass

class NoneRenderer(_BaseEnvRenderer):
	def render(self, *args, **kwargs):
		pass

class RGBRenderer(_BaseEnvRenderer):
	MAX_FPS = 20
	

	def __init__(self, env: MIMoToysEnv, output_path, fps,
			eye_name: str | Tuple[str, str], img_eye_func: Optional[Callable] = None,
			codec = 'MP4V',
			to_cartesian: bool = True,
			cam_config: Optional[Dict] = None,
			height=480,
			width=480,
			*args, **kwargs):
		"""
		img_eye_func is a callable to be applied to the image gotten from the eye before drawing it.
			Parameters can be passed during teh `render` call. This can be used for example to draw
			markers in desired points of the image.
		write_every indicates how often to actually dump an image to the stream, basically downsapling
			the source to avoid too high fps
		"""
		
		super().__init__(env)


		if cam_config is None or not cam_config:
			cam_config = {
					"trackbodyname": "head",
					"distance": 2,
					"azimuth": self.env.scene_data["mimo_angle"] * 180 / np.pi - 120,
					"elevation": -20
				}

		self.renderer = mujoco.Renderer(self.env.model, height=height, width=width)
		self.cam = mujoco.MjvCamera()

		self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
		self.cam.trackbodyid = env.model.body(cam_config["trackbodyname"]).id
		self.cam.distance = cam_config["distance"]
		self.cam.elevation = cam_config["elevation"]
		self.cam.azimuth = cam_config["azimuth"]

		#v = self.renderer._get_viewer("rgb_array")

		self.eye_name = eye_name
		self.out_video = None

		self.img_eye_func = img_eye_func or (lambda img, *args, **kwargs: img)

		self.codec = codec

		self.output_path = output_path

		desired_fps = fps
		self.fps = min(desired_fps, self.MAX_FPS)

		self.write_every = round(desired_fps/self.fps)

		self.step = -1

		self._maybe_project_img = lambda img, camera_name: img

		if to_cartesian:
			self._maybe_project_img = self.env.vision.get_cartesian_image


	@property
	def _is_init(self):
		return True

	def render(self, td: TensorDict, img_eye_func_kwargs: Optional[Dict] = {}):
		"""
		Set `img_eye_func_kwargs=None` to explicitly avoid applying the function.
		"""
		self.step += 1

		if self.step % self.write_every > 0:
			return

		# orient camera before rendering
		
		# Get image
		self.renderer.update_scene(self.env.data, camera=self.cam)

		img_out = self.renderer.render()

		if td is None:
			return cv.cvtColor(img_out, cv.COLOR_RGB2BGR)

		h_out, w_out = img_out.shape[:2]
		
		if isinstance(self.eye_name, str):
			img_eye = self._maybe_project_img(td[self.eye_name].detach().cpu().numpy().squeeze(), self.eye_name)#.numpy()

			if img_eye_func_kwargs is not None:
				img_eye = self.img_eye_func(img_eye, **img_eye_func_kwargs)

		else: # binocular plotting
			img_eyes = [self._maybe_project_img(td[eye_n].detach().cpu().numpy().squeeze(), eye_n) for eye_n in self.eye_name]#.numpy()
			img_eye = np.concatenate(img_eyes, axis=0)

		h_eye, w_eye = img_eye.shape[:2]
		scale = h_out / h_eye
		new_w_eye = int(w_eye * scale)

		# First POV 
		img_eye_resized = cv.resize(img_eye, (new_w_eye, h_out), interpolation=cv.INTER_NEAREST)
		
		# Edit image if needed

		combined_img = cv.cvtColor(np.concatenate([img_out, img_eye_resized], axis=1), cv.COLOR_RGB2BGR)

		return combined_img
	

class VideoRGBRenderer(RGBRenderer):
	
	def __init__(self, env: MIMoToysEnv, output_path, fps, 
			eye_name: str | Tuple[str, str], img_eye_func: Optional[Callable] = None,
			codec = 'MP4V',
			to_cartesian: bool = True,
			*args, **kwargs):
		"""
		img_eye_func is a callable to be applied to the image gotten from the eye before drawing it.
			Parameters can be passed during teh `render` call. This can be used for example to draw
			markers in desired points of the image.
		write_every indicates how often to actually dump an image to the stream, basically downsapling
			the source to avoid too high fps
		"""
		
		super().__init__(env, output_path, fps, eye_name, img_eye_func, codec, to_cartesian, *args, **kwargs)

		self.out_video = None
	
		if self.codec.upper() in ('MP4V', 'MP4'):
			self.codec = "MP4V"
			extension = "mp4"
			
		elif self.codec.upper() == 'XVID':
			extension = "avi"

		else:
			raise ValueError(f"Unrecognized codec {self.codec}")


		self.output_path = output_path + '.' + extension

	@property
	def _is_init(self):
		return self.out_video is not None
	
	def render(self, td: TensorDict, img_eye_func_kwargs: Optional[Dict] = {}):
		"""
		Set `img_eye_func_kwargs=None` to explicitly avoid applying the function.
		"""
		
		# Edit image if needed

		combined_img = super().render(td, img_eye_func_kwargs)
		

		if not self._is_init:
			fourcc = cv.VideoWriter_fourcc(*self.codec)
			height, width = combined_img.shape[:2]
			os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
			self.out_video = cv.VideoWriter(self.output_path, fourcc, self.fps, (width, height))
			logging.info(f"Starting RGBRenderer at {self.output_path}")

		self.out_video.write(combined_img)

		return combined_img

		
	def close(self):
		super().close()
		try:
			self.out_video.release()
		except AttributeError:
			logging.warning("Unable to close the renderer. Is it initialized properly?")
		self.out_video = None
		logging.info("Closing RGBRenderer")

class ImagesRGBRenderer(RGBRenderer):

	def __init__(self, *args, **kwargs):

		super().__init__(*args, **kwargs)

		os.makedirs(self.output_path, exist_ok=True)

	def render(self, td: TensorDict, img_eye_func_kwargs: Optional[Dict] = {}):
		
		combined_img = super().render(td, img_eye_func_kwargs)

		cv.imwrite(os.path.join(self.output_path, f"frame{self.step}.{self.codec}"), combined_img)

		return combined_img
	
	def close(self):
		logging.info(f"Images stored in {self.output_path}")

class HumanRenderer(_BaseEnvRenderer):
	def render(self, *args, **kwargs):
		self.env.render()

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
			  dominant_eye = "left",
			  *args, **kwargs
			  ):
		
		self.renderer = None

		if env.env.render_mode == "rgb_array":

			eye_name_s = ("eye_" + dominant_eye) if isinstance(dominant_eye, str) else tuple('eye_' + eye_name for eye_name in dominant_eye)
			codec = kwargs.get("codec", "mp4")

			if codec.upper() in ("PNG", "JPG", "JPEG"):
				RndrClass = ImagesRGBRenderer
			else:
				RndrClass = VideoRGBRenderer

			self.renderer = RndrClass(
				env,
				output_path = os.path.join(video_path, logging_name),
				fps = round(1.0 / (5e-3 * frame_skip)),
				eye_name = eye_name_s,
				*args, **kwargs
			)

		elif env.env.render_mode == "human":
			self.renderer = HumanRenderer(env)

		elif env.env.render_mode is None:
			self.renderer = NoneRenderer(env)
		else:
			raise RuntimeError(f"No renderer supported for render modality:{env.env.render_mode}")

	def __enter__(self):
		return self.renderer

	def __exit__(self, exc_type, exc_val, exc_tb):
		self.renderer.close()