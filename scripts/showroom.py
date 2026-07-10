# This is a script for the simple visualization of the simulation, without data collection,
# to ease with the quick checking of the environment setup or other similar tasks.

import hydra
from omegaconf import DictConfig
from omegaconf.errors import ConfigAttributeError
import random
import torch
import logging
from tqdm import tqdm
import torchrl

import numpy as np

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv
import cv2 as cv
from tensordict import TensorDict
import os

class RGBRenderer():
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

class HumanRenderer():
	def render(self, env: MIMoToysEnv, td: TensorDict):
		env.render()

	def close(self):
		pass

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="dataset_cnlzd")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Run simulation -- #
	if env.env.render_mode == "rgb_array":
		try:
			video_path = cfg.video.path
		except ConfigAttributeError:
			video_path = 'videos_local'
			
		renderer = RGBRenderer(
			output_path = os.path.join(video_path, cfg.logging.name+'_showroom.mp4'),
			fps = round(1.0 / (5e-3 * cfg.simulation.frame_skip)),
			eye_name = "eye_" + cfg.simulation.dominant_eye
		)

	elif env.env.render_mode == "human":
		renderer = HumanRenderer()
	
	else:
		raise RuntimeError(f"No renderer supported for render modality:{env.env.render_mode}")


	td = env.reset()
	#td = env.rollout(100)[-1]
	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
		for step in range(cfg.simulation.n_steps):

			td_waction = policy(td)

			stepped_td = env.step(td_waction)

			td = torchrl.envs.step_mdp(stepped_td)

			renderer.render(env, td)

			step_bar.update()

	logging.info("Completed run")

	renderer.close()
	
	del policy
	del env
	del renderer
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()