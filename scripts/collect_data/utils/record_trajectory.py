"""An utility to generate a video out of a policy applied to a trajectory.

It is a simple extension of `collect_trajectory_minimal.py` with an EnvRender to render images collected as a video.
"""


import hydra
from omegaconf import DictConfig
from omegaconf.errors import ConfigAttributeError
import random
import torch
import logging
from tqdm import tqdm
import torchrl

import numpy as np
import mujoco

import perla
from perla.actors import CoordinatedPolicy
from perla.envs import MIMoToysEnv
from perla.visualizers import EnvRenderer
from perla.control.frames import OffsetFrame

@hydra.main(version_base="1.3.2", config_path="../config", config_name="default")
def main(cfg: DictConfig):
	perla.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	# -- Environment -- #

	env: MIMoToysEnv = perla.utils.make_env(cfg)

	# -- Policy -- #

	policy: CoordinatedPolicy = perla.utils.make_policy(cfg, env)

	# -- Run simulation -- #
	
	try:
		video_path = cfg.video.path
	except ConfigAttributeError:
		video_path = 'videos_local'

	logging_name = cfg.logging.name+'_showroom'
	frame_skip = cfg.simulation.frame_skip
	dominant_eye = cfg.simulation.dominant_eye

	
	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		with env.set_toy_control(False):
			td = env.rollout(cfg.simulation.n_pre_steps)[-1]

	if env.init_pose.name == "sitting":
		cam_config = {
			"trackbodyname": "head",
			"distance":1.5,
			"azimuth": env.scene_data["mimo_angle"] * 180 / np.pi - 45,
			"elevation": -40
		}
	elif env.init_pose.name == "supine":

		cam_config = {
			"trackbodyname": "head",
			"distance": 2,
			"azimuth": env.scene_data["mimo_angle"] * 180 / np.pi - 135,
			"elevation": -10
		}
	else:
		cam_config = None


	render_kwargs = {
		"codec": "png", #"png", #"mp4", # change the format to 'png' to instead store the frames as separate images
		"cam_config": cam_config,
		"width": 480,
		"height": 480
	}


	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:

		with EnvRenderer(env, video_path, logging_name, frame_skip, dominant_eye, **render_kwargs) as renderer:
		
			for step in range(cfg.simulation.n_steps):

				td_waction = policy(td)

				#td_waction["action"] = torch.zeros_like(td_waction["action"])

				stepped_td = env.step(td_waction)

				td = torchrl.envs.step_mdp(stepped_td)

				#renderer.render(None)
				renderer.render(td)

				step_bar.update()

	logging.info("Completed run")
	
	del policy
	del env
	
	print("# ---------------- #")

if __name__ == "__main__":
	perla.utils.register_resolvers()
	main()