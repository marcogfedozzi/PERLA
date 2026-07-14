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
from babybotreprise.visualizers import EnvRenderer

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

	# -- Data Collection (optional) -- #

	try:
		csv_datapath = cfg.collect.datapath
		logging.info(f"Storing trajectory at {csv_datapath}")

	except ConfigAttributeError:
		csv_datapath = None
		logging.info("Skipping trajectory storage") 

	# -- Run simulation -- #
	
	try:
		video_path = cfg.video.path
	except ConfigAttributeError:
		video_path = 'videos_local'

	logging_name = cfg.logging.name+'_showroom'
	frame_skip = cfg.simulation.frame_skip
	dominant_eye = cfg.simulation.dominant_eye

	td = env.reset()
	td = env.rollout(cfg.simulation.n_pre_steps)[-1]
	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:

		with EnvRenderer(env, video_path, logging_name, frame_skip, dominant_eye) as renderer:
			for step in range(cfg.simulation.n_steps):

				td_waction = policy(td)

				stepped_td = env.step(td_waction)

				td = torchrl.envs.step_mdp(stepped_td)

				renderer.render(env, td)

				step_bar.update()

	logging.info("Completed run")
	
	del policy
	del env
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()