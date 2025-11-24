# This is a script for the simple visualization of the simulation, without data collection,
# to ease with the quick checking of the environment setup or other similar tasks.

import hydra
from omegaconf import DictConfig
import random
import torch
import logging
from tqdm import tqdm
import torchrl

import numpy as np

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv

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

	td = env.reset()
	for step in range(cfg.simulation.n_steps):

		td_waction = policy(td)

		stepped_td = env.step(td_waction)

		td = torchrl.envs.step_mdp(stepped_td)

		if env.env.render_mode == "human":
			env.render()

	logging.info("Completed run")
	
	del policy
	del env
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()