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
from babybotreprise.analysis import DataStoring
from typing import Dict
from babybotreprise.training.utils import ObjectVisibleChecker

H, W = 64, 64
ANGLE_TH = 30
FOVY = 60
class ActionAnalyzer():
	def __init__(self, run_id):
		self.vis_checker = ObjectVisibleChecker(fovy=FOVY, angle_threshold=ANGLE_TH, img_h=H, img_w=W)
		self.run_id = run_id

	def __call__(self, td: TensorDict) -> Dict:
		td = td.detach().cpu()

		# 3. Visibility Checkers (One for Hand, One for Toy)
		self.vis_checker.reset()
		
		# Calculate Hand 2D
		self.vis_checker.target_pos = td["eef", "left_hand", "xpos"]
		self.vis_checker.eye_pos = td["eef", "left_eye", "xpos"]
		self.vis_checker.eye_quat = td["eef", "left_eye", "xquat"]

		self.vis_checker.compute_plane_projection()
		self.vis_checker.compute_mask()

		hand_mask = self.vis_checker.mask
		hand_pos_2d = self.vis_checker.normalized_target_pos_2d

		# Calculate Toy 2D (Ground Truth)
		self.vis_checker.reset()
		self.vis_checker.target_pos = td["toy", "xpos"]
		self.vis_checker.eye_pos = td["eef", "left_eye", "xpos"]                
		self.vis_checker.eye_quat = td["eef", "left_eye", "xquat"]

		self.vis_checker.compute_plane_projection()
		self.vis_checker.compute_mask()

		toy_mask = self.vis_checker.mask
		toy_pos_2d = self.vis_checker.normalized_target_pos_2d

		# Calculate distance Toy-Hand(s)
		toy_lhand_dist = torch.linalg.vector_norm(td["toy", "xpos"] - td["eef", "left_hand", "xpos"], dim=(-3,-2,-1))
		toy_rhand_dist = torch.linalg.vector_norm(td["toy", "xpos"] - td["eef", "right_hand", "xpos"], dim=(-3,-2,-1)) 


		return {
				"Run_ID": 		self.run_id,

				"Visible_Toy": 	toy_mask.item(),
				"Pos2D_Toy": 	toy_pos_2d.item(),

				"Visible_Hand": hand_mask.item(),
				"Pos2D_hand": 	hand_pos_2d.item(),

				"Toy_Hand_Dist_L": toy_lhand_dist,
				"Toy_Hand_Dist_R": toy_rhand_dist,

				"Action": td["action"].numpy()

			}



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
		action_analyzer = ActionAnalyzer(cfg.policy.get("run_id", "00000000"))

	except ConfigAttributeError:
		csv_datapath = None
		logging.info("Skipping trajectory storage")
		action_analyzer = None

	# -- Run simulation -- #
	
	try:
		video_path = cfg.video.path
	except ConfigAttributeError:
		video_path = 'videos_local'

	logging_name = cfg.logging.name+'_showroom'
	frame_skip = cfg.simulation.frame_skip
	dominant_eye = cfg.simulation.dominant_eye
	render_kwargs = cfg.get("render_kwargs", {})

	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		td = env.rollout(cfg.simulation.n_pre_steps)[-1]

	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:

		with EnvRenderer(env, video_path, logging_name, frame_skip, dominant_eye, **render_kwargs) as renderer:
			
			with DataStoring(csv_datapath, action_analyzer) as storage:
				for step in range(cfg.simulation.n_steps):

					td_waction = policy(td)

					stepped_td = env.step(td_waction)

					td = torchrl.envs.step_mdp(stepped_td)

					renderer.render(td)

					storage.add(td)

					step_bar.update()

	logging.info("Completed run")
	
	del policy
	del env
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()