"""
A script for running a trajectory with a scripted policy, collecting the 3D pose regressed by a pretrained net and
optionally plotting it in a collected video.
"""


import hydra
from omegaconf import DictConfig
import random
import torch
import logging
from tqdm import tqdm
import torchrl

import numpy as np
from tensordict import TensorDict

import perla
from perla.actors import CoordinatedPolicy
from perla.envs import MIMoToysEnv

from perla.visualizers import EnvRenderer
from perla.training.utils import ObjectVisibleChecker, get_trained_module

import cv2 as cv

REAL_COLOR = (0,255,0)
REGR_COLOR = (255,0,0)

REAL_TOY_KEY = ("input","toy","xpos")
REGR_TOY_KEY = ("output","toy","xpos")

HAND_KEY = ("eef","left_hand","xpos")
DIST_KEY = ("output","distance","toy")

IMG_H, IMG_W = 64, 64

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="toy_regression_visualization")
def main(cfg: DictConfig):
	perla.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	env: MIMoToysEnv = perla.utils.make_env(cfg)

	# -- Scripted Policy -- #

	policy: CoordinatedPolicy = perla.utils.make_policy(cfg, env)

	# -- Pretrained Net -- #

	trsfs_names = [
		"extract_proprio_transform",
		"compute_distance_transform",
		"rename_transform_vis_target" ,
		"rename_transform_vis",
		"rename_transform_ppc",
		"rename_transform",
		"rename_transform_distance",
		"to_tensor_image",
		"ppcaug_angle2sincos",
		"double_to_float_transform",
		"double_to_float_transform",
		"select_transform",
	]

	toy_regression_module, transform = get_trained_module(
		cfg.module.project_name, cfg.module.run_id, cfg.module.entity_name,
		cfg.module.checkpoint_path,
		transforms_name=trsfs_names,
		freeze_module=True
	)

	if cfg.collect.regression_target == "dist":
		
		REAL_TOY_KEY = ("toy","xpos")
		REGR_TOY_KEY = ("derived","toy","xpos")

	# -- VisChecker for projecting to 2d -- #

	vis_checker = ObjectVisibleChecker(img_h = IMG_H, img_w = IMG_W)

	def get_2d_pos(td: TensorDict, toy_key: str):
		vis_checker.reset()

		vis_checker.target_pos 	= td[toy_key]
		vis_checker.eye_pos 	= td["eef", "left_eye", "xpos"]
		vis_checker.eye_quat 	= td["eef", "left_eye", "xquat"]

		vis_checker.compute_plane_projection()

		return vis_checker.target_pos_2d.squeeze().to(dtype=torch.int32).tolist()

	# -- Renderer operation -- #

	def _draw_eyes_projection(img, real_pos_2d, regr_pos_2d):
		img = cv.drawMarker(
			img,
			position=real_pos_2d,
			color=REAL_COLOR,
			markerType=cv.MARKER_CROSS,
			markerSize=10,
			thickness=1
		)

		img = cv.drawMarker(
			img,
			position=regr_pos_2d,
			color=REGR_COLOR,
			markerType=cv.MARKER_CROSS,
			markerSize=10,
			thickness=1
		)

		return img


	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=cfg.logging.name,
		frame_skip=cfg.simulation.frame_skip, dominant_eye=cfg.simulation.dominant_eye,s=2,
		img_eye_func=_draw_eyes_projection
	)
	
	# -- Run simulation -- #

	td = env.reset()
	if cfg.simulation.n_pre_steps > 0:
		td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)[-1]

	with tqdm(total=cfg.simulation.n_steps, desc="Step") as step_bar:
		with EnvRenderer(**renderer_kwargs) as renderer:
			for step in range(cfg.simulation.n_steps):

				td_toy = toy_regression_module(transform(td.copy().unsqueeze(0))).squeeze()

				if cfg.collect.regression_target == "dist":
					td_toy[REGR_TOY_KEY] = td_toy[HAND_KEY] + td_toy[DIST_KEY]

				
				real_pos_2d = get_2d_pos(td_toy, REAL_TOY_KEY)
				regr_pos_2d = get_2d_pos(td_toy, REGR_TOY_KEY)

				td_waction = policy(td)
				stepped_td = env.step(td_waction)

				td = torchrl.envs.step_mdp(stepped_td)

				renderer.render(td_waction, img_eye_func_kwargs=dict(real_pos_2d=real_pos_2d, regr_pos_2d=regr_pos_2d))
				step_bar.update()


	logging.info("Completed run")
	
	del policy
	del env
	

if __name__ == "__main__":
	perla.utils.register_resolvers()
	main()