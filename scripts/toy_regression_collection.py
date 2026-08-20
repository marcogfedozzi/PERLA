"""
A script for running a trajectory with a scripted policy, collecting the 3D pose regressed by a pretrained net and
optionally plotting it in a collected video.
"""


import hydra
from omegaconf import DictConfig, OmegaConf
import random
import torch
import logging
from tqdm import tqdm
import torchrl

import numpy as np
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from typing import Dict

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv

from babybotreprise.analysis import DataStoring
from babybotreprise.visualizers import EnvRenderer
from babybotreprise.training.utils import ObjectVisibleChecker, get_trained_module

import cv2 as cv

class FakeActionAnalyzer():
	def update(self, *args, **kwargs):
		pass

class ToyPos3DStorage():
	def __init__(self, 
				env: MIMoToysEnv, 
				run_id: str,
				seed: int,
				real_toy_pos_key: str,
				regr_toy_pos_key: str
			  ):
		self.model, self.data = env.model, env.data
		self.init_pose = env.env.init_pose.name
		self.run_id = run_id

		self.toy_keys = {
			"real": real_toy_pos_key,
			"regr": regr_toy_pos_key
		}

		self.seed = seed
	
	def __call__(self, td: TensorDict, step: int) -> Dict:
		td = td.detach().cpu()

		out = {
			"Run_ID": self.run_id,
			"Seed": self.seed,
			"Step": step,
			"Pose": self.init_pose
		}

		for is_real, k in self.toy_keys:
			for k, f in zip(('x', 'y', 'z'), td[k]):
				out[is_real+'_toy_'+k] = f

		return out

REAL_COLOR = (0,255,0)
REGR_COLOR = (255,0,0)

REAL_TOY_KEY=("input","toy","xpos")
REGR_TOY_KEY=("output","toy","xpos")

IMG_H, IMG_W = 64, 64

@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="open_loop_policy_comparison")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Scripted Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Pretrained Net -- #

	trsfs_names = [
		#"to_device", # stay on cpu
		"extract_proprio_transform",

		"rename_transform_vis_target", 
		"rename_transform_vis",
		"rename_transform_ppc",
		"rename_transform_toy"

		"to_tensor_image",
		"ppcaug_angle2sincos",

		"double_to_float_transform_ppc",
		"double_to_float_transform_qpos",

		"select_transform",
	]

	toy_regression_module: TensorDictModule = get_trained_module(
		cfg.module.project_name, cfg.module.run_id, cfg.module.entity_name,
		cfg.module.checkpoint_path,
		transforms_name=trsfs_names,
		freeze_module=True
	)

	# -- VisChecker for projecting to 2d -- #

	vis_checker = ObjectVisibleChecker(img_h = IMG_H, img_w = IMG_W)

	def get_2d_pos(td: TensorDict, toy_key: str):
		vis_checker.reset()

		vis_checker.target_pos 	= td[toy_key]
		vis_checker.eye_pos 	= td["eef", "left_eye", "xpos"]
		vis_checker.eye_quat 	= td["eef", "left_eye", "xquat"]

		vis_checker.compute_plane_projection()

		return vis_checker.target_pos_2d.squeeze().to(dtype=torch.int32).tolist()


	# - Storage -- #
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")

		action_analyzer = ToyPos3DStorage(
			env, 
			seed=cfg.simulation.seed,
			real_toy_pos_key=REAL_TOY_KEY,
			regr_toy_pos_key=REGR_TOY_KEY,
		)

	else:
		logging.info("Skipping trajectory storage")
		action_analyzer = FakeActionAnalyzer()

	# -- Renderer operation -- #

	def _draw_eyes_projection(img, real_pos_2d, regr_pos_2d):
		img = cv.drawMarker(
			img,
			position=real_pos_2d,
			color=REAL_COLOR,
			markerType=cv.MARKER_CROSS,
			markerSize=15,
			thickness=2
		)

		img = cv.drawMarker(
			img,
			position=regr_pos_2d,
			color=REGR_COLOR,
			markerType=cv.MARKER_CROSS,
			markerSize=15,
			thickness=2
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
			with DataStoring(storage_datapath, action_analyzer) as storage:
				for step in range(cfg.simulation.n_steps):

					td = toy_regression_module(td)

					real_pos_2d = get_2d_pos(td, REAL_TOY_KEY)
					regr_pos_2d = get_2d_pos(td, REGR_TOY_KEY)

					td_waction = policy(td)
					storage.add(td_waction, step)

					stepped_td = env.step(td_waction)

					td = torchrl.envs.step_mdp(stepped_td)

					step_bar.update()
					renderer.render(td_waction, img_eye_func_kwargs=(real_pos_2d, regr_pos_2d))


	logging.info("Completed run")
	
	del policy
	del env
	
