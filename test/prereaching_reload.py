"""
An utility to recreate the scene from a previous run, ideally identical to the original one, for investigative purposes.
"""
import os

import hydra
from hydra import compose, initialize
from omegaconf import DictConfig, open_dict
import random
import torch
import os
import logging
import torchrl.envs
from tqdm import tqdm
import cv2 as cv

import numpy as np

from tensordict import TensorDict

import torchrl

import arche
from arche.actors import ReflexivePolicy

from arche.envs import MIMoToysEnv
from collections.abc import Mapping
from arche.training.utils import ObjectVisibleChecker
from arche.visualizers import EnvRenderer

from functools import partial

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

def nested_update(d, u):
		for k, v in u.items():
				if isinstance(v, Mapping):
						d[k] = nested_update(d.get(k, {}), v)
				else:
						d[k] = v
		return d

IMG_H, IMG_W = 64, 64

@hydra.main(version_base="1.3.2", config_path="./config", config_name="prereach")
def main(cfg: DictConfig):

	file_dir = os.path.dirname(os.path.abspath(__file__))
	scene_path = os.path.join(cfg.scene_dir, cfg.scene_name)

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
		scene_cfg = compose(config_name="config")

	# Update the original scene with parameters from the current config
	if cfg.scene_overwrite is not None:
		with open_dict(scene_cfg):
			nested_update(scene_cfg, cfg.scene_overwrite)

	arche.utils.set_logging(scene_cfg.loglevel)

	np.random.seed(scene_cfg.simulation.seed)
	torch.manual_seed(scene_cfg.simulation.seed)
	random.seed(scene_cfg.simulation.seed)

	# -- Environment -- #
	#fovy = 60 # deg
	#FPS = round(1.0 / (5e-3 * scene_cfg.simulation.frame_skip))

	vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, 
				heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
				img_h = IMG_H, img_w = IMG_W
			)

	env: MIMoToysEnv = arche.utils.make_env(scene_cfg)
	logging.info("Env created")
	#return

	# -- Policy -- #

	policy: ReflexivePolicy = arche.utils.make_policy(scene_cfg, env)
	logging.info("Policy created")

	# -- Init Env -- #

	if scene_cfg.simulation.n_pre_steps > 0:
		with env.set_toy_control(False):
			td: TensorDict = env.rollout(scene_cfg.simulation.n_pre_steps)
		
		td = td[-1]
	
	else:
		td: TensorDict = env.reset()
	logging.info("TD initialized")

	if not env.mujoco_renderer._viewers.get("rgb_array"):
		env.mujoco_renderer.render(render_mode="rgb_array")

	rgb_viewer = env.mujoco_renderer._viewers["rgb_array"]


	#env: MIMoCustomEnv

	logging.info("Starting simulation...")

	print(f"{scene_cfg.simulation.n_steps=}")

	# Set visualization options

	print(f"###\nNum groups: {len(rgb_viewer.vopt.geomgroup)}\n###")
	
	#target_visibility = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)
	target_visibility = np.array([1, 1, 1, 1, 1, 1], dtype=np.uint8)

	rgb_viewer.vopt.geomgroup[:] = target_visibility
	rgb_viewer.vopt.sitegroup[:] = target_visibility
	rgb_viewer.vopt.jointgroup[:] = target_visibility
	rgb_viewer.vopt.tendongroup[:] = target_visibility
	rgb_viewer.vopt.actuatorgroup[:] = target_visibility
	rgb_viewer.vopt.skingroup[:] = target_visibility


	# rgb_viewer.vopt.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 0

	renderer_kwargs = dict(
		env=env,
		video_path=cfg.video.path, logging_name=scene_cfg.logging.name,
		frame_skip=scene_cfg.simulation.frame_skip, dominant_eye=scene_cfg.simulation.dominant_eye,
		img_eye_func=partial(cv.drawMarker,
						color=(255, 0, 0),
						markerType=cv.MARKER_CROSS,
						markerSize=15,
						thickness=2
					)
	)

	with EnvRenderer(**renderer_kwargs) as renderer:
		for i in tqdm(range(scene_cfg.simulation.n_steps), desc="Simulation Progress", unit="step"):

			td_waction = policy(td) # here the action and the new targets are computed and added to the td

			if i > cfg.video.start_after:

				# -- Toy Pos 2D -- #
				vis_checker.reset()

				toy_3d_pos 	= td_waction["toy", "xpos"]
				eye_pos 	= td_waction["eef", "left_eye", "xpos"]
				eye_quat 	= td_waction["eef", "left_eye", "xquat"]

				#print(eye_quat.unsqueeze(0))

				vis_checker.target_pos 	= toy_3d_pos.unsqueeze(0)
				vis_checker.eye_pos 	= eye_pos.unsqueeze(0)
				vis_checker.eye_quat 	= eye_quat.unsqueeze(0)

				vis_checker.compute_plane_projection()

				toy_2d_pos = vis_checker.target_pos_2d.squeeze().to(dtype=torch.int32).tolist()

				vis_checker.compute_mask()
				
				is_point_visible = toy_2d_pos[0] > IMG_W and toy_2d_pos[1] > IMG_H
				renderer.render(td_waction, img_eye_func_kwargs=dict(position=toy_2d_pos if is_point_visible else None))
				

			stepped_td = env.step(td_waction)
			
			if stepped_td["next", "truncated"]:
				td = env.reset()
				with env.set_toy_control(False):
					td = env.rollout(scene_cfg.simulation.n_pre_steps)[-1]
				
				policy.prereach_reflex._scheduler.reset()
			else:
				td = torchrl.envs.step_mdp(stepped_td)
			
			if i >= cfg.video.start_after + cfg.video.record_for:
				logging.info("Reached max recording len, exiting")
				break

			if td["done"]:
				logging.info("Simulation ended, exiting")
				break
			
if __name__ == "__main__":
	arche.utils.register_resolvers()

	main()