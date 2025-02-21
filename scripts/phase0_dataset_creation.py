# This scripts aims at collecting observations resulting from the application
# of fixed policies to MIMo's interactions with the environment.
# 
# Each trajectory is stored separately, and is characterized by the motion
# of a single object in front of MIMo.
# 
# Each dataset has a fixed set of controller's parameters.
#
# The collection of observations begins T1 seconds before the object starts
# moving, and ends T2 seconds after the object stops moving.
#
# Q: should I create a new environment for every object?
# A: no, I can save time by having a single environment with N objects, and
# simply storing as separate trajectories the observations resulting from the
# interaction with each object. I need to make sure that object controller samples each object
# once for a scene, and I should close a scene as soon as all objects have been moved.
#
# 

import gymnasium as gym
import numpy as np

from mimoEnv.envs.custom import MIMoCustomEnv
from mimoEnv.scene_composition import SceneComposer

import babybotreprise as bbr
from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex

import hydra
from omegaconf import DictConfig, OmegaConf

import random
import torch
import os
import logging
from babybotreprise.vision.utils import VisionParams


@hydra.main(version_base="1.3.2", config_path="../config/dataset", config_name="default")
def main(cfg: DictConfig):

	if cfg.MIMo.version == "v2":
		from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
		from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
		from mimoEnv.envs.custom import L_CLOSED_HAND_V2 as L_CLOSED_HAND
		from mimoEnv.envs.custom import L_OPEN_HAND_V2 as L_OPEN_HAND
		from mimoEnv.envs.custom import L_REST_HAND_V2 as L_REST_HAND
		from mimoEnv.envs.custom import R_CLOSED_HAND_V2 as R_CLOSED_HAND
		from mimoEnv.envs.custom import R_OPEN_HAND_V2 as R_OPEN_HAND
		from mimoEnv.envs.custom import R_REST_HAND_V2 as R_REST_HAND
	else:
		from mimoEnv.envs.custom import TOUCH_PARAMS
		from mimoEnv.envs.custom import TOUCH_PARAMS
		from mimoEnv.envs.custom import L_CLOSED_HAND
		from mimoEnv.envs.custom import L_OPEN_HAND
		from mimoEnv.envs.custom import L_REST_HAND
		from mimoEnv.envs.custom import R_CLOSED_HAND
		from mimoEnv.envs.custom import R_OPEN_HAND
		from mimoEnv.envs.custom import R_REST_HAND

	np.random.seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging()


	MIMo_POSE = bbr.control.params.body_poses.get_pose(cfg.MIMo.pose)
	MIMo_CTRL = bbr.control.params.body_ctrls.get_ctrl(**dict(cfg.MIMo.control))
	TOYS_PATH = bbr.control.params.toys_path.get_path(cfg.MIMo.pose)

	# -- Scene Composition -- #

	scene_composer = SceneComposer(
		mimo_version=cfg.MIMo.version,
		init_mimo_pos=MIMo_POSE.init_xpos,
		init_mimo_quat=MIMo_POSE.init_xquat,
		locked_position=MIMo_POSE.locked,
		**dict(cfg.scene), 
	)

	scene_composer.make_scene()
	scene_composer.write_scene_file()

	num_toys = scene_composer.num_toys

	assert num_toys > 0, "No toys in scene!"


	vision_params = VisionParams(**dict(cfg.MIMo.vision))

	# -- Environment Generation -- #

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=scene_composer.output_scene_file, 
				vision_params=vision_params.params, vision_class=vision_params.vision_class, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="human",
				initial_qpos=MIMo_POSE.fixed_joint_posture,
	)

	_ = env.reset()

	# Get simulation to stable point
	for i in range(cfg.simulation.n_pre_steps):
		env.step(np.zeros(env.action_space.shape))

	# -- Prereaching Reflex -- #

	prf = cfg.prereaching_reflex

	prereach_reflex = PrereachingReflex(env, 
		head_target_name='head_target',
		left_hand_target_name='hand_target',
		right_hand_target_name='hand_target_1', 
		handedness=prf.handedness, dominant_eye=prf.dominant_eye, 
		scheduler_type=prf.scheduler_type,
		complex_sched_weights=np.array(prf.complex_sched_weights),
		period=prf.period, dist_args=prf.dist_args,
		hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg', 'lower_body'],
		reference_qpos=MIMo_POSE.target_joint_posture,
		noise_params=MIMo_CTRL.noise_params,
		field_params=MIMo_CTRL.field_params, 
		joint_ctrl_params=MIMo_CTRL.joint_ctrl_params,
		vision_params=vision_params
	)

	# -- Grasp Reflex -- #

	grasp_reflex_l = GraspReflex(env, "left_hand", 
					**dict(cfg.grasp_reflex.left))
	grasp_reflex_l.store_rest_pose(L_REST_HAND)
	grasp_reflex_l.store_open_pose(L_OPEN_HAND)
	grasp_reflex_l.store_close_pose(L_CLOSED_HAND)
	
	grasp_reflex_r = GraspReflex(env, "right_hand", 
					**dict(cfg.grasp_reflex.right))
	grasp_reflex_r.store_rest_pose(R_REST_HAND)
	grasp_reflex_r.store_open_pose(R_OPEN_HAND)
	grasp_reflex_r.store_close_pose(R_CLOSED_HAND)

	# -- Toys Control -- #

	toy_ctrl = bbr.control.AutonomousMocapControl(env, "toy_mocap", "toy_ctrl", 
		num_toys=num_toys, time_between_motions=TOYS_PATH.time_between_motions,
		offset_body=TOYS_PATH.offset_body, path_points=TOYS_PATH.points,
		sample_toys_randomly = False, stop_after_sampling_all = True
	)

	# -- Preparation -- #
	
	obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

	toy_ctrl.start()

	current_toy_num = 0

	run_name = f"scene_{cfg.simulation.seed}.pt"

	os.makedirs(cfg.dataset.path, exist_ok=True)

	datapath = os.path.join(cfg.dataset.path, run_name)
	# run name can simply be sequential, looking at how many runs have been done until now

	num_trajectories = num_toys

	"""
	for k, v in env.observation_space.items():
		print(k, v.shape, v.dtype)
	"""


	# TODO: pass from torch.save to TensorDict

	data = {}

	data["states"] = {}

	for k, v in env.observation_space.items():
		data["states"][k] = torch.zeros(
			num_trajectories,
			cfg.dataset.max_trajectory_length, 
			*v.shape, 
			dtype=torch.float32
		)

	data["actions"] = torch.zeros(
		num_trajectories,
		cfg.dataset.max_trajectory_length, 
		*env.action_space.shape, 
		dtype=torch.float32
	)
	
	data["trajectory_lengths"] = torch.zeros(
		num_trajectories, 
		dtype=torch.int32
	)

	data["active_joints"] = prereach_reflex.controller.active_joints

	# -- Collection Loop --#

	# ERR: the simulation freezes as soon as the first toy is moved
	# on the first raised point in its trajectory. Why so?
	# It's not due to memory overflow for the data structure.

	last_step = 0
	for step in range(cfg.simulation.n_steps):

		#print(step, toy_ctrl.moved_toy)

		# Check if all the toys have been moved
		if toy_ctrl.current_toy_num > num_toys-1:
			print("All toys have been moved")
			break

		step_from_obj_change = step - last_step
		
		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		toy_ctrl.step()

		if toy_ctrl.current_toy_num >= 0:

			if current_toy_num < toy_ctrl.current_toy_num: # WARN: expect sequential toy numbers 
				print("Change toy")
				data["trajectory_lengths"][current_toy_num] = step_from_obj_change
				last_step = step
				current_toy_num = toy_ctrl.current_toy_num

			if step_from_obj_change < cfg.dataset.max_trajectory_length:

				print("storing")
				"""
				for k, v in obs.items():
					if v.dtype == np.uint8:
						v = v.astype(np.float32) / 255.0
					data["states"][k][current_toy_num, step_from_obj_change] = torch.from_numpy(v)


				data["actions"][toy_ctrl.current_toy_num, step_from_obj_change] = torch.from_numpy(ctrl)
				"""

			else:
				logging.debug(f"Trajectory {current_toy_num} too long, skipping")
				continue # skip frames
		
		obs, reward, done, trunc, info = env.step(ctrl)


		env.render()

	for tl in data["trajectory_lengths"]:
		print(tl)

	torch.save(data, datapath)
	
	with open(os.path.join(cfg.dataset.path, "config.yaml"), "w") as f:
            OmegaConf.save(cfg, f)

if __name__ == "__main__":
	main()