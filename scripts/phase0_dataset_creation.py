# This scripts aims at collecting observations resulting from the application
# of fixed policies to env's interactions with the environment.
# 
# Each trajectory is stored separately, and is characterized by the motion
# of a single object in front of env.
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
from babybotreprise.touch.utils import TouchParams

from tensordict import TensorDict


@hydra.main(version_base="1.3.2", config_path="../config/dataset", config_name="default")
def main(cfg: DictConfig):

	np.random.seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging()

	MIMo_POSE = bbr.control.params.body_poses.get_pose(cfg.env.pose)
	MIMo_CTRL = bbr.control.params.body_ctrls.get_ctrl(**dict(cfg.env.control))
	TOYS_PATH = bbr.control.params.toys_path.get_path(cfg.env.pose)

	# -- Scene Composition -- #

	scene_composer = SceneComposer(
		mimo_version=cfg.env.version,
		init_mimo_pos=MIMo_POSE.init_xpos,
		init_mimo_quat=MIMo_POSE.init_xquat,
		locked_position=MIMo_POSE.locked,
		**dict(cfg.scene), 
	)

	scene_composer.make_scene()
	scene_composer.write_scene_file()

	num_toys = scene_composer.num_toys

	assert num_toys > 0, "No toys in scene!"

	vision_params = VisionParams(**dict(cfg.env.vision))
	touch_params = TouchParams(cfg.env.version)

	# -- Environment Generation -- #

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=scene_composer.output_scene_file, 
				vision_params=vision_params.params, vision_class=vision_params.vision_class, 
				proprio_params={'components': cfg.env.proprio}, 
				touch_params=touch_params.params,
				render_mode="rgb_array",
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
	grasp_reflex_l.store_rest_pose(touch_params.l_rest_hand)
	grasp_reflex_l.store_open_pose(touch_params.l_open_hand)
	grasp_reflex_l.store_close_pose(touch_params.l_closed_hand)
	
	grasp_reflex_r = GraspReflex(env, "right_hand", 
					**dict(cfg.grasp_reflex.right))
	grasp_reflex_r.store_rest_pose(touch_params.r_rest_hand)
	grasp_reflex_r.store_open_pose(touch_params.r_open_hand)
	grasp_reflex_r.store_close_pose(touch_params.r_closed_hand)

	# -- Toys Control -- #

	toy_ctrl = bbr.control.AutonomousMocapControl(env, "toy_mocap", "toy_ctrl", 
		num_toys=num_toys, time_between_motions=TOYS_PATH.time_between_motions,
		offset_body=TOYS_PATH.offset_body, path_points=TOYS_PATH.points,
		sample_toys_randomly = False, stop_after_sampling_all = True
	)

	# -- Preparation -- #
	
	obs, reward, toy_sampling_done, trunc, info = env.step(np.zeros(env.action_space.shape))

	toy_ctrl.start()

	current_toy_num = 0


	os.makedirs(cfg.dataset.path, exist_ok=True)

	run_dir_name =  f"scene_{cfg.simulation.seed}"
	dirpath = os.path.join(cfg.dataset.path, run_dir_name)
	os.makedirs(dirpath, exist_ok=True)

	aux_path = os.path.join(dirpath, "aux_data.pt")
	data_path = os.path.join(dirpath, "data")

	num_trajectories = num_toys

	# Saving data as TensorDict
	# both state and action data will be stored in a single memmap file;
	# however, auxiliary metadata such as each trajctory length and the active joints
	# will be stored in a separate dictionary, as they are not batched data.

	datum = TensorDict({
		"states": TensorDict({k: torch.from_numpy(v) for k, v in obs.items()}, []),
		"actions": torch.from_numpy(env.action_space.sample()),
	}, [])

	data: TensorDict = datum.expand(num_trajectories, cfg.dataset.max_trajectory_length)
	data_disk = data.memmap_like(data_path)

	del data

	aux_data = {}
	
	aux_data["trajectory_lengths"] = torch.zeros(
		num_trajectories, 
		dtype=torch.int32
	)

	aux_data["active_joints"] = prereach_reflex.controller.active_joints

	# -- Collection Loop --#

	while toy_ctrl.current_toy_num < 0:
		toy_ctrl.step()
		env.step(np.zeros(env.action_space.shape))
		env.render()

	logging.info("Starting data collection")

	last_step = 0
	for step in range(cfg.simulation.n_steps):

		step_from_obj_change = step - last_step
		
		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		toy_sampling_done = toy_ctrl.step()

		if current_toy_num < toy_ctrl.current_toy_num: # WARN: expect sequential toy numbers 
			logging.debug("Change toy")
			aux_data["trajectory_lengths"][current_toy_num] = step_from_obj_change
			last_step = step
			current_toy_num = toy_ctrl.current_toy_num

		# Check if all the toys have been moved
		if toy_sampling_done:
			logging.debug("All toys have been moved")
			break

		if step_from_obj_change < cfg.dataset.max_trajectory_length:
			for k, v in obs.items():
				# Keep original type (avoid converting uint8 to float32 to save memory)

				data_disk["states", k][current_toy_num, step_from_obj_change] = torch.from_numpy(v)

			data_disk["actions"][current_toy_num, step_from_obj_change] = torch.from_numpy(ctrl)

		else:
			logging.debug(f"Trajectory {current_toy_num} too long, trajectory cropped")
			continue # skip frames
		
		obs, reward, done, trunc, info = env.step(ctrl)

		env.render()

	torch.save(aux_data, aux_path)
	
	with open(os.path.join(dirpath, "config.yaml"), "w") as f:
			OmegaConf.save(cfg, f)
	
	logging.info("Completed data collection")

if __name__ == "__main__":
	main()