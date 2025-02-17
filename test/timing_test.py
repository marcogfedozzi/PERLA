import gymnasium as gym
import numpy as np

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex

from babybotreprise.visualizers.attention_vis import AttentionVisualizer

from mimoEnv.scene_composition import SceneComposer
import time


import cv2 as cv

MIMo_VERSION = "v1"

if MIMo_VERSION == "v2":
	from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
else:
	from mimoEnv.envs.custom import TOUCH_PARAMS

if MIMo_VERSION == "v2":
	from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
	from mimoEnv.envs.custom import L_CLOSED_HAND_V2 as L_CLOSED_HAND
	from mimoEnv.envs.custom import L_OPEN_HAND_V2 as L_OPEN_HAND
	from mimoEnv.envs.custom import L_REST_HAND_V2 as L_REST_HAND
	from mimoEnv.envs.custom import R_CLOSED_HAND_V2 as R_CLOSED_HAND
	from mimoEnv.envs.custom import R_OPEN_HAND_V2 as R_OPEN_HAND
	from mimoEnv.envs.custom import R_REST_HAND_V2 as R_REST_HAND

else:
	from mimoEnv.envs.custom import TOUCH_PARAMS
	from mimoEnv.envs.custom import L_CLOSED_HAND
	from mimoEnv.envs.custom import L_OPEN_HAND
	from mimoEnv.envs.custom import L_REST_HAND
	from mimoEnv.envs.custom import R_CLOSED_HAND
	from mimoEnv.envs.custom import R_OPEN_HAND
	from mimoEnv.envs.custom import R_REST_HAND


np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

IS_LOGPOLAR = True

if IS_LOGPOLAR:
	from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS
	from mimoVision.vision import LogPolarVision as VisionClass
else:
	from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS as VISION_PARAMS
	from mimoVision.vision import SimpleVision as VisionClass

rand_gen = True

# FIX: PREREACH REFLEX TOO SLOW

def env_tim_frac(env, n_steps, func):
	obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

	start = time.time()
	start_env = env.data.time
	for i in range(n_steps):
		obs = func(obs)
		env.render()
	
	t = time.time() - start
	t_env = env.data.time - start_env


	return t, t_env

def main():

	bbr.utils.set_logging()


	scene_composer = SceneComposer(mimo_version=MIMo_VERSION, room_size_min=[1, 1, 0.7], room_size_max=[2, 2, 1.5], 
								toys_num_range=[1,1], toy_area_frustum_deg=40, toy_distance_range=[0.2, 0.6], 
								toy_z_max=0.3, toy_scale_range=[0.015, 0.03])
	
	np.random.seed(0)
	
	if rand_gen:
		scene_composer.make_scene()
		scene_composer.write_scene_file()
	else:
		scene_composer.read_scene_file()

	num_toys = scene_composer.num_toys

	assert num_toys > 0, "No toys in scene!"

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=scene_composer.output_scene_file, 
				vision_params=VISION_PARAMS, vision_class=VisionClass, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="human")

	_ = env.reset()
	
	prereach_reflex = PrereachingReflex(env, 
						head_target_name='head_target',
						left_hand_target_name='hand_target',
						right_hand_target_name='hand_target_1', 
						handedness='none', dominant_eye='left',
						hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg'],
						scheduler_type='complex',
						complex_sched_weights=np.array([0,1,0,0,0]),
						period=1, dist_args=dict(a=3, b=3),
						head_noise_var=0.2, hand_noise_var=0.5
	)

	grasp_reflex_l = GraspReflex(env, "left_hand", 
					contact_force_threshold=0.1, contact_disp_threshold=0.003,
					palm_contact_time_threshold=0.1, finger_contact_time_threshold=1.0,
					close_velocity=1, open_velocity=1, rest_velocity_coef=1.0)
	grasp_reflex_l.store_rest_pose(L_REST_HAND)
	grasp_reflex_l.store_open_pose(L_OPEN_HAND)
	grasp_reflex_l.store_close_pose(L_CLOSED_HAND)
	
	grasp_reflex_r = GraspReflex(env, "right_hand", 
					contact_force_threshold=0.1, contact_disp_threshold=0.003,
					palm_contact_time_threshold=0.1, finger_contact_time_threshold=1.0,
					close_velocity=1, open_velocity=1, rest_velocity_coef=1.0)
	grasp_reflex_r.store_rest_pose(R_REST_HAND)
	grasp_reflex_r.store_open_pose(R_OPEN_HAND)
	grasp_reflex_r.store_close_pose(R_CLOSED_HAND)
	
	N_STEPS = 2000
	
	##### ----- #####
	t, t_env = env_tim_frac(env, N_STEPS, lambda obs: env.step(np.zeros(env.action_space.shape)))
	print(f"[EMPTY] Time frac = {t_env/t} {N_STEPS/t}")
	##### ----- #####

	toy_ctrl = bbr.control.AutonomousMocapControl(env, "toy_mocap", "toy_ctrl", 
											   num_toys=num_toys, time_between_motions=5)

	toy_ctrl.start()

	##### ----- #####
	def prereach_reflex_step(obs):
		ctrl = prereach_reflex.step(obs)

		obs, reward, done, trunc, info = env.step(ctrl)

		return obs

	t, t_env = env_tim_frac(env, N_STEPS, prereach_reflex_step)
	print(f"[PREREACH] Time frac = {t_env/t} {N_STEPS/t}")
	##### ----- #####

	"""
	def v1hs_step(obs):
		prereach_reflex._scheduler.attn.v1hs(obs['eye_left'])
		ctrl = np.zeros(env.action_space.shape)
		obs, reward, done, trunc, info = env.step(ctrl)

		return obs
	

	t, t_env = env_tim_frac(env, N_STEPS, v1hs_step)
	print(f"[V1HS] Time frac = {t_env/t} {t/N_STEPS}")

	ctrl = np.zeros(env.action_space.shape)
	obs, reward, done, trunc, info = env.step(ctrl)
	start = time.time()
	for i in range(N_STEPS):
		prereach_reflex._scheduler.attn.v1hs(obs['eye_left'])
	
	t = time.time() - start
	print(f"Time per v1hs steps = {t/N_STEPS}")

	def prereach_ctrl_step(obs):
		ctrl = prereach_reflex.controller.step()

		obs, reward, done, trunc, info = env.step(ctrl)

		return obs

	t_frac = env_tim_frac(env, N_STEPS, prereach_ctrl_step)
	print(f"[PREREACH_CTRL] Time frac = {t_frac}")
	##### ----- #####


	def prereach_sched_step(obs):
		prereach_reflex._scheduler(obs)
		ctrl = prereach_reflex.controller.step()

		obs, reward, done, trunc, info = env.step(ctrl)

		return obs

	t_frac = env_tim_frac(env, N_STEPS, prereach_sched_step)
	print(f"[PREREACH_SCHED] Time frac = {t_frac}")
	##### ----- #####

	def all_reflexes_step(obs):
		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		obs, reward, done, trunc, info = env.step(ctrl)
		return obs

	t_frac = env_tim_frac(env, N_STEPS, all_reflexes_step)
	print(f"[ALLRFLX] Time frac = {t_frac}")
	##### ----- #####

	def toy_ctrl_step(obs):
		toy_ctrl.step()
		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		obs, reward, done, trunc, info = env.step(ctrl)
		return obs

	t_frac = env_tim_frac(env, N_STEPS, toy_ctrl_step)
	print(f"[TOYCTRL] Time frac = {t_frac}")
	##### ----- #####
	"""
	







if __name__ == "__main__":
	main()