import mujoco
import gymnasium as gym
import numpy as np
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
import os

from babybotreprise.control.ik_control import MultiController
from babybotreprise.control.utils import Frame, ControllableFrame
from babybotreprise.control.velfield import TMField, TranslationalField, MisalignmentField, get_linear_func, get_quadratic_func, get_cubic_func, get_inverse_func, get_proportional_func
from babybotreprise.reflexes import GraspReflex

import babybotreprise as bbr
from math import ceil
from mimoVision.vision import LogPolarVision, SimpleVision


import torch
device = "cuda" if torch.cuda.is_available() else "cpu"


import matplotlib.pyplot as plt

MIMo_VERSION = "v1"


if MIMo_VERSION == "v2":
	from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
	from mimoEnv.envs.custom import CLOSED_HAND_V2 as CLOSED_HAND
	from mimoEnv.envs.custom import OPEN_HAND_V2 as OPEN_HAND
	from mimoEnv.envs.custom import REST_HAND_V2 as REST_HAND

else:
	from mimoEnv.envs.custom import TOUCH_PARAMS
	from mimoEnv.envs.custom import CLOSED_HAND
	from mimoEnv.envs.custom import OPEN_HAND
	from mimoEnv.envs.custom import REST_HAND


from babybotreprise.vision.utils import (
		LOGPOLAR_VISION_PARAMS, CHROMA_PARAMS, ORIENTATION_PARAMS, 
		MOTION_PARAMS, REC_SUPP_PARAMS, SALIENCY_SUPPRESSION_PARAMS,
		show_rectangles
)

from babybotreprise.reflexes.pereaching import PrereachingReflex

import matplotlib.pyplot as plt




SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene" + ("_v2.xml" if MIMo_VERSION == "v2" else ".xml"))

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

IS_LOGPOLAR = True


def main():


	if IS_LOGPOLAR:
		VISION_PARAMS = LOGPOLAR_VISION_PARAMS
		padding_mode = "toroidal"
		vision_class = LogPolarVision
		print("Using logpolar vision")
	else:
		VISION_PARAMS = DEFAULT_VISION_PARAMS
		padding_mode = "replicate"
		vision_class = SimpleVision

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=VISION_PARAMS, vision_class=vision_class, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="human")

	plt.ion()

	_ = env.reset()

	env.model.opt.timestep = dt
	
	prereach_reflex = PrereachingReflex(env, 20.0, 'head_target', 'hand_target', 'hand_target_1', 
						handedness='both', dominant_eye='left', scheduler_type='random_separate',
						hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg', 'lower_body'])
	
	N_STEPS = 10000

	obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

	"""
	WARMUP_STEPS = 500

	for i in range(WARMUP_STEPS):
		prereach_reflex.step(obs)
		obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))
	

	sleep(20)

	print("Warm up executed")
	"""

	indexes_left_arm = bbr.control.utils.IndexGetter(env.model)("left_arm")
	indexes_right_arm = bbr.control.utils.IndexGetter(env.model)("right_arm")

	for i in range(N_STEPS):

		ctrl = prereach_reflex.step(obs)

		obs, reward, done, trunc, info = env.step(ctrl)

		print(f"Step {i}: Head: {prereach_reflex.targets['head'].xpos} Hand: {prereach_reflex.targets['right_hand'].xpos}")
		print("Actuation")
		print(f"\tLEFT:  {ctrl[indexes_left_arm['actuator_ids']]}")
		print(f"\tRIGHT: {ctrl[indexes_right_arm['actuator_ids']]}")
		print("QVEL")
		print(f"\tLEFT:  {env.data.qvel[indexes_left_arm['dof_ids']]}")
		print(f"\tRIGHT: {env.data.qvel[indexes_right_arm['dof_ids']]}")
		#print("JOINT RANGES")
		#print(f"\tLEFT:  {env.model.jnt_range[indexes_left_arm['joint_ids']]}")
		#print(f"\tRIGHT: {env.model.jnt_range[indexes_right_arm['joint_ids']]}")
		#print("ACTUATOR RANGES")
		#print(f"\tLEFT:  {env.model.actuator_ctrlrange[indexes_left_arm['actuator_ids']]}")
		#print(f"\tRIGHT: {env.model.actuator_ctrlrange[indexes_right_arm['actuator_ids']]}")

		env.render()

if __name__ == "__main__":
	main()

# TODO: imshow attention