import mujoco
import gymnasium as gym
import numpy as np
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
import os

from babybotreprise.control.ik_control import MultiController
from babybotreprise.control.frames import IndexGetter
from babybotreprise.control.utils import IndexGetter
from babybotreprise.control.forcefield import TMField, TranslationalField, MisalignmentField, get_linear_func, get_quadratic_func, get_cubic_func, get_inverse_func, get_proportional_func
from babybotreprise.reflexes import GraspReflex

import babybotreprise as bbr
from math import ceil
from mimoVision.vision import LogPolarVision, SimpleVision


import torch
device = "cuda" if torch.cuda.is_available() else "cpu"


import matplotlib.pyplot as plt

MIMo_VERSION = "v2"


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
IS_LOGPOLAR = False

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene" + ("_v2.xml" if MIMo_VERSION == "v2" else ".xml"))


# Simulation timestep in seconds.
dt: float = 0.002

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
	
	_ = env.reset()

	env.model.opt.timestep = dt
	 
	N_STEPS = 5000
	"""
	sched = bbr.control.target_scheduler.AttentionTargetScheduler(
		env=env, is_logpolar=IS_LOGPOLAR, vision_params=VISION_PARAMS, period=1.0
	)
	"""
	"""
	sched = bbr.control.target_scheduler.RandomTargetScheduler(
		env=env, period=1.0,
		center=np.array([0.0, 0.0, 0.3]),
		polar_aperture=np.pi/3, azimuth_aperture=np.pi/6, radius=0.5, 
		num_points=1
	)
	"""
	"""
	sched = bbr.control.target_scheduler.RandAttnTargetScheduler(
		env=env, period=1.0, p=0.5,
		attn_params=dict(is_logpolar=IS_LOGPOLAR, vision_params=VISION_PARAMS),
		rand_params=dict(center=np.array([0.0, 0.0, 0.3]),
			polar_aperture=np.pi/3, azimuth_aperture=np.pi/6, radius=0.5, 
			num_points=1)
	)
	"""

	sched = bbr.control.target_scheduler.ComplexTargetScheduler(
		env=env, period=1.0, weights=[0.5, 0.2, 0.1, 0.2], num_controllers=3,
		attn_params=dict(is_logpolar=IS_LOGPOLAR, vision_params=VISION_PARAMS),
		rand_params=dict(center=np.array([0.0, 0.0, 0.3]),
			polar_aperture=np.pi/3, azimuth_aperture=np.pi/6, radius=0.5, 
			num_points=1)
	)

	for i in range(N_STEPS):

		ctrl = np.zeros((env.n_actuators), dtype=np.float64)

		obs, reward, done, trunc, info = env.step(ctrl)

		tgt = sched(obs)

		if tgt is not None:
			print(f"[{i}]: {tgt}")


	

if __name__ == "__main__":
	main()