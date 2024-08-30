import gymnasium as gym
import numpy as np
import os

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from mimoEnv.envs.custom import MIMoCustomEnv
import mimoEnv.utils as me_utils

import babybotreprise as bbr
import babybotreprise.control.frames as bf

import logging

MIMo_VERSION = "v1"

if MIMo_VERSION == "v2":
	from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
else:
	from mimoEnv.envs.custom import TOUCH_PARAMS

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

IS_LOGPOLAR = True

if IS_LOGPOLAR:
	from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS
	from mimoVision.vision import LogPolarVision as VisionClass
else:
	from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS as VISION_PARAMS
	from mimoVision.vision import SimpleVision as VisionClass


SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene" + ("_v2.xml" if MIMo_VERSION == "v2" else ".xml"))


def main():

	bbr.utils.set_logging()

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=VISION_PARAMS, vision_class=VisionClass, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="human")

	_ = env.reset()

	moved_toy = "toy3"

	head_front_frame = bf.OffsetFrame(env, "upper_body", "body", offset=np.array([0.1, 0.0, 0.0]))
	
	inter_point_frame = bf.StaticFrame(frame=bf.OffsetFrame(env, moved_toy, "body", offset=np.array([0.0, 0.0, 0.05]), offset_in_world_coords=True))

	logging.debug(f"Point pos: {inter_point_frame.xpos}")

	N_STEPS = 10000

	# Get simulation to stable point
	for i in range(100):
		env.step(np.zeros(env.action_space.shape))

	toy_ctrl = bbr.control.MocapControl(env, "toy_mocap", "toy_ctrl")

	toy_ctrl.set_controlled_object(moved_toy)
	toy_ctrl.add_target(inter_point_frame, 3.0)
	toy_ctrl.add_target(head_front_frame, 7.0, 3.0)
	toy_ctrl.add_target(inter_point_frame, 5.0)
	toy_motion_start = 200
	

	for i in range(N_STEPS):
		
		if i == toy_motion_start:
			toy_ctrl.init_motion(5.0)

		if i > toy_motion_start:
			toy_ctrl.move()

		obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

		env.render()

if __name__ == "__main__":
	main()