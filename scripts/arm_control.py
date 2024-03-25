# https://github.com/kevinzakka/mjctrl/blob/main/opspace.py
# Ref: https://khatib.stanford.edu/publications/pdfs/Khatib_1987_RA.pdf
# notice that Jacobians relate forces in operational and joint space too, not just velocities!
# https://studywolf.wordpress.com/2013/09/02/robot-control-jacobians-velocity-and-force/

import mujoco
import gymnasium as gym
import time
import numpy as np
from numpy.typing import NDArray
import mimoEnv
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import LogPolarVision, SimpleVision
import os
import cv2 as cv

import babybotreprise as bbr
from babybotreprise.control.controller import PoseController, PostureController
from babybotreprise.control.tasks import PDReachTask, PDDistanceAlignmentTask, PDReachAlignedTask

from babybotreprise.control.hierarchical_controller import HierarchicalController


from time import sleep

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

# Simulation timestep in seconds.
dt: float = 0.002


def main():
	env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]},
				render_mode="human")

	_ = env.reset()

	env.model.opt.timestep = dt


	for _ in range(100):
		env.step(np.zeros(env.action_space.shape))
	print("Initialized environment with empty loops")

	#task = PDDistanceTask(
	# 	integration_dt=1.0,
	# 	Kpos=0.95, Kori=0.95,
	# 	damping_ratio=0.8,
	# 	impedance_pos_coef=70.0,
	# 	impedance_ori_coef=70.0,
	# )


	#task = PDReachAlignedTask(
	task = PDDistanceAlignmentTask(
		integration_dt=1.0,
		Kpos=0.95, Kori=0.95,
		damping_ratio=5,
		impedance_pos_coef=100.0,
		impedance_ori_coef=3000.0, # NOTE: need HIGH impedance for orientation control (5k); Why?
		k_eef=np.array([0.0, 1.0, .0])
	)

	# Alignment vectors:
	# [1,0,0] head
	# [1, 0, 0] left hand

	# task = PDDistanceAlignmentTask(
	# 	integration_dt=1.0,
	# 	Kpos=0, Kori=0.95,
	# 	damping_ratio=1.5,
	# 	impedance_pos_coef=0.0,
	# 	impedance_ori_coef=300.0,
	# 	k_eef=np.array([0.0, 1.0, 0.0])
	# )

	pose_controller = PoseController(env=env, subtree_type='arm_left', task=task, gravity_compensation=False)
	posture_controller = PostureController(env=env, subtree_type='arm_left')
	#controller = PoseController(env=env, subtree_type='head', task=task, gravity_compensation=True)
	# PD gains

	#controller.set_eef("eef:head", "site")
	#controller.set_goal("yellow_sphere_move", "body", static=False)
	pose_controller.set_goal("red_cube", "body", static=True)
	pose_controller.set_eef("eef:left_hand", "body")

	posture_controller.set_goal()

	controller = HierarchicalController(env=env, controllers=[pose_controller, posture_controller], weights=[1.0, 1.0])

	#print(env.data.qpos)
	n_steps = 500000


	for _ in range(n_steps):
		step_start = time.time()

		ctrl = controller.step()

		obs, reward, done, trunc, info = env.step(ctrl)
		
		env.render()

		time_until_next_step = step_start + dt - time.time()
		if time_until_next_step > 0:
			sleep(time_until_next_step)


if __name__ == "__main__":
	main()

# TODO: fixate 3D point (distance alignment of head and each eye individiually)

# TODO: check nullspace control https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/