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
from babybotreprise.control.controller import PoseController, PostureController, UnderractuatedController, GravityCompensationController, NUllController
from babybotreprise.control.tasks import PDReachTask, PDDistanceAlignmentTask, PDReachAlignedTask

from babybotreprise.control.hierarchical_controller import HierarchicalController


from time import sleep

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=True)

# Simulation timestep in seconds.
dt: float = 0.002

def main():
	env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]},
				render_mode="human")

	_ = env.reset()

	env.model.opt.timestep = dt



	#task = PDDistanceTask(
	# 	integration_dt=1.0,
	# 	Kpos=0.95, Kori=0.95,
	# 	damping_ratio=0.8,
	# 	impedance_pos_coef=70.0,
	# 	impedance_ori_coef=70.0,
	# )


	task_head = PDDistanceAlignmentTask(
		integration_dt=1.0,
		Kpos=0.9, Kori=0.95,
		damping_ratio=1.5,
		impedance_pos_coef=0.0,
		impedance_ori_coef=500, #300.0,
		k_eef=np.array([1.0, 0.0, .0])
	)

	"""Task to keep the head aligned with the torso"""
	task_head_vertical = PDDistanceAlignmentTask(
		integration_dt=1.0,
		Kpos=0.9, Kori=0.95,
		damping_ratio=1.5,
		impedance_pos_coef=0.0,
		impedance_ori_coef=100, #300.0,
		k_eef=np.array([0.0, 0.0, -1.0])
	)
	task_eye = PDDistanceAlignmentTask(
		integration_dt=1.0,
		Kpos=0.9, Kori=0.95,
		damping_ratio=1.0,
		impedance_pos_coef=50.0,
		impedance_ori_coef=500, #300.0,
		k_eef=np.array([1.0, 0.0, .0])
	)

	task_hand = PDReachAlignedTask(
		integration_dt=1.0,
		Kpos=0.9, Kori=0.95,
		damping_ratio=1.5,
		impedance_pos_coef=50.0,
		impedance_ori_coef=500, #300.0,
		k_eef=np.array([0.0, 1.0, .0])
	)

	task_hand_reach = PDReachTask(
		integration_dt=1.0,
		Kpos=0.9, Kori=0.95,
		damping_ratio=1.5,
		impedance_pos_coef=50.0,
		impedance_ori_coef=0)
	
	task_hand_align = PDDistanceAlignmentTask(
		integration_dt=1.0,
		Kpos=0.9, Kori=0.95,
		damping_ratio=1.5,
		impedance_pos_coef=0.0,
		impedance_ori_coef=300,
		k_eef=np.array([0.0, 1.0, .0])
	)

	# Alignment vectors:
	# [1,0,0] head
	# [0,1,0] left hand
 
	# posture_controller_underract = UnderractuatedController(env=env)
 
	#target = dict(goal_name="green_cube", goal_type="body", static=True)
	#target = dict(goal_name="blue_cube_move", goal_type="body", static=False)

	pose_controller_eye_left   	= PoseController(env=env, subtree_type='eye_left', task=task_eye, gravity_compensation=False)
	pose_controller_eye_right  	= PoseController(env=env, subtree_type='eye_right', task=task_eye, gravity_compensation=False)
	pose_controller_head		= PoseController(env=env, subtree_type='head', task=task_head, gravity_compensation=False)
	pose_controller_head_vertical = PoseController(env=env, subtree_type='head', task=task_head_vertical, gravity_compensation=False)

	#pose_controller_hand   		= PoseController(env=env, subtree_type='arm_left', task=task_hand, gravity_compensation=False)
	pose_controller_hand   		= PoseController(env=env, subtree_type='anything', task=task_hand, gravity_compensation=False)
	pose_controller_hand_right  = PoseController(env=env, subtree_type='arm_right', task=task_hand, gravity_compensation=False)
	posture_controller 	   		= PostureController(env=env, subtree_type='anything', gravity_compensation=False)
	#pose_controller_hand_reach 	= PoseController(env=env, subtree_type='arm_left', task=task_hand_reach, gravity_compensation=False)
	#pose_controller_hand_align 	= PoseController(env=env, subtree_type='arm_left', task=task_hand_align, gravity_compensation=False)
	null_controller = NUllController(env=env)
	
	# PD gains
	target = dict(goal_name="red_cube", goal_type="body", static=True)
 
	pose_controller_eye_left.set_goal(**target)
	pose_controller_eye_left.set_eef("left_eye", "body")
	pose_controller_eye_right.set_goal(**target)
	pose_controller_eye_right.set_eef("right_eye", "body")

	pose_controller_head.set_eef("eef:head", "body")
	pose_controller_head.set_goal(**target)
	pose_controller_head_vertical.set_eef("eef:head", "body")
	pose_controller_head_vertical.set_goal("upper_body", "body", static=False)
	#pose_controller_head.set_goal("yellow_sphere_move", "body", static=False)
	pose_controller_hand.set_goal(**target)
	pose_controller_hand.set_eef("eef:left_hand", "body")
	pose_controller_hand_right.set_goal(**target)
	pose_controller_hand_right.set_eef("eef:right_hand", "body")

	# pose_controller_hand_reach.set_goal(**target)
	# pose_controller_hand_reach.set_eef("eef:left_hand", "body")
	# pose_controller_hand_align.set_goal(**target)
	# pose_controller_hand_align.set_eef("eef:left_hand", "body")

	posture_controller.set_goal()

	controller = HierarchicalController(
		env=env, 
		controllers=[
			#posture_controller_underract,
			#pose_controller_head_vertical,
			#pose_controller_head,
			#pose_controller_eye_left,
			#pose_controller_eye_right,
			pose_controller_hand,
			#pose_controller_hand_right,
			#posture_controller
   		], 
		gravity_compensation=False
	)

	"""
	controller = GravityCompensationController(env)
	"""


	n_steps = 500000


	for _ in range(100):
		env.step(np.zeros(env.action_space.shape))
	print("Initialized environment with empty loops")

	actuated_dofs = []
	for i in env.mimo_actuators:
		joint_id = env.model.actuator(i).trnid[0]
		actuated_dofs.append(env.model.joint(joint_id).dofadr[0])

	for _ in range(n_steps):

		ctrl = controller.step()

		obs, reward, done, trunc, info = env.step(ctrl)
		
		env.render()



if __name__ == "__main__":
	main()

# TODO: fixate 3D point (distance alignment of head and each eye individiually)

# TODO: check nullspace control https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/