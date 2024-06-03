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
from babybotreprise.control.controller import PoseController, PostureController, ObjectAvoidanceController, UnderractuatedController, NUllController
from babybotreprise.control.tasks import ReachTask, DistanceAlignmentTask, ReachAlignedTask

from babybotreprise.control.hierarchical_controller import TaskPriorityController, ActivationTaskPriorityController

import matplotlib.pyplot as plt

plt.ion()

from time import sleep

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

def make_target(items, target, name, static=False):
	prev_name = target['goal_name']
	prev_tp = target['goal_type']

	for i, item in enumerate(items):
		i_tp_, i_name_ = item.split(':')
		if i_name_ == name:
			target['goal_name'] = i_name_
			target['goal_type'] = i_tp_
			target['static'] = static

			break

	items.pop(i)
	
	if prev_name is not None:
		items.append(f"{prev_tp}:{prev_name}")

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


	task_head = DistanceAlignmentTask(
		k_eef=np.array([1.0, 0.0, .0])
	)

	"""Task to keep the head aligned with the torso"""
	task_head_vertical = DistanceAlignmentTask(
		k_eef=np.array([0.0, 0.0, -1.0])
	)
	task_eye = DistanceAlignmentTask(
		k_eef=np.array([1.0, 0.0, .0])
	)

	task_hand_left = ReachTask()
	"""
	task_hand_left = ReachAlignedTask(
		k_eef=np.array([0.0, -1.0, 0.0])
	)
	"""

	task_hand_right = ReachAlignedTask(
		k_eef=np.array([0.0, 1.0, 0.0])
	)

	
	"""
	task_hand_left = ReachTask(
			orientation_coef=0.0
		)
	"""
	task_hand_left2 = DistanceAlignmentTask(
			k_eef=np.array([0.0, -1.0, 0.0])
		)
	


	# Alignment vectors:
	# [1,0,0] head
	# [0,1,0] left hand

	target = dict(goal_name=None, goal_type=None, static=False)

	blocks = ["body:red_cube", "body:blue_cube", "body:green_cube", "body:yellow_cube"]

	make_target(blocks, target, "red_cube", static=False)

	print(target)
	print(blocks)
 
	#target = dict(goal_name="green_cube", goal_type="body", static=True)
	#target = dict(goal_name="blue_cube_move", goal_type="body", static=False)

	pose_controller_eye_left   	= PoseController(env=env, subtree_type='eye_left', task=task_eye, lamb=15)
	pose_controller_eye_right  	= PoseController(env=env, subtree_type='eye_right', task=task_eye, lamb=15)
	pose_controller_head		= PoseController(env=env, subtree_type='head', task=task_head, lamb=3)
	pose_controller_head_vertical = PoseController(env=env, subtree_type='head', task=task_head_vertical)

	#pose_controller_hand   		= PoseController(env=env, subtree_type='arm_left', task=task_hand)
	
	#pose_controller_hand_left		= PoseController(env=env, subtree_type='arm_left', task=task_hand_left, lamb=np.asarray([0.7,0.7,0.7, 0,0,0]))
	pose_controller_hand_left		= PoseController(env=env, subtree_type='arm_left', task=task_hand_left, lamb=0.9)
	pose_controller_hand_left2		= PoseController(env=env, subtree_type='arm_left', task=task_hand_left2, lamb=0.9) # 0.1
	
	objavoid_controller_hand_left = ObjectAvoidanceController(env=env, subtree_type='arm_left', radius=0.15, lamb=0.01)

	pose_controller_hand_right  = PoseController(env=env, subtree_type='arm_right', task=task_hand_right, lamb=np.asarray([70,70,70,150,150,150]))
	posture_controller 	   		= PostureController(env=env, subtree_type='anything')
	null_controller = NUllController(env=env)
	
	# PD gains
 
	pose_controller_eye_left.set_goal(**target)
	pose_controller_eye_left.set_eef("left_eye", "body")
	pose_controller_eye_right.set_goal(**target)
	pose_controller_eye_right.set_eef("right_eye", "body")

	pose_controller_head.set_eef("eef:head", "body")
	pose_controller_head.set_goal(**target)
	pose_controller_head_vertical.set_eef("eef:head", "body")
	pose_controller_head_vertical.set_goal("upper_body", "body", static=False)
	#pose_controller_head.set_goal("yellow_sphere_move", "body", static=False)
	pose_controller_hand_left.set_goal(**target)
	pose_controller_hand_left.set_eef("eef:left_hand", "body")
	pose_controller_hand_left2.set_goal(**target)
	pose_controller_hand_left2.set_eef("eef:left_hand", "body")
	pose_controller_hand_right.set_goal(**target)
	pose_controller_hand_right.set_eef("eef:right_hand", "body")

	objavoid_controller_hand_left.set_eef("eef:left_hand", "body")
	#objavoid_controller_hand_left.set_obstacle(obs_name='green_sphere_obstacle', obs_type='body', static=True)
	objavoid_controller_hand_left.set_obstacle(obs_name='left_upper_leg', obs_type='body', static=True)

	# pose_controller_hand_reach.set_goal(**target)
	# pose_controller_hand_reach.set_eef("eef:left_hand", "body")
	# pose_controller_hand_align.set_goal(**target)
	# pose_controller_hand_align.set_eef("eef:left_hand", "body")

	posture_controller.set_goal()

	controllers = [
			#pose_controller_head_vertical,
			# pose_controller_head,
			# pose_controller_eye_left,
			# pose_controller_eye_right,
			objavoid_controller_hand_left,
			pose_controller_hand_left,
			pose_controller_hand_left2,
			#pose_controller_hand_right,
			#posture_controller,
   		]
	

	posture_controller_underract = UnderractuatedController(env=env, subtree_types=[c.subtree_type for c in controllers])
	#posture_controller_underract = UnderractuatedController(env=env)


	controllers.insert(0, posture_controller_underract)
	controllers.append(null_controller)


	#controller = TaskPriorityController(
	controller = ActivationTaskPriorityController(
		env=env, 
		controllers=[posture_controller_underract,] # DEBUG
		#controllers=controllers
	)

	n_steps = 5000


	for _ in range(100):
		env.step(np.zeros(env.action_space.shape))
	print("Initialized environment with empty loops")

	actuated_dofs = []
	for i in env.mimo_actuators:
		joint_id = env.model.actuator(i).trnid[0]
		actuated_dofs.append(env.model.joint(joint_id).dofadr[0])

	a = 1.0
	MAX_A_STEPS = 300
	a_steps = MAX_A_STEPS

	_PLOT = False

	if _PLOT:
		err_l = []
		a_l = []
		t_l = []

		fig, axs = plt.subplots(1, len(controllers)-1)

		axs = np.atleast_1d(axs)

		err_axs = axs[:-1]
		a_ax = axs[-1]

		err_p = []

		for c, ax in zip(controllers[1:-1], err_axs):
			tp_ = c.name
			err_p.append(ax.plot([], [], label="err_"+tp_, color="r")[0])
			ax.set_title(tp_)
			err_l.append([])

		a_p = []
		for i, c in enumerate(controllers[1:-1]):
			a_p.append(a_ax.plot([], [], label=c.name)[0])
			a_l.append([])

		a_ax.set_title("Activations")
		a_ax.set_ylim(0, 1)
		a_ax.legend()


		plt.show()

	pose_controller_hand_left.step()
	INIT_DIST = np.linalg.norm(pose_controller_hand_left.err)
	pose_controller_hand_left2.set_activation(0.0)

	for step in range(n_steps):
		a = upcos_a(np.linalg.norm(pose_controller_hand_left.err), INIT_DIST)

		pose_controller_hand_left2.set_activation(a)

		ctrl = controller.step()


		## Errors ##
		if _PLOT:
			t_l.append(env.data.time)
			for c, ax, ep, el in zip(controllers[1:-1], err_axs, err_p, err_l):
				err_ = np.linalg.norm(c.err)
				el.append(err_)
				ep.set_xdata(t_l)
				ep.set_ydata(el)
				ax.relim()
				ax.autoscale_view()
			
			## Activations ##
			for a_l_i, p, c in zip(a_l, a_p, controllers[1:-1]):
				a_l_i.append(c.A[0,0])
				p.set_xdata(t_l)
				p.set_ydata(a_l_i)

			a_ax.relim()
			a_ax.autoscale_view()

		"""
		if np.linalg.norm(pose_controller_hand_left.err) < 0.1:
			print("---- Target Changed ----")
			target = dict(goal_name="green_cube", goal_type="body", static=False)

			pose_controller_hand_left.set_goal(**target)
			pose_controller_hand_left2.set_goal(**target)
		"""


		"""
		print(f"#########################")
		for i, act in enumerate(actuated_dofs): 
			if i > 25 or i < 20: continue
			joint_id = env.model.actuator(i).trnid[0]
			qpos_id = env.model.joint(joint_id).qposadr[0]
			print(f"[{i}:{env.model.actuator(i).name}]: {ctrl[i]} | {env.data.qvel[act]} | {env.data.qfrc_actuator[act]} || {env.model.jnt_range[joint_id][0]}/{env.data.qpos[qpos_id]}/{env.model.jnt_range[joint_id][1]}")
		print(f"#########################")
		"""

		obs, reward, done, trunc, info = env.step(ctrl)
		

		#a_steps = max(a_steps-1, 0)
		#print(f"[{a_steps=}] {a=} {pose_controller_hand_left.A=}")
		
		
		plt.draw()
		plt.pause(0.001)
		env.render()
	

	#input()

def linear_a(v, V):
	return 1 - v / V # should I clip this for v > V?

def upcos_a(v, V):
	return 0.5 * (1 + np.cos(np.pi * v / V)) # should I clip this for v > V?



if __name__ == "__main__":
	main()

# TODO: fixate 3D point (distance alignment of head and each eye individiually)

# TODO: check nullspace control https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/