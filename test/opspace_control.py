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

from time import sleep

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")


# Cartesian impedance control gains.
impedance_pos = np.ones(3) * 70.0  # [N/m]
impedance_ori = np.ones(3) * 70.0 #np.asarray([50.0, 50.0, 50.0])  # [Nm/rad]

# Joint impedance control gains.
# Kp_null = np.asarray([75.0, 75.0, 50.0, 50.0, 40.0, 25.0, 25.0])

# Damping ratio for both Cartesian and joint impedance control.
damping_ratio = 0.8

# Gains for the twist computation. These should be between 0 and 1. 0 means no
# movement, 1 means move the end-effector to the target in one integration step.
Kpos: float = 0.95

# Gain for the orientation component of the twist computation. This should be
# between 0 and 1. 0 means no movement, 1 means move the end-effector to the target
# orientation in one integration step.
Kori: float = 0.95

# Integration timestep in seconds.
integration_dt: float = 1.0

# Whether to enable gravity compensation.
gravity_compensation: bool = True

# Simulation timestep in seconds.
dt: float = 0.002

def _joint_is_arm(joint_name: str, side: str = '') -> bool:
	return (joint_name.startswith("robot:") and ( \
			('shoulder' in joint_name) or \
			('elbow' in joint_name) or \
			('hand' in joint_name))) and (side in joint_name)

def _joint_is_anything(joint_name: str) -> bool:
	return joint_name.startswith("robot:")

def _joint_is_eye(joint_name: str, side: str = '') -> bool:
	return joint_name.startswith("robot:") and \
		('eye' in joint_name) and \
		(side in joint_name)

def _joint_is_head(joint_name: str, eyes: bool = True) -> bool:
	return joint_name.startswith("robot:head") and \
		'head' in joint_name and \
		((not eyes) or _joint_is_eye(joint_name))  # material implication, F iff eyes and not joint_is_eye

# NOTE: see babybot-reprise/MIMo/mimoEnv/envs/reach.py#L168
#		(MIMoReachEnv->_step_callback) for an example of eye *position control*, to use as reference
# 		for a simple PD controller for the eyes to fixate on a target.

ENABLE_POSTURE_CONTROL = False

SIDE = 'left'
#SIDE = 'right'

def main():
	env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]}, 
				render_mode="human")

	_ = env.reset()

	env.model.opt.timestep = dt

	# Compute damping and stiffness matrices.
	damping_pos = damping_ratio * 2 * np.sqrt(impedance_pos)
	damping_ori = damping_ratio * 2 * np.sqrt(impedance_ori)
	Kp = np.concatenate([impedance_pos, impedance_ori], axis=0)
	Kd = np.concatenate([damping_pos, damping_ori], axis=0)


	joint_names = []
	joint_ids = []
	actuator_names = []
	actuator_ids = []
	dof_ids = []
	q_ids = []

	# get actuated joints only
	for i in range(env.model.nu):
		actuator_name = env.model.actuator(i).name
		actuator_id = env.model.actuator(i).id
		actuator_name = actuator_name.split('act:')[1]
		joint_id = env.model.actuator(i).trnid[0]
		joint_name = env.model.joint(joint_id).name

		if _joint_is_arm(joint_name, SIDE):
			joint_names.append(joint_name)
			joint_ids.append(joint_id)

			actuator_names.append(actuator_name)
			actuator_ids.append(actuator_id)

			dof_ids.append(env.model.joint(joint_id).dofadr[0])
			q_ids.append(env.model.joint(joint_id).qposadr[0]) # use .qposadr to get the respective qpos address

	joint_ids 		= np.array(joint_ids)
	actuator_ids 	= np.array(actuator_ids)
	dof_ids 		= np.array(dof_ids)
	q_ids 			= np.array(q_ids)

	# PD gains

	Kp_null = np.ones_like(joint_ids) * 1.0 # tentative!

	Kd_null = damping_ratio * 2 * np.sqrt(Kp_null)


	site_name = f"eef:{SIDE}_hand"
	site_id = env.model.site(site_name).id
	
	#body_name = f"{SIDE}_fingers"
	#body_id = env.model.body(body_name).id

	goal_body_name = "red_cube"

	goal_position = env.data.body(goal_body_name).xpos


	#goal_position = env.data.site(site_name).xpos.copy() + np.array([0.0, 0.2, 0.6])

	###
	jac = np.zeros((6, env.model.nv)) 
	twist = np.zeros(6)
	site_quat = np.zeros(4)
	goal_quat = np.zeros(4)
	site_quat_conj = np.zeros(4)
	error_quat = np.zeros(4)
	M_full = np.zeros((env.model.nv, env.model.nv)) # isn't this matrix huge?
	M_inv_tmp = np.zeros((env.model.nv, env.model.nv)) # isn't this matrix huge?
	#Mx = np.zeros((6,6))
	#ddq = np.zeros(len(joint_ids))
	ctrl = np.zeros_like(env.mimo_actuators, dtype=np.float64) # control signal
	###

	mujoco.mju_mat2Quat(goal_quat, env.data.body(goal_body_name).xmat)

	q0 = env.data.qpos[q_ids].copy()

	print(joint_ids)
	print(actuator_ids)
	print(dof_ids)
	print(q_ids)

	#print(env.data.qpos)
	n_steps = 5000

	for _ in range(n_steps):
		step_start = time.time()

		# position
		current_position = env.data.site(site_name).xpos
		#current_position = env.data.body(body_name).xpos

		dx = goal_position - current_position
		print(f"Distance error: {np.linalg.norm(dx)}")

		twist[:3] = Kpos * dx / integration_dt

		# orientation
		mujoco.mju_mat2Quat(site_quat, env.data.site(site_id).xmat)
		#mujoco.mju_mat2Quat(site_quat, env.data.body(body_id).xmat)
		mujoco.mju_negQuat(site_quat_conj, site_quat)
		mujoco.mju_mulQuat(error_quat, goal_quat, site_quat_conj)
		mujoco.mju_quat2Vel(twist[3:], error_quat, 1.0) # transform the error quaternion into a rotation velocity
		twist[3:] *= Kori / integration_dt

		# Jacobian of the EEF
		#mujoco.mj_jacBodyCom(env.model, env.data, jac[:3], jac[:3], body_id)
		#mujoco.mj_jacSite(env.model, env.data, jac[:3], None, site_id)
		mujoco.mj_jacSite(env.model, env.data, jac[:3], jac[:3], site_id)

		jac_joints = jac[:, dof_ids]

		# Compute the task-space inertia matrix
		#mujoco.mj_solveM(env.model, env.data, M_inv, np.eye(env.model.nv)) # inverted inertia in joint space
		
		mujoco.mj_fullM(env.model, M_full, env.data.qM)

		M = M_full[np.ix_(dof_ids, dof_ids)]

		if abs(np.linalg.det(M)) >= 1e-2:
			M_inv = np.linalg.inv(M)
		else:
			M_inv = np.linalg.pinv(M, rcond=1e-2)

		#mujoco.mj_solveM(env.model, env.data, M_inv_tmp, np.eye(env.model.nv)) # inverted inertia in joint space


		Mx_inv = jac_joints @ M_inv @ jac_joints.T 
		#Mx_inv_tmp = jac @ M_inv_tmp @ jac.T

		#assert np.allclose(Mx_inv, Mx_inv_tmp), f"fullM: \n{Mx_inv} \n########\nsolveM: \n{Mx_inv_tmp}\n\n"

		# (pseudo) Invert the inverse-task-space inertia matrix
		if abs(np.linalg.det(Mx_inv)) >= 1e-2:
			Mx = np.linalg.inv(Mx_inv)
		else:
			Mx = np.linalg.pinv(Mx_inv, rcond=1e-2)

		# print(f"Task-space inertia matrix: {Mx}")
		#print(f"jac: {jac_joints}")

		# Generalized forces
			
		# jac: 6 x nv, the eef to joint space Jacobian (note: all joints are present here,
		# but in theory we should be able to use only the ones we care about, as the system is
		# linearized around the current configuration)
		# Mx: 6 x 6, the task-space inertia matrix
		# Kp: 6, the position and orientation gains (proportional control)
		# Kd: 6, the velocity gains (derivative control)
		# twist: 6, the desired twist

		# tau: variation in joint space (for the selected joints only)
		# jac.T @ inertia in in task space @ PD control
		
		#tau = jac.T @ Mx @ (Kp * twist - Kd * (jac[:, joint_ids] @ env.data.qvel[joint_ids]))
		tau = jac_joints.T @ Mx @ (Kp * twist - Kd * (jac_joints @ env.data.qvel[dof_ids]))

		# Posture task in the null space
		# NOTE: by setting only the joint_ids in ddq we effectively ignore the other joints
		# for the posture control.
		# We could therefore have multiple controller doing this in parallel, each controlling
		# a separate portion of the robot.
		if ENABLE_POSTURE_CONTROL:
			Jbar = M_inv @ jac_joints.T @ Mx
			ddq = Kp_null * (q0 - env.data.qpos[q_ids]) - Kd_null * env.data.qvel[dof_ids]
			tau += (np.eye(len(joint_ids)) - jac_joints.T @ Jbar.T) @ ddq


		# Gravity compensation
		if gravity_compensation:
			tau += env.data.qfrc_bias[joint_ids]

		# Set control signal
		# print("#############")
		# print(f"tau preclip: {tau}")
		# print(f"actuator control range: {env.model.actuator_ctrlrange[actuator_ids].T}")
		
		#env.data.ctrl[actuator_ids] = np.clip(tau[joint_ids], *env.model.actuator_ctrlrange[actuator_ids].T)
		#mujoco.mj_step(env.model, env.data)
		ctrl[actuator_ids] = tau
		
		obs, reward, done, trunc, info = env.step(ctrl)
		
		env.render()

		#print("### Tau ###")
		#for i, jid in enumerate(joint_ids):
		#	print(f"[{jid}]{env.model.joint(jid).name}:{tau[i]:.2f}")
		#print("### Actuator control ###")
		#for i, aid in enumerate(actuator_ids):
		#	print(f"[{aid}]{env.model.actuator(aid).name}:{env.data.ctrl[aid]:.4f} [{ctrl[aid]}]")
		#print('##################')
		# print(f"tau postclip: {tau}")
		# print("#############")
		
		time_until_next_step = step_start + dt - time.time()
		if time_until_next_step > 0:
			sleep(time_until_next_step)


if __name__ == "__main__":
	main()

# TODO: align the site with the distance vector site-goal  
# TODO: check nullspace control https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/