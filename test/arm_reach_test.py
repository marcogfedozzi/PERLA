import gymnasium as gym
import numpy as np

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

from mimoEnv.utils import body_pos_to_world
from typing import Dict, List

import cv2 as cv
import matplotlib.pyplot as plt
import os

MIMo_VERSION = "v1"

if MIMo_VERSION == "v2":
	from mimoEnv.envs.custom import TOUCH_PARAMS_V2 as TOUCH_PARAMS
else:
	from mimoEnv.envs.custom import TOUCH_PARAMS



np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

IS_LOGPOLAR 	= True
IS_LOWRES 		= True

if IS_LOGPOLAR:
	from mimoVision.vision import LogPolarVision as VisionClass
	if IS_LOWRES:
		from babybotreprise.vision.utils import LOWRES_LOGPOLAR_VISION_PARAMS as VISION_PARAMS
	else:
		from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS
else:
	from mimoVision.vision import SimpleVision as VisionClass
	if IS_LOWRES:
		from babybotreprise.vision.utils import LOWRES_VISION_PARAMS as VISION_PARAMS
	else:
		from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS as VISION_PARAMS

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from babybotreprise.control.frames import Frame, iFrame, ControllableFrame
from babybotreprise.control.eef_point import EEFPoint

def misalignment(eef: EEFPoint, target: iFrame):
	xpos    = eef.point.xpos
	xmat    = eef.point.xmat
	k       = eef.point.k

	w_k_eef = xmat @ k
	d = target.xpos - xpos
	d_versor = d / np.linalg.norm(d)
	
	cp = np.cross(w_k_eef, d_versor)
	cp_norm = np.linalg.norm(cp)

	theta = np.arcsin(cp_norm)
	
	return theta

def main():

	np.random.seed(0)

	bbr.utils.set_logging()

	MIMo_POSE = bbr.control.params.body_poses.get_pose("sitting")
	MIMo_CTRL = bbr.control.params.body_ctrls.get_ctrl(ctrl_field_p="arm", ctrl_joint_p="weak", ctrl_noise_p=None)

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=os.path.join(SCENE_DIRECTORY, "explore_scene.xml"), 
				vision_params=VISION_PARAMS, vision_class=VisionClass, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="rgb_array",
				#render_mode="human",
				initial_qpos=MIMo_POSE.fixed_joint_posture,
				)

	N_PRE_STEPS = 200
	N_STEPS = 1000
	N_REP = 100

	fig, ax = plt.subplots(1, 2, figsize=(12, 6))
	hand_xpos_err = np.zeros((N_REP, N_STEPS), dtype=np.float64)
	head_msln_err = np.zeros((N_REP, N_STEPS), dtype=np.float64)

	# Deactivate contacts
	import mimoEnv.utils as me_utils
	geoms = me_utils.get_geoms_for_body_tree(env.model, env.model.body('left_hand').id)
	env.model.geom_contype[geoms] = 5
	env.model.geom_conaffinity[geoms] = 5

	hand_eef = EEFPoint(Frame(env, "eef:left_hand", "site", heading=np.asarray([0, -1, 0])))
	head_eef = EEFPoint(Frame(env, "eef:head", "site", heading=np.asarray([1, 0, 0])))

	target = ControllableFrame(env, 'hand_target', 'body')

	hand_obstacles = []
	import babybotreprise.control.forcefield as ff
	def get_fields(name: str, params: Dict) -> ff.XField:
		
		if 'viscosity' in name: 
			return [ff.get_field(name, params)(),]
		
		if 'repulsive' in name:
			return [ff.get_field(name, params)(o) for o in hand_obstacles]

		_frame = params.pop('frame', target)
		return [ff.get_field(name, params)(_frame),]
	
	for name, params in MIMo_CTRL.field_params['arms'].items():
		fields  = get_fields(name, params)
		hand_eef.add_fields(fields)


	if 'orientation' in MIMo_CTRL.field_params['head'] and MIMo_CTRL.field_params['head']['orientation']['frame'] is None:
		MIMo_CTRL.field_params['head']['orientation']['frame'] = Frame(env, "world", "worldbody", np.array([0,0,1]))
 
	for name, params in MIMo_CTRL.field_params['head'].items():
		fields  = get_fields(name, params)
		head_eef.add_fields(fields)
		
	hand_controller = bbr.control.ik_control.IKController(env, hand_eef, subtree_type='left_arm')
	head_controller = bbr.control.ik_control.IKController(env, head_eef, subtree_type='head')

	for k in range(N_REP):
		print(f"Step {k}")
		_ = env.reset()

		rand_target = np.random.normal(np.array([0.14, 0.06, 0.1]), np.array([0.04, 0.1, 0.04]))


		# Get simulation to stable point
		for i in range(N_PRE_STEPS):
			obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

		target.xpos = body_pos_to_world(env.data, rand_target, env.model.body('upper_body').id)

		for i in range(N_STEPS):

			ctrl = hand_controller.step() 
			ctrl += head_controller.step()

			obs, reward, done, trunc, info = env.step(ctrl)

			hand_xpos_err[k, i] = np.linalg.norm(target.xpos - hand_eef.point.xpos)
			head_msln_err[k, i] = misalignment(head_eef, target)

			# env.render()
	
	xpos_m = np.mean(hand_xpos_err, axis=0)
	xpos_std = np.std(hand_xpos_err, axis=0)

	ax[0].plot(xpos_m, label="Mean")
	ax[0].fill_between(np.arange(N_STEPS), np.clip(xpos_m - xpos_std, 0, None), xpos_m + xpos_std, alpha=0.5)

	# add labels to axes
	ax[0].set_title("Hand Translation Error")
	ax[0].set_xlabel("Steps")
	ax[0].set_ylabel("Error (m)")

	msln_m = np.mean(head_msln_err, axis=0)
	msln_std = np.std(head_msln_err, axis=0)

	ax[1].plot(msln_m, label="Mean")
	ax[1].fill_between(np.arange(N_STEPS), msln_m - msln_std, msln_m + msln_std, alpha=0.5)
	ax[1].set_title("Head Alignment Error")
	ax[1].set_xlabel("Steps")
	ax[1].set_ylabel("Error (rad)")

	fig.suptitle(f"Head and Hand Control Error (N_REP={N_REP})")

	fig.savefig(f"hand_head_control_error_{N_REP}.png")

	#plt.show()


if __name__ == "__main__":
	main()