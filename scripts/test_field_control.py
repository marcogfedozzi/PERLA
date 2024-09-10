import mujoco
import gymnasium as gym
import numpy as np
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
import os

from babybotreprise.control.ik_control import MultiController
from babybotreprise.control.frames import Frame, ControllableFrame
from babybotreprise.control.forcefield import TMField, TranslationalField, MisalignmentField, get_linear_func, get_quadratic_func, get_cubic_func, get_inverse_func, get_proportional_func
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


SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene" + ("_v2.xml" if MIMo_VERSION == "v2" else ".xml"))

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

PLOT_STEP = None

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

	# Pipeline
	# 1. create Frames for EEF and field centers
	# 2. create fields
	# 3. create eef point
	# 4. create ik controller
	
	##---- 1. Create frames ----##
	
	EEF 		= Frame(env, "eef:left_hand", "site", 	heading=np.asarray([0, 1, 0]))
	TARGET 		= ControllableFrame(env, "hand_target", "body")
	OBSTACLE	= Frame(env, "left_upper_leg", "body")
	OBSTACLE2	= Frame(env, "left_lower_leg", "body")

	EEF_EYE_L	= Frame(env, "eef:left_eye", "site", 	heading=np.asarray([1, 0, 0]))
	EEF_EYE_R	= Frame(env, "eef:right_eye", "site", 	heading=np.asarray([1, 0, 0]))
	EEF_HEAD	= Frame(env, "eef:head", "site", 		heading=np.asarray([1, 0, 0]))

	TARGET.xpos = np.array([0.3, 0.1, 0.2])

	##---- 2. Create fields ----##

	###---- Arm ----###
	#tgt_reach = TranslationalField(TARGET, tr_func=get_quadratic_func(k=3, s=5))
	tgt_reach = TranslationalField(TARGET, tr_func=get_linear_func(k=50))
	tgt_align = MisalignmentField(TARGET, al_func=get_quadratic_func(k=1, s=1), radii=[0.1, 0.3])
	obs_avoid = TranslationalField(OBSTACLE, is_repulsive=True, tr_func=get_inverse_func(k=0.1), radii=[0.1, 0.2])
	obs_avoid2 = TranslationalField(OBSTACLE2, is_repulsive=True, tr_func=get_inverse_func(k=10), radii=[0.05, 0.1])

	###---- Eyes ----###
	eye_align = MisalignmentField(TARGET, al_func=get_quadratic_func(k=0.02, s=0.7))
	head_align = MisalignmentField(TARGET, al_func=get_quadratic_func(k=1, s=2))
	
	##---- 3+4. Create EEF points and IK controller ----##

	controller = MultiController(env)

	controller_params = [
		{'frame': EEF, 			'subtree_type': 'arm_left', 	'fields': [tgt_reach, tgt_align, obs_avoid]},
		{'frame': EEF_EYE_L, 	'subtree_type': 'eye_left', 	'fields': [eye_align]},
		{'frame': EEF_EYE_R, 	'subtree_type': 'eye_right', 	'fields': [eye_align]},
		{'frame': EEF_HEAD, 	'subtree_type': 'head', 		'fields': [head_align]},
	]
	
	for cp in controller_params:
		controller.add_controller(**cp)

	N_STEPS = 10000
	WARMUP_STEPS = 100

	for _ in range(WARMUP_STEPS):
		env.step(np.zeros(env.action_space.shape))

	print("## ---- Initialized environment with empty loops ----##")

	# DEBUG
	## ---- Touch ---- ##

	# plotter = bbr.visualizers.TouchPlotter(env, limit=0.3, title="Touch sensor points")

	if PLOT_STEP is not None:
	#plotter.plot_touch_sensors()
		fig = plt.figure()
		ax = fig.add_subplot(111, projection='3d')
		_d = dict(
			body_name="left_upper_arm", 
			title="Left Hand Contact Forces",
			fig=fig,
			ax=ax,
			#show_contact_points=True
		)

	# finger range = -160 -> +8

	## Grasp Reflex ##
	grasp_reflex = GraspReflex(env, "left_hand", 
					contact_force_threshold=0.1, contact_disp_threshold=0.003,
					palm_contact_time_threshold=0.1, finger_contact_time_threshold=1.0,
					close_velocity=5, open_velocity=5, rest_velocity_coef=5, 
					minimum_finger_contacts=3 if MIMo_VERSION == "v2" else 1)
	
	
	grasp_reflex.store_rest_pose(REST_HAND)
	grasp_reflex.store_open_pose(OPEN_HAND)
	grasp_reflex.store_close_pose(CLOSED_HAND)

	## Visual Attention ##

	
	torch.autograd.set_grad_enabled(False)
	
	v1hs = bbr.vision.V1SH(padding_mode=padding_mode,
						chroma_params=CHROMA_PARAMS,
						orientation_params=ORIENTATION_PARAMS,
						motion_params=MOTION_PARAMS,
						recurrent_suppression_params=REC_SUPP_PARAMS,
						saliency_suppression_params=SALIENCY_SUPPRESSION_PARAMS,
						device=device,
						dtype=torch.half if device == "cuda" else torch.float32
	)

	#k = 1

	for step in range(N_STEPS):

		ctrl = controller.step()

		ctrl += grasp_reflex.step()

		obs, reward, done, trunc, info = env.step(ctrl)


		#tgt_reach.tr_func = get_linear_func(k=k)


		## Attention Plotting ##
		"""
		img = obs['eye_left']
	
		values, indexes, superimg = v1hs(img)

		# WARN: atm does not work with polar mapping
		if len(indexes) > 0:
			
			selid, point = env.vision.get_3D_point(indexes[0,0], indexes[0,1], 'eye_left')

			if selid == -1:
				body_name = "None"
			else:
				body_name = env.model.body(env.model.geom(selid).bodyid).name
		
			print(f"{body_name}: POS({point})[{indexes[0]}]")
			TARGET.xpos = 0.9*TARGET.xpos + 0.1*point
			
		show_rectangles(img, indexes, border_len=SALIENCY_SUPPRESSION_PARAMS['params']['kernel_size']//2)
		print(f"{EEF.xpos=} {np.linalg.norm(EEF.xpos)} {np.linalg.norm(TARGET.xpos - EEF.xpos)}")
		"""


		if PLOT_STEP is not None and step % PLOT_STEP == 0:
			# print(env.touch.sensor_outputs) # distributed across nearby sensors/ only nearest sensor
			# It's NOT the contact point
			
			cnt = env.touch.get_contacts() # the actual points of contact
			#for c in filter(lambda x: x[1]==lhand_id, cnt):
			#	print(env.touch.get_contact_position_relative(c[0], lhand_id))
			# Find the 3D pos of the contact point relative to the left hand body
			# check if it's the palm or the back of the hand

			#plotter.plot_touch_sensors()
			
			env.touch.plot_force_body_subtree(**_d)
			plt.show()
			plt.pause(1e-6)

		env.render()


if __name__ == "__main__":
	main()

# TODO:
# 1. Add grasp reflex
# 1.1. get all active contact points
# 1.2. if contact points are >0/<0 -> palm/ backhand
# 1.3. if contact remains on the same body for n frames, on the same side, open/ close grasp
# 1.4.1. when to stop closing grasp? -> when there is a contact on the fingers for n frames
# 1.4.2. when to stop opening grasp? -> when fingers joints get to rest position (?OR when there is contact on the fingers?)
