import gymnasium as gym
import numpy as np
import os

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.reflexes.pereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex

import cv2 as cv

MIMo_VERSION = "v2"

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


SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene" + ("_v2.xml" if MIMo_VERSION == "v2" else ".xml"))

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


def main():
	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=VISION_PARAMS, vision_class=VisionClass, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="human")

	_ = env.reset()

	env.model.opt.timestep = dt
	
	prereach_reflex = PrereachingReflex(env, 
						head_target_name='head_target',
						left_hand_target_name='hand_target',
						right_hand_target_name='hand_target_1', 
						handedness='both', dominant_eye='left', scheduler_type='complex',
						hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg'],
						complex_sched_weights=np.array([3, 8, 2, 1]),
						fixed_target_pos=np.array([0.3, 0.0, 0.5]),
						period=10.0, dist_args=dict(a=3, b=3)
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
	
	N_STEPS = 10000

	obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

	res = [VISION_PARAMS['eye_left']['width'], VISION_PARAMS['eye_left']['height']]

	# get eyese indexes
	from babybotreprise.control.utils import IndexGetter

	_t = 'left_eye'

	idxs = IndexGetter(env.model)(subtree_type=_t)


	for i in range(N_STEPS):

		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		obs, reward, done, trunc, info = env.step(ctrl)

		indexes = env.vision.get_2d_from_3d(prereach_reflex.targets['head'].xpos, 'eye_left')

		#bbr.vision.utils.show_rectangles(obs['eye_left'], indexes, border_len=11)

		cv.imshow("Left Eye", cv.cvtColor(obs['eye_left'], cv.COLOR_RGB2BGR))
		cv.waitKey(1)

		env.render()

if __name__ == "__main__":
	main()