import gymnasium as gym
import numpy as np

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.reflexes.pereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex

from babybotreprise.visualizers.attention_vis import AttentionVisualizer

from mimoEnv.scene_composition import SceneComposer

from babybotreprise.control.poses import SITTING_POSITION


import cv2 as cv

MIMo_VERSION = "v1"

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


np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

IS_LOGPOLAR 	= True
IS_LOWRES 		= True
SHOW_ATTENTION 	= True
RECORD_VIDEO 	= False
if RECORD_VIDEO:
	import cv2

if IS_LOGPOLAR:
	if IS_LOWRES:
		from babybotreprise.vision.utils import LOWRES_LOGPOLAR_VISION_PARAMS as VISION_PARAMS
		from mimoVision.vision import LogPolarVision as VisionClass
	else:
		from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS
		from mimoVision.vision import LogPolarVision as VisionClass
else:
	if IS_LOWRES:
		from babybotreprise.vision.utils import LOWRES_VISION_PARAMS as VISION_PARAMS
		from mimoVision.vision import SimpleVision as VisionClass
	else:
		from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS as VISION_PARAMS
		from mimoVision.vision import SimpleVision as VisionClass

rand_gen = True

# TODO:
# [x] add a threshold to the force dependant on the distance from the target (to avoid control values exploding)
# [x] add a controller in joint space to steer towards prefererre joint angles (technically not a reflex)

def main():

	np.random.seed(0)

	bbr.utils.set_logging()

	MIMo_POSE = bbr.control.poses.get_pose("sitting")

	scene_composer = SceneComposer(mimo_version=MIMo_VERSION, room_size_min=[1, 1, 0.7], room_size_max=[2, 2, 1.5], 
								toys_num_range=[5, 10], toy_area_frustum_deg=40, toy_distance_range=[0.2, 0.6], 
								toy_z_max=0.3, toy_scale_range=[0.015, 0.03],
								init_mimo_pos=MIMo_POSE.init_xpos, init_mimo_quat=MIMo_POSE.init_xquat,
								locked_position=MIMo_POSE.locked)
	
	
	if rand_gen:
		scene_composer.make_scene()
		scene_composer.write_scene_file()
	else:
		scene_composer.read_scene_file()

	num_toys = scene_composer.num_toys

	assert num_toys > 0, "No toys in scene!"

	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=scene_composer.output_scene_file, 
				vision_params=VISION_PARAMS, vision_class=VisionClass, 
				proprio_params={'components': ['torque',]}, 
				touch_params=TOUCH_PARAMS,
				render_mode="rgb_array" if RECORD_VIDEO else "human",
				initial_qpos=MIMo_POSE.fixed_joint_posture,
				)

	_ = env.reset()
	
	prereach_reflex = PrereachingReflex(env, 
						head_target_name='head_target',
						left_hand_target_name='hand_target',
						right_hand_target_name='hand_target_1', 
						handedness='both', dominant_eye='left', scheduler_type='complex',
						#hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg'],
						#complex_sched_weights=np.array([0.0,1.0,0,0,0]),
						complex_sched_weights=np.array([0.95,0.05,0.0,0,0]),
						period=0.01, dist_args=dict(a=3, b=3),
						#period=3, dist_args=dict(a=3, b=3),
						reference_qpos=MIMo_POSE.target_joint_posture,
						noise_params=dict(
							legs=dict(noise_var=0.0, noise_lambda=0.1),
							eyes=dict(noise_var=0.01, noise_lambda=0.1),
							head=dict(noise_var=0.3, noise_lambda=0.01),
							arms=dict(noise_var=0.2, noise_lambda=0.01),
						),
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
	

	visualizer = AttentionVisualizer(IS_LOGPOLAR, prereach_reflex._scheduler.attn.v1hs)

	N_PRE_STEPS = 0 #200
	N_STEPS = 10000


	# Get simulation to stable point
	for i in range(N_PRE_STEPS):
		env.step(np.zeros(env.action_space.shape))
	
	
	obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))

	front_params = bbr.control.AutonomousMocapControl.DEFAULT_PATH_PARAMS["front"]
	front_params["check_collision"] = True
	front_params["time"] = (1, 3)
	front_params["offset"] = {"min": (0.2,-0.1,0), "max": (0.3,0.1,0)}

	osc_params = bbr.control.AutonomousMocapControl.DEFAULT_PATH_PARAMS["oscillation"]
	osc_params["check_collision"] = True

	toy_ctrl = bbr.control.AutonomousMocapControl(env, "toy_mocap", "toy_ctrl", 
											   num_toys=num_toys, time_between_motions=3,
											   offset_body="head", path_params={"front": front_params, "oscillation": osc_params}
											)

	toy_ctrl.start()

	imgs = []

	for i in range(N_STEPS):

		toy_ctrl.step()

		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		obs, reward, done, trunc, info = env.step(ctrl)

		if SHOW_ATTENTION and len(prereach_reflex._scheduler.attn.attn_win) > 0:
			point = np.median(prereach_reflex._scheduler.attn.attn_win, axis=0)
			indexes = env.vision.get_2d_from_3d(point, 'eye_left')
			superimg = prereach_reflex._scheduler.attn.superimg
			visualizer.show(obs, superimg, 'eye_left', indexes, vis_type="rect")
			
			cv.waitKey(1)

		if RECORD_VIDEO:
			img = env.render()
			img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
			imgs.append(img_bgr)
		
		else:
			env.render()
		
	if RECORD_VIDEO:
		print("Saving video recording...")
		# Define the codec and create a VideoWriter object
		fourcc = cv2.VideoWriter_fourcc(*'mp4v')
		out = cv2.VideoWriter('output.mp4', fourcc, 60.0, (imgs[0].shape[1], imgs[0].shape[0]))

		# Write the frames to the video file
		for img in imgs:
			out.write(img)

		# Release the VideoWriter object
		out.release()


if __name__ == "__main__":
	main()