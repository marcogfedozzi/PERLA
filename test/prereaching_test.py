import gymnasium as gym
import numpy as np

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex

from babybotreprise.visualizers.attention_vis import AttentionVisualizer

from mimoEnv.scene_composition import SceneComposer
from babybotreprise.control.utils import IndexGetter
from mimoEnv.utils import body_pos_to_world

import cv2 as cv
import matplotlib.pyplot as plt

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
SHOW_ATTENTION 	= False
_PLOT_JOINT_OPTS = ['qpos', 'qvel', 'qacc', 'ctrl']

RECORD_VIDEO 	= False
if RECORD_VIDEO:
	import cv2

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


rand_gen = False

# TODO: test if the orientation avoidance works
# TODO: toggle arm target control only if an object is in view/ if saliency is higher than threshold
# 	NOTE: there are already instances in which the saliency is None, BUT they are treated as the scheduler hadn't fired yet, so the control will keep 
#		  trying to reach for it. I could simply multiply the control values by a constant (<1) with each timestep (with a lower limit, do not let it
#		  reach 0)

def main():

	np.random.seed(0)

	bbr.utils.set_logging()

	MIMo_POSE = bbr.control.params.body_poses.get_pose("supine")
	MIMo_CTRL = bbr.control.params.body_ctrls.get_ctrl(ctrl_field_p="lax", ctrl_joint_p="weak", ctrl_noise_p=None)
	TOYS_PATH = bbr.control.params.toys_path.get_path("supine")


	PLOT_JOINTS = 'none' #'qpos'

	if PLOT_JOINTS in _PLOT_JOINT_OPTS:
		target_joint_values = {}
		if PLOT_JOINTS == 'qpos':
			from babybotreprise.visualizers.joint_plot import QposJointPlotter as QJointPlotter
			target_joint_values=MIMo_POSE.target_joint_posture
		elif PLOT_JOINTS == 'qvel':
			from babybotreprise.visualizers.joint_plot import QvelJointPlotter as QJointPlotter
		elif PLOT_JOINTS == 'qacc':
			from babybotreprise.visualizers.joint_plot import QaccJointPlotter as QJointPlotter
		elif PLOT_JOINTS == 'ctrl':
			from babybotreprise.visualizers.joint_plot import CtrlJointPlotter as QJointPlotter
	else:
		PLOT_JOINTS = None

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


	N_PRE_STEPS = 0 #200
	N_STEPS = 10000


	# Get simulation to stable point
	for i in range(N_PRE_STEPS):
		env.step(np.zeros(env.action_space.shape))

	prereach_reflex = PrereachingReflex(env, 
						head_target_name='head_target',
						left_hand_target_name='hand_target',
						right_hand_target_name='hand_target_1', 
						handedness='both', dominant_eye='left', scheduler_type='complex',
						hand_obstacle_names=['left_upper_leg', 'right_upper_leg', 'left_lower_leg', 'right_lower_leg', 'lower_body'],
						complex_sched_weights=np.array([0.95,0.05,0.0,0,0]),
						#complex_sched_weights=np.array([0.0,0.0,0.0,0,1]), fixed_target_pos=body_pos_to_world(env.data, [0.15, -0.05, 0.1], env.model.body('upper_body').id),
						period=0.1, dist_args=dict(a=3, b=3),
						reference_qpos=MIMo_POSE.target_joint_posture,
						noise_params=MIMo_CTRL.noise_params,
						field_params=MIMo_CTRL.field_params, 
						joint_ctrl_params=MIMo_CTRL.joint_ctrl_params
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


	toy_ctrl = bbr.control.AutonomousMocapControl(env, "toy_mocap", "toy_ctrl", 
											   num_toys=num_toys, time_between_motions=TOYS_PATH.time_between_motions,
											   offset_body=TOYS_PATH.offset_body, path_points=TOYS_PATH.points,
											)

	visualizer = AttentionVisualizer(env.vision, prereach_reflex._scheduler.attn.v1hs, normalization_thresh=0)

	if PLOT_JOINTS:
		jnt_plotter = QJointPlotter(env, 
						IndexGetter(env.model)(
							subtree_type='head'), 
							#joint_list=MIMo_POSE.target_joint_posture.keys(), check_constraints=False), 
						target_joint_values=target_joint_values, rangelim=30.0)

	
	
	obs, reward, done, trunc, info = env.step(np.zeros(env.action_space.shape))


	toy_ctrl.start()

	imgs = []

	indexes = IndexGetter(env.model)(subtree_type='head')

	for i in range(N_STEPS):

		toy_ctrl.step()

		ctrl = prereach_reflex.step(obs)

		ctrl += grasp_reflex_l.step()
		ctrl += grasp_reflex_r.step()

		obs, reward, done, trunc, info = env.step(ctrl)

		#print(ctrl[indexes['actuator_ids']])

		if PLOT_JOINTS:
			jnt_plotter.plot()
			plt.show(block=False)

		if SHOW_ATTENTION and len(prereach_reflex._scheduler.attn.attn_win) > 0:
			point = np.median(prereach_reflex._scheduler.attn.attn_win, axis=0)
			indexes = env.vision.get_2d_from_3d(point, 'eye_left')
			superimg = prereach_reflex._scheduler.attn.superimg
			visualizer.show(obs, superimg, 'eye_left', indexes, vis_type="all")
			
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