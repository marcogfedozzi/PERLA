import mimoEnv.envs
import mujoco
import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
import mimoEnv
from mimoEnv.envs.custom import TOUCH_PARAMS
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS, MIMoEnv
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
import mimoEnv.utils as env_utils
import os

import babybotreprise as bbr
from babybotreprise.control.ik_control import IKController, NoisyIKController, MultiController
from babybotreprise.control.eef_point import EEFPoint
from babybotreprise.control.utils import Frame
from babybotreprise.control.velfield import TMField, TranslationalField, MisalignmentField, get_linear_func, get_quadratic_func, get_cubic_func, get_inverse_func, get_proportional_func

import matplotlib.pyplot as plt

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002


def main():
	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]}, touch_params=TOUCH_PARAMS,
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
	
	EEF 		= Frame(env, "eef:left_hand", "body", heading=np.asarray([0, 1, 0]))
	TARGET 		= Frame(env, "red_cube", "body")
	OBSTACLE	= Frame(env, "left_upper_leg", "body")

	EEF_EYE_L	= Frame(env, "left_eye", "body", heading=np.asarray([1, 0, 0]))
	EEF_EYE_R	= Frame(env, "right_eye", "body", heading=np.asarray([1, 0, 0]))
	EEF_HEAD	= Frame(env, "eef:head", "body", heading=np.asarray([1, 0, 0]))

	##---- 2. Create fields ----##

	###---- Arm ----###
	tgt_reach = TranslationalField(TARGET, tr_func=get_quadratic_func(k=3, s=5))
	tgt_align = MisalignmentField(TARGET, al_func=get_quadratic_func(k=2, s=3), radii=[0.1, 0.3])
	obs_avoid = TranslationalField(OBSTACLE, is_repulsive=True, tr_func=get_inverse_func(k=0.01), radii=[0.1, 0.2])

	###---- Eyes ----###
	eye_align = MisalignmentField(TARGET, al_func=get_quadratic_func(k=1,s=2))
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

	PLOT_STEP = 10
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


	for step in range(N_STEPS):

		ctrl = controller.step()

		obs, reward, done, trunc, info = env.step(ctrl)

		if step % PLOT_STEP == 0:
			#print(env.get_touch_obs())
			#plotter.plot_touch_sensors()
			#env.touch.plot_force_body_subtree(**_d, fig=fig, ax=ax)
			env.touch.plot_force_body_subtree(**_d)
			plt.show()
			plt.pause(1e-6)

		env.render()


if __name__ == "__main__":
	main()

# TODO:
# 1. Change EEF from bodies to sites
