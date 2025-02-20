import gymnasium as gym
import numpy as np

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
from mimoEnv import utils as me_utils
import os

import babybotreprise as bbr
from babybotreprise.reflexes import GraspReflex

from matplotlib import pyplot as plt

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


SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "grasp_reflex" + ("_v2.xml" if MIMo_VERSION == "v2" else ".xml"))

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

PLOT_STEP = None # 20


def main():

	MIMo_POSE = bbr.control.params.body_poses.get_pose("supine")
	print(SELFBODY_XML)
	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML,
				initial_qpos = MIMo_POSE.fixed_joint_posture,
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]},
				touch_params=TOUCH_PARAMS if MIMo_VERSION == "v2" else TOUCH_PARAMS,
				render_mode="human")
	_ = env.reset()

	env.model.opt.timestep = dt
	
	N_STEPS = 10000

	grasp_reflex_l = GraspReflex(env, "left_hand", 
					contact_force_threshold=0.1, contact_disp_threshold=0.003,
					palm_contact_time_threshold=0.1, finger_contact_time_threshold=1.0,
					close_velocity=1, open_velocity=1, rest_velocity_coef=1.0)
	grasp_reflex_l.store_rest_pose(L_REST_HAND)
	grasp_reflex_l.store_open_pose(L_OPEN_HAND)
	grasp_reflex_l.store_close_pose(L_CLOSED_HAND)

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

	for step in range(N_STEPS):

		# ctrl = np.zeros((env.model.nu), dtype=np.float64)
		ctrl = grasp_reflex_l.step()


		obs, reward, done, trunc, info = env.step(ctrl)

		print("######")
		print(grasp_reflex_l.state)

# 		for c in cnt:
# 			print(f"{c[0]} - {env.model.body(c[1]).name}")

		if PLOT_STEP is not None and step % PLOT_STEP == 0:
			env.touch.plot_force_body_subtree(**_d)
			plt.show()
			plt.pause(1e-6)
		
		env.render()

		"""
		for jnt, name in zip(grasp_reflex.jnt_ids, grasp_reflex.jnt_names):
			print(f"{name}: {env.data.qvel[jnt]}")
		
		"""

		print("######")

if __name__ == "__main__":
	main()