import gymnasium as gym
import numpy as np

from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
from mimoEnv import utils as me_utils
import os

from babybotreprise.reflexes import GraspReflex

from matplotlib import pyplot as plt

MIMo_VERSION = "v2"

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


SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "grasp_reflex" + "_v2.xml" if MIMo_VERSION == "v2" else ".xml")

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

SITTING_POSITION = {

    "robot:head_swivel": np.array([0.385]), "robot:head_tilt": np.array([0.219]),
	"robot:head_tilt_side": np.array([0]),
    "robot:left_eye_horizontal": np.array([0]), "robot:left_eye_vertical": np.array([0]),
    "robot:left_eye_torsional": np.array([0]), "robot:right_eye_horizontal": np.array([0]),
    "robot:right_eye_vertical": np.array([0]), "robot:right_eye_torsional": np.array([0]),
    
    "robot:hip_lean1": np.array([-0.1]), 
    "robot:hip_rot1": np.array([-0.124]),
	"robot:hip_bend1": np.array([0.533]),
	"robot:hip_lean2": np.array([-0.02]),
	"robot:hip_rot2": np.array([-0.101]),
	"robot:hip_bend2": np.array([0.519]),
	
	"robot:right_hip1": np.array([-1.39]), "robot:right_hip2": np.array([-0.891]),
	"robot:right_hip3": np.array([0.546]), "robot:right_knee": np.array([-2.07]),
	"robot:right_foot1": np.array([-0.496]), "robot:right_foot2": np.array([0.01]),
	"robot:right_foot3": np.array([0.048]), "robot:right_toes": np.array([0.01]),

	"robot:left_hip1": np.array([-0.725]), "robot:left_hip2": np.array([-0.006]),
	"robot:left_hip3": np.array([0.7156]), "robot:left_knee": np.array([-0.352]),
	"robot:left_foot1": np.array([-0.468]), "robot:left_foot2": np.array([0.03]),
	"robot:left_foot3": np.array([-0.033]), "robot:left_toes": np.array([0.0]),

	"robot:left_shoulder_horizontal": np.array([1.2]), "robot:left_shoulder_ad_ab": np.array([0.7]),
	"robot:left_shoulder_rotation": np.array([-1.6]), 
	"robot:left_elbow": np.array([-0.8]),

	"robot:left_hand1": np.array([-1.6]), "robot:left_hand2": np.array([0.05]), "robot:left_hand3": np.array([0.1]),
	#"robot:left_fingers": np.array([-0.9]),
}

PLOT_STEP = None # 20

# TODO:
# 1. Create "mask" to multiply control signal for opening-closing in grasp reflex, so that thumb and little finger distal
# rotate in the opposite direction wrt to the rest (aka, closing towards the palm)
# 2. return the ID of the touched body in the contact detection function, so that we can ignore from grasp reflex
# self contacts between the fingers

def main():
	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML,
				initial_qpos = SITTING_POSITION,
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]},
				touch_params=TOUCH_PARAMS if MIMo_VERSION == "v2" else TOUCH_PARAMS,
				render_mode="human")

	_ = env.reset()

	env.model.opt.timestep = dt
	
	N_STEPS = 10000

	grasp_reflex = GraspReflex(env, "left_hand", 
					contact_force_threshold=0.1, contact_disp_threshold=0.003,
					palm_contact_time_threshold=0.1, finger_contact_time_threshold=1.0,
					close_velocity=1, open_velocity=1, rest_velocity_coef=1.0)
	
	
	grasp_reflex.store_rest_pose(REST_HAND)
	grasp_reflex.store_open_pose(OPEN_HAND)
	grasp_reflex.store_close_pose(CLOSED_HAND)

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
		ctrl = grasp_reflex.step()


		obs, reward, done, trunc, info = env.step(ctrl)

		print("######")
		print(grasp_reflex.state)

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