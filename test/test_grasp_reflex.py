import gymnasium as gym
import numpy as np
from mimoEnv.envs.custom import TOUCH_PARAMS
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
from mimoEnv.envs.custom import MIMoCustomEnv
from mimoEnv import utils as me_utils
import os

from babybotreprise.reflexes import GraspReflex

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "grasp_reflex.xml")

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

	"robot:left_hand1": np.array([-1.6]), "robot:left_hand2": np.array([0.0]), "robot:left_hand3": np.array([0.0]),
	#"robot:left_fingers": np.array([-0.9]),
}

def main():
	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML,
				initial_qpos = SITTING_POSITION,
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]}, touch_params=TOUCH_PARAMS,
				render_mode="human")

	#me_utils.unlock_joint(env.model, "robot:left_fingers")
	_ = env.reset()

	env.model.opt.timestep = dt
	
	N_STEPS = 10000

	grasp_reflex = GraspReflex(env, "left_hand", 
					contact_force_threshold=0.1, contact_disp_threshold=0.003, contact_time_threshold=0.01, 
					close_velocity=5, open_velocity=5, rest_velocity_coef=2)
	grasp_reflex.store_rest_pose(np.asarray([-0.9,]))

	for step in range(N_STEPS):

		# ctrl = np.zeros((env.model.nu), dtype=np.float64)
		ctrl = grasp_reflex.step()

		print(grasp_reflex.state)

		obs, reward, done, trunc, info = env.step(ctrl)
		
		env.render()


if __name__ == "__main__":
	main()