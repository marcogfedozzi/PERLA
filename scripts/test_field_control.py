import mujoco
import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
import mimoEnv
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import SimpleVision
import os

import babybotreprise as bbr
from babybotreprise.control.ik_control import IKController
from babybotreprise.control.eef_point import EEFPoint
from babybotreprise.control.utils import Frame
from babybotreprise.control.velfield import TMField, TranslationalField

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)

# Simulation timestep in seconds.
dt: float = 0.002

def main():
	env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, 
				vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, 
				proprio_params={'components': ['torque',]},
				render_mode="human")

	_ = env.reset()

	env.model.opt.timestep = dt

	# Pipeline
	# 1. create Frames for EEF and field centers
	# 2. create fields
	# 3. create eef point
	# 4. create ik controller
	
	##---- 1. Create frames ----##
	
	EEF 		= Frame(env, "eef:left_hand", "body")
	TARGET 		= Frame(env, "red_cube", "ibody")
	OBSTACLE	= Frame(env, "left_upper_leg", "ibody")

	print(f"EEF xpos = {EEF.xpos}")
	print(f"EEF xmat = {EEF.xmat}")
	print(f"EEF {EEF.env.model}, {EEF.env.data}")
	print(f"EEF {EEF.xpos}, {EEF.xmat}")
	print(f"EEF jac = {EEF.jac}")

	##---- 2. Create fields ----##
	
	# Fields:
	# Attractive and aligned field to target (e.g. red box)
	# Repulsive field to avoid obstacles (e.g. green box, self-body)

	tgt_reach_align = TMField(TARGET) # NOTE: could split translational and alignment to control gains and radii individually
	obs_avoid 		= TranslationalField(OBSTACLE, is_repulsive=True)

	##---- 3. Create EEF point ----##

	eef = EEFPoint(EEF)
	eef.add_fields([tgt_reach_align, obs_avoid])
	
	##---- 4. Create IK controller ----##

	controller = IKController(env, eef, subtree_type="arm_left")

	N_STEPS = 5000
	WARMUP_STEPS = 100


	for _ in range(WARMUP_STEPS):
		env.step(np.zeros(env.action_space.shape))

	print("## ---- Initialized environment with empty loops ----##")

	for step in range(N_STEPS):
		ctrl = controller.step()
		obs, reward, done, trunc, info = env.step(ctrl)
		
		env.render()


if __name__ == "__main__":
	main()
