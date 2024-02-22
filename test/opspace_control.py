# https://github.com/kevinzakka/mjctrl/blob/main/opspace.py
# Ref: https://khatib.stanford.edu/publications/pdfs/Khatib_1987_RA.pdf
# notice that Jacobians relate forces in operational and joint space too, not just velocities!
# https://studywolf.wordpress.com/2013/09/02/robot-control-jacobians-velocity-and-force/

import mujoco
import gymnasium as gym
import time
import numpy as np
from numpy.typing import NDArray
import mimoEnv
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import LogPolarVision, SimpleVision
import os
import cv2 as cv

import babybotreprise as bbr

from time import sleep

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

LEFT_EYE_CAMERA     = 0
RIGHT_EYE_CAMERA    = 1
BIRDVIEW_CAMERA     = -1

camera_id = BIRDVIEW_CAMERA
FPS = 30
DURATION = 5

def main():
	env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, vision_params=DEFAULT_VISION_PARAMS, vision_class=SimpleVision, render_mode="human")
	max_steps  = 5000 #5000

	_ = env.reset()
	

	joint_names = []
	joint_ids = []
	for i in range(env.model.njnt):
		joint_name = env.model.joint(i).name
		joint_id = env.model.joint(i).id
		if joint_name.startswith("robot:") and ('left' in joint_name):
			joint_names.append(joint_name)
			joint_ids.append(joint_id)

	#for i in range(env.model.nu):
	#	print(env.model.actuator(i).name)
		
	sleep(5)
	return
		
	actuator_names = []
	actuator_ids = []
	for i in range(env.model.nu):
		actuator_name = env.model.actuator(i).name
		if actuator_name.startswith("act:"):
			actuator_id = env.model.actuator(i).id
			actuator_name = actuator_name.split('act:')[1]
			if env.model.actuator(i).trnid[0] in joint_ids:
				actuator_names.append(actuator_name)
				actuator_ids.append(actuator_id)
		
	print(joint_names)
	print(actuator_names)
	return
	
	print(dof_ids)
	print(actuator_i)

	site_name = "eef:left_hand"

	goal_body_name = "red_cube"

	goal_pose = model.body(goal_body_name).xpos

	###
	jac = np.zeros((6, len(joint_names)))

	###

	while True:
		current_pose = model.site(site_name).xpos

		dx = goal_pose - current_pose


if __name__ == "__main__":
	main()