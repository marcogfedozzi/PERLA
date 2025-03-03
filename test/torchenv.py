
import gymnasium as gym
import numpy as np

from mimoEnv.envs.custom import MIMoCustomEnv
from mimoEnv.scene_composition import SceneComposer
import torchrl.envs

import babybotreprise as bbr
from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex

import hydra
from omegaconf import DictConfig, OmegaConf

import random
import torch
import os
import logging
from babybotreprise.vision.utils import VisionParams
from babybotreprise.touch.utils import TouchParams

from tensordict import TensorDict
import torchrl
from torchrl.collectors import SyncDataCollector

from babybotreprise.envs import MIMoToysEnv

from torchrl.envs import GymWrapper, GymEnv
from tensordict.nn import TensorDictModule

import cv2 as cv

logpolar = False

lowres_vision = True

MIMo_version = "v1"

if lowres_vision:
	from babybotreprise.vision.utils import LOWRES_LOGPOLAR_VISION_PARAMS as VISION_PARAMS
else: 
	from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS 


def unwrap_lp(img, eye="eye_left"):
	img = img.squeeze().numpy()
	img = cv.warpPolar(img,
						maxRadius=VISION_PARAMS[eye]["maxRadius"],
						dsize=(VISION_PARAMS[eye]["width"], VISION_PARAMS[eye]["height"]),
						center=(VISION_PARAMS[eye]["width"] / 2, VISION_PARAMS[eye]["height"] / 2),
						flags=cv.WARP_POLAR_LOG + cv.WARP_INVERSE_MAP + cv.WARP_FILL_OUTLIERS
					)
	return img




@hydra.main(version_base="1.3.2", config_path="../config/dataset", config_name="default")
def main(cfg: DictConfig):

	np.random.seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging()

	MIMo_CTRL = bbr.control.params.body_ctrls.get_ctrl(**dict(cfg.env.control))

	vision_params = VisionParams(**dict(cfg.env.vision))
	touch_params = TouchParams(cfg.env.version)
	"""

	env: GymEnv = GymEnv("MIMoToysEnv-v0",
				init_pose=cfg.env.pose,
				vision_params=vision_params.params, 
				vision_class=vision_params.vision_class, 
				proprio_params={'components': cfg.env.proprio}, 
				touch_params=touch_params.params,
				render_mode="rgb_array",
				scene_params=dict(cfg.scene),
				is_toy_control_active=True,
				goals_in_observation=True,
	)
	"""
	env = GymEnv("MIMoShowroom-v0", render_mode="rgb_array", goals_in_observation=True)


	#torchrl.envs.utils.check_env_specs(env)

	td: TensorDict = env.rollout(500)

	print(td)
	td_mem = td.memmap()

	print(td_mem)
	return

	import matplotlib.pyplot as plt
	import matplotlib.animation as animation

	# Extract the frames from the tensordict
	eye_left_frames = td["eye_left"]
	eye_right_frames = td["eye_right"]

	# Create a figure and axes
	fig, (ax1, ax2) = plt.subplots(1, 2)


	func = unwrap_lp if logpolar else lambda x: x

	# Initialize the two image plots
	im1 = ax1.imshow(func(eye_left_frames[0]))
	im2 = ax2.imshow(func(eye_right_frames[0]))

	def update(frame):
		im1.set_array(func(eye_left_frames[frame]))
		im2.set_array(func(eye_right_frames[frame]))
		return im1, im2

	# Create the animation
	ani = animation.FuncAnimation(fig, update, frames=len(eye_left_frames), blit=True)

	# Display the animation
	plt.show()

	#td_mem = td.memmap()

	"""
	td = env.rand_step()

	print(td)
	"""

	print(env.action_keys)

	return


if __name__ == "__main__":
	main()