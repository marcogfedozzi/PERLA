import gymnasium as gym

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

import torch
import os
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv

from hydra import compose, initialize
from omegaconf import OmegaConf
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY
from mimoVision.vision import LogPolarVision

from torch.utils.data import DataLoader

from tensordict import TensorDict
from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
import hydra

import tqdm

from functools import partial

def unwrap_lp(img, eye, vision_params=None):
	img = img.squeeze().numpy()
	vp = vision_params[eye]
	img = cv.warpPolar(img,
						maxRadius=vp["maxRadius"],
						dsize=(vp["width"], vp["height"]),
						center=(vp["width"] / 2, vp["height"] / 2),
						flags=cv.WARP_POLAR_LOG + cv.WARP_INVERSE_MAP + cv.WARP_FILL_OUTLIERS
					)
	return img


# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

#scene_name = "scene_s42_w0_1_0_0_0_fpl_jpd_npc_tpe_sp025"
scene_name = "scene_s42_w08_005_01_005_0_fpl_jpd_npc_tpe_sp1"

def main():
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data", scene_name)

	with initialize(version_base="1.3.2", config_path=os.path.relpath(dirpath, file_dir), job_name="config"):
		cfg = compose(config_name="config")

	
	assert os.path.exists(dirpath), f"Directory {dirpath} does not exist"

	aux_data = torch.load(os.path.join(dirpath, "aux_data.pt"))

	print(aux_data.keys())

	# Load using the same replay buffer used for dumping

	buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer, batch_size=1)
	buffer.load(os.path.join(dirpath))

	buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))
	buffer._batch_size = 1
	print(buffer._batch_size)

	print(buffer["eye_left"].shape)

	print(buffer["observation"].shape)


	eye_left_frames 	= buffer["eye_left"]
	eye_right_frames 	= buffer["eye_right"]

	# Create a figure and axes
	fig, (ax1, ax2) = plt.subplots(1, 2)
	fig.suptitle("Frame 0")

	func = partial(unwrap_lp, vision_params=dict(cfg.env.env.vision_params)) if cfg.env.env.vision_class==LogPolarVision else lambda x: x

	# Initialize the two image plots
	im1 = ax1.imshow(func(eye_left_frames[0], eye="eye_left"))
	im2 = ax2.imshow(func(eye_right_frames[0], eye="eye_right"))

	ax1.set_xticks([])
	ax1.set_yticks([])
	ax2.set_xticks([])
	ax2.set_yticks([])

	fig.tight_layout()

	pbar = tqdm.tqdm(total=len(buffer), desc="Processing frames")

	def update(frame):
		idx, batch = frame
		pbar.update(1)
		im1.set_array(func(batch["eye_left"][0], eye="eye_left"))
		im2.set_array(func(batch["eye_right"][0], eye="eye_right"))

		fig.suptitle(f"Frame {idx}")
		return [im1, im2]
	

	#ani = FuncAnimation(fig, update, frames=range(len(buffer)), interval=5)
	ani = FuncAnimation(fig, update, frames=enumerate(buffer), interval=5)
	ani.save(os.path.join(dirpath, "dataset_read.mp4"), writer='ffmpeg', fps=200)

	# plt.show()

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()