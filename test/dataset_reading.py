import gymnasium as gym

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

import torch
import os
from matplotlib.animation import FuncAnimation
import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv

from babybotreprise.vision.utils import VisionParams
from babybotreprise.touch.utils import TouchParams
from hydra import compose, initialize
from omegaconf import OmegaConf
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY

from torch.utils.data import DataLoader

from tensordict import TensorDict

from functools import partial

def unwrap_lp(img, eye="eye_left", vision_params=None):
	img = img.squeeze().numpy()
	img = cv.warpPolar(img,
						maxRadius=vision_params[eye]["maxRadius"],
						dsize=(vision_params[eye]["width"], vision_params[eye]["height"]),
						center=(vision_params[eye]["width"] / 2, vision_params[eye]["height"] / 2),
						flags=cv.WARP_POLAR_LOG + cv.WARP_INVERSE_MAP + cv.WARP_FILL_OUTLIERS
					)
	return img


# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

scene_name = "scene_42"

def main():
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data", scene_name)

	with initialize(version_base="1.3.2", config_path=os.path.relpath(dirpath, file_dir), job_name="config"):
		cfg = compose(config_name="config")

	
	vision_params = VisionParams(**dict(cfg.env.vision))
	touch_params = TouchParams(cfg.env.version)
	MIMo_POSE = bbr.control.params.body_poses.get_pose(cfg.env.pose)

	assert os.path.exists(dirpath), f"Directory {dirpath} does not exist"

	aux_data = torch.load(os.path.join(dirpath, "aux_data.pt"))

	print(aux_data.keys())

	traj_len = aux_data["trajectory_lengths"]

	data: TensorDict = TensorDict.load_memmap(os.path.join(dirpath, "storage"))

	proprio = data["observation"]
	print(proprio.shape)

	print(data.shape)

	print(vision_params.params)

	batch_size = 1

	train_dl = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)

	eye_left_frames 	= data["eye_left"]
	eye_right_frames 	= data["eye_right"]

	# Create a figure and axes
	fig, (ax1, ax2) = plt.subplots(1, 2)
	fig.suptitle("Frame 0")

	func = partial(unwrap_lp, vision_params=vision_params.params) if vision_params.is_logpolar else lambda x: x

	# Initialize the two image plots
	im1 = ax1.imshow(func(eye_left_frames[0]))
	im2 = ax2.imshow(func(eye_right_frames[0]))

	ax1.set_xticks([])
	ax1.set_yticks([])
	ax2.set_xticks([])
	ax2.set_yticks([])

	fig.tight_layout()

	def update(frame):
		idx, batch = frame
		im1.set_array(func(batch["eye_left"][0]))
		im2.set_array(func(batch["eye_right"][0]))

		fig.suptitle(f"Frame {idx}")
		return [im1, im2]

	ani = FuncAnimation(fig, update, frames=enumerate(train_dl), interval=5)
	ani.save(os.path.join(dirpath, "dataset_read.mp4"), writer='ffmpeg', fps=200)

	#plt.show()



if __name__ == "__main__":
	main()