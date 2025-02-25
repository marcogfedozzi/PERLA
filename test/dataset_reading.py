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




scene_name = "scene_0"

def main():
	
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data", scene_name)

	with initialize(version_base="1.3.2", config_path=os.path.relpath(dirpath, file_dir), job_name="config"):
		cfg = compose(config_name="config")

	assert os.path.exists(dirpath), f"Directory {dirpath} does not exist"

	aux_data = torch.load(os.path.join(dirpath, "aux_data.pt"))

	print(aux_data.keys())

	traj_len = aux_data["trajectory_lengths"]

	data: TensorDict = TensorDict.load_memmap(os.path.join(dirpath, "data"))

	proprio = data["states", "observation"]
	print(proprio.shape)

	# NOTE on actions:
	# only the actuators controlled by the reflexes are present in the stored actions
	# while the proprioception contains all the joints.
	# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
	# and "actuator_ids" for the actions

	vision_params = VisionParams(**dict(cfg.env.vision))
	touch_params = TouchParams(cfg.env.version)
	MIMo_POSE = bbr.control.params.body_poses.get_pose(cfg.env.pose)

	"""
	env: MIMoCustomEnv = gym.make("MIMoCustom-v0", model_path=os.path.join(SCENE_DIRECTORY, cfg.scene.output_scene_file),
				vision_params=VISION_PARAMS, vision_class=vision_params.vision_class,
				proprio_params={'components': cfg.env.proprio}, 
				touch_params=touch_params.params,
				render_mode="rgb_array",
				initial_qpos=MIMo_POSE.fixed_joint_posture,
	)

	from mimoEnv.utils import get_joint_qpos_addr

	for k in sorted(aux_data["active_joints"]["joint_ids"]):
		print(k, get_joint_qpos_addr(env.model, k))

	for jnt in range(0, 48):
		print(jnt, env.model.joint(jnt).name, env.model.joint(jnt).qposadr[0])

	fig, ax = plt.subplots()
	img = data["states", "eye_left"][0, 0]

	im = ax.imshow(unwrap_lp(img))
	ax.set_title(f"Frame 0")

	def update(frame):
		img = data["states", "eye_left"][0, frame]
		im.set_array(unwrap_lp(img))
		ax.set_title(f"Frame {frame}")
		return [im, ax]

	ani = FuncAnimation(fig, update, frames=traj_len[0], interval=5)
	plt.show()
	"""

	print(data.shape)

	batch_size = 1

	train_dl = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)
	#test_dl = DataLoader(data[1], batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)
	
	for i, batch in enumerate(train_dl):
		print(i)
		for k in batch['states'].keys():
			print(k, batch['states', k].shape)
		print(batch["actions"].shape)
		break

	# TODO: make collector to sample one state at random from a random trajectory + the following state (like a RL collector)

	"""
	fig, ax = plt.subplots()
	img = data["states", "eye_left"]

	im = ax.imshow(unwrap_lp(img))
	ax.set_title(f"Frame 0")

	def update(frame):
		img = data["states", "eye_left"][0, frame]
		im.set_array(unwrap_lp(img))
		ax.set_title(f"Frame {frame}")
		return [im, ax]

	ani = FuncAnimation(fig, update, frames=traj_len[0], interval=5)
	plt.show()
	"""


if __name__ == "__main__":
	main()