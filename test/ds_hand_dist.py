import gymnasium as gym

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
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

from scipy.spatial.transform import Rotation as R
import mimoEnv.utils as me_utils

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions


def read_dist(scene_name: str):
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data", scene_name)

	with initialize(version_base="1.3.2", config_path=os.path.relpath(dirpath, file_dir), job_name="config"):
		cfg = compose(config_name="config")

	assert os.path.exists(dirpath), f"Directory {dirpath} does not exist"

	data: TensorDict = TensorDict.load_memmap(os.path.join(dirpath, "storage"))

	batch_size = 10

	train_dl = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)
	dists = np.zeros((len(train_dl)*batch_size,), dtype=np.float32)


	for i, batch in enumerate(train_dl):
		if i == 0:
			batch["eef"][0] = batch["eef"][1] # first element has uninitialized values

		p0 = batch["eef", "left_hand", "xpos"]
		p1 = batch["eef", cfg.prereaching_reflex.dominant_eye+"_eye", "xpos"]
		p1_xquat = batch["eef", cfg.prereaching_reflex.dominant_eye+"_eye", "xquat"]
		p1_xmat = R.from_quat(me_utils.quat_wfirst_b(p1_xquat)).as_matrix()
		t = p1_xmat[..., 0]#
		dists[i*batch_size:(i+1)*batch_size] = bbr.reflexes.utils.get_line_distance(p0, p1, t_line=t)



	return dists

if __name__ == "__main__":
	seeds = [0, 1,]

	fig, axes= plt.subplots(2, 2)
	axes = axes.flatten()
	axes[0].set_title("Distances per seed")
	axes[1].set_title("Mean and std across seeds")

	for ax_ in axes[:2]:
		ax_.set_ylim(0, 0.5)

	dists = []

	skip = 100
	
	for seed in seeds:
		scene_name = f"scene_{seed}"
		d = read_dist(scene_name)[skip:]
		axes[0].plot(d, label=f"seed_{seed}")
		dists.append(d)

	# TODO: plot mean line and std deviation
	dists = np.stack(dists, axis=0)[:,skip:]
	_mean, _std = np.mean(dists, axis=0), np.std(dists)
	axes[1].fill_between(np.arange(len(dists[0])), _mean-_std, _mean+_std, alpha=0.5)
	axes[1].plot(np.arange(len(dists[0])), _mean, label="mean")

	# -- Hist -- #

	axes[2].hist(dists.flatten(), bins=10, density=True, alpha=0.5, label="hist")

	axes[3].set_axis_off()

	plt.show()
	plt.legend()