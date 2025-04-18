import gymnasium as gym
import numpy as np
import torchrl.envs

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.actors import ReflexivePolicy


import babybotreprise as bbr

from mimoEnv.utils import body_pos_to_world
from typing import Dict, List

import cv2 as cv
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import os
import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from tensordict import TensorDict
import torchrl
from numpy.typing import NDArray
import torch
import random
import mimoEnv.utils as me_utils
from scipy.spatial.transform import Rotation as R
import pandas as pd
import glob



np.set_printoptions(precision=3, threshold=10000, linewidth=1000, suppress=False)
plt.style.use("plot.style")

def main():

	# -- Figures -- #


	# Load and concatenate datasets
	data_dir = "results/reaching_trajectories"

	datasets = {}
		# -- Plotting -- #

	def plot_mean_std(x: NDArray, ax:Axes, xlabel="Simulation steps", ylabel="Error (m)", title="", ylim=None, clip_std=False, color="tab:blue"):
		
		m = np.mean(x, axis=1)
		std = np.std(x, axis=1)

		low = np.clip(m - std, 0, None) if clip_std else m - std
		ax.fill_between(np.arange(len(x)), low, m + std, alpha=0.5, color=color)
		line, = ax.plot(m, label="Mean", color=color)
		ax.set_title(title)
		ax.set_xlabel(xlabel)
		ax.set_ylabel(ylabel)
		if ylim is not None:
			ax.set_ylim(ylim)

		return line

	lines = []
	os.makedirs("plots_local/reach", exist_ok=True)

	labels = {"eye": "Error (rad)", "hand": "Error (m)"}
	ylims = {"eye": None, "hand": (0, 0.25)}


	for k, name in zip(("eye", "hand"), ("eye_msln", "hand_xpos")):
		fig, ax = plt.subplots(1, 1, figsize=(12 * 0.48 , 12 * 0.48), dpi=100)

		for ctrltype, color in zip(("lax", "strong", "armreach"), ("tab:blue","tab:green","tab:orange")):

			file_pattern = os.path.join(data_dir, f"{name}_err_ctrl{ctrltype}*.csv")
			files = glob.glob(file_pattern)

			if not files:
				raise FileNotFoundError(f"No files matching pattern {file_pattern} found.")

			datasets[k] = pd.concat([pd.read_csv(file) for file in files], axis=1)

			l = plot_mean_std(datasets[k], ax, ylabel=labels[k], ylim=ylims[k], color=color)
			#plot_mean_std(datasets["eye"], ax[1], ylabel="Error (rad)", title="Eye Alignment Error", color=color)

			if k == "eye":
				lines.append(l)

		
		if k == "eye":
			ax.legend(lines, ["Weak", "Medium", "Strong"], loc="upper right")
		fig.savefig(os.path.join("plots_local/reach", f"{name}_id_arm_reach.pdf"))

	#plt.subplots_adjust(hspace=0.5)

	#fig.suptitle(f"Inverse Dynamics Control Error")


	#plt.show()


if __name__ == "__main__":
	main()