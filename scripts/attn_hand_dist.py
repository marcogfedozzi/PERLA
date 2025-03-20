import hydra.core
import hydra.core.global_hydra
import hydra.errors
from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import cv2 as cv

from hydra import compose, initialize
from omegaconf import OmegaConf

from tensordict import TensorDict
from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
import hydra

from scipy.spatial.transform import Rotation as R
import mimoEnv.utils as me_utils

from typing import List, Tuple, Dict
import re

from babybotreprise.utils import get_scene_name
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from matplotlib.colors import TABLEAU_COLORS as COLORS
from itertools import cycle
from omegaconf import DictConfig


import gc

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

def read_dist(scene_name: str):
	file_dir = os.path.dirname(os.path.abspath(__file__))
	scene_path = os.path.join(file_dir, "..",  "data", scene_name)

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
		try:
			cfg = compose(config_name="config")
		except hydra.errors.MissingConfigException as e:
			print(f"No config file found for {scene_name}")
			raise e

	assert os.path.exists(scene_path), f"Directory {scene_path} does not exist"


	#if is_world_coords:
	env = bbr.utils.make_env(cfg)
	env.rollout(100) # stabilize the sim

	batch_size = 10
	buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer)
	buffer.load(scene_path)
	buffer.set_sampler(SamplerWithoutReplacement(shuffle=False))
	buffer._batch_size = batch_size
	
	dists = {k: np.zeros((len(buffer)), dtype=np.float32) for k in ("left_hand", "right_hand")}

	try:
		dominant_eye = cfg.simulation.dominant_eye
	except:
		dominant_eye = "left"

	for i, batch in enumerate(buffer):
		if i == 0:
			batch["eef"][0] = batch["eef"][1] # first element has uninitialized values

		tgt = me_utils.world_pos_to_body(env.data,
								   batch["targets", "head", "xpos"],
								   me_utils.get_body_id(env.model, body_name="mimo_location")
								)

		for k in dists.keys():
			hand_pos = me_utils.body_pos_to_body(env.data,
				batch["eef", k, "xpos"],
				me_utils.get_body_id(env.model, body_name="upper_body"),
				me_utils.get_body_id(env.model, body_name="mimo_location"),
			)

			dists[k][i*batch_size:(i+1)*batch_size] = np.linalg.norm(hand_pos - tgt, axis=-1)


	buffer.empty()
	del buffer

	gc.collect() # Excplicitly call garbage collector to close up memmap'ed files

	return dists

def plot_dist(t_axes: Dict[str, Axes], d_axes: Dict[str, Axes], scene_params: Dict, scene_limit: int | None = None, start: int = 0):
	d = scene_params.copy()
	weights = d.pop("weights")

	for _w in weights:
		scene_names, pattern = get_scene_name(weights=_w, **d)

		dists = {k: [] for k in ("left_hand", "right_hand")}

		for i, scene_name in enumerate(scene_names):
			if scene_limit is not None and i >= scene_limit:
				break
			d = read_dist(scene_name)
			for k in dists.keys():
				dists[k].append(d[k])

		print(f"Number of scenes: {i+1}")

		dists = {k: np.stack(dists[k], axis=0)[:,start:] for k in dists.keys()}
		for k, v in dists.items():
			_mean, _std = np.mean(v, axis=0), np.std(v)

			print(v.shape)

			t_axes[k].fill_between(np.arange(v.shape[-1]), np.clip(_mean-_std, 0, 10), _mean+_std, alpha=0.5)
			t_axes[k].plot(np.arange(v.shape[-1]), _mean)

			# -- Hist -- #

			d_axes[k].hist(v.flatten(), bins=10, density=True, alpha=0.5)

	
	
@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="attn_hand_dist")
def main(cfg: DictConfig):

	fig, axes = plt.subplots(2,2)
	fig.suptitle("Visual Target - Hands Distance")

	#axes[0].set_title("Distance in time")
	#axes[1].set_title("Distance distribution")

	dists = {k: [] for k in ("left_hand", "right_hand")}
	
	t_axes = {k: a for k, a in zip(dists.keys(), axes[0])}
	d_axes = {k: a for k, a in zip(dists.keys(), axes[1])}

	for k, ax in t_axes.items():
		ax.set_title(" ".join(map(lambda s: s.capitalize(), k.split('_'))))
	
	plot_dist(t_axes, d_axes, dict(cfg.scene_params), start=cfg.plot_params.start)

	
	# Add legend to axes[0] and move it outside of the axes limits
	color_legend = [Line2D([0], [0], color=c, lw=4, label=f"w: {_w}") for _w, c in zip(cfg.scene_params.weights, cycle(COLORS))]

	plt.legend(handles=color_legend, loc='center left', bbox_to_anchor=(1.0, 0.5))

	fig.tight_layout()

	sp = cfg.scene_params

	if cfg.save_fig:
		_, save_name = get_scene_name(is_rand=sp.is_rand, seed=sp.seed, weights=None, fp=sp.fp, np=sp.np, jp=sp.jp, sp=sp.sp)

		save_path = os.path.join("plots", "attn_hand_"+save_name+".png")

		plt.savefig(save_path)

	if cfg.show_fig:
		plt.show()
	
	plt.close(fig)

if __name__ == "__main__":
	OmegaConf.register_new_resolver("tuple", lambda *args: tuple(args))
	bbr.utils.register_resolvers()
	main()