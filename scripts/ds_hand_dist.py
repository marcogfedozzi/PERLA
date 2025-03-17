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

from typing import List, Tuple
import re
from babybotreprise.utils import get_scene_name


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

		for k in ("left", "right"):
			p1 = batch["eef", k+"_eye", "xpos"]
			p1_xquat = batch["eef", k+"_eye", "xquat"]
			p1_xmat = R.from_quat(me_utils.quat_wfirst_b(p1_xquat)).as_matrix()
			t = p1_xmat[..., 0]

			p0 = batch["eef", k+"_hand", "xpos"]
			dists[k+"_hand"][i*batch_size:(i+1)*batch_size] = np.ndarray.astype(bbr.reflexes.utils.get_line_distance(p0, p1, t_line=t), np.float32)

	buffer.empty()
	del buffer

	gc.collect() # Excplicitly call garbage collector to close up memmap'ed files

	return dists

"""
def get_scene_name(is_rand: bool = False, 
				   seed:  Tuple[int, int] | List[int] | int | None = None, weights: List | None = None,
				   fp: str | None = None, jp: str | None = None,
				   np: str | None = None, tp: str | None = None,
				   sp: int | None = None):
	
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data")

	prefix = "randscene" if is_rand else "scene"

	outname = prefix

	pattern = f"^{prefix}"
	if seed is None or (isinstance(seed, list)) or (isinstance(seed, tuple) and len(seed) == 2):
		pattern += "_s\d+"
	elif isinstance(seed, int):
		pattern += f"_s{seed}"
	else:
		raise NotImplementedError("Seed can only be a single int or a list of two ints specifying a range")

	if not is_rand:
		if weights is not None:
			wp = "_".join(map(lambda x: str(x).replace('.', ''), weights))
			outname += "_w" + wp
		else:
			wp =  "_".join(['\d+' for _ in range(5)])

		pattern += "_w" +  wp

		for param, name in zip([fp, jp, np, tp], ["fp", "jp", "np", "tp"]):
			if param is not None:
				outname += f"_{name}" + param
			else:
				param = '\w'
			pattern += f"_{name}" + param

		if sp is not None:
			outname += f"_sp" + str(sp).replace('.', '')
			pattern += f"_sp" + str(sp).replace('.', '')
		else:
			sp = '\d+'
			pattern += f"_sp" + sp

	pattern += "$"

	def _filt(x):
		flag = True
		flag &= os.path.isdir(os.path.join(dirpath, x))
		flag &= re.match(pattern, x) is not None

		if seed is not None and (isinstance(seed, list) or (isinstance(seed, tuple) and len(seed) == 2)):
			_s = re.search(r"_s(\d+)_", x)
			if _s is None:
				flag = False
			else:
				seed_number = int(re.search(r"_s(\d+)_", x).group(1))
				if isinstance(seed, tuple):
					flag &= seed[0] <= seed_number <= seed[1]
				elif isinstance(seed, list):
					flag &= seed_number in seed

		return flag

	return sorted(filter(_filt, os.listdir(dirpath))), outname
"""

def make_graph(scene_names: List[str], scene_limit: int | None = None, save_name: str | None = None, show_fig: bool = True):

	fig, axes= plt.subplots(2, 2)
	axes = axes.flatten()
	axes[0].set_title("Distances per seed")
	axes[2].set_title("Mean and std across seeds")
	axes[3].set_title("Distances distribution")
	
	for ax_ in axes[:3]:
		ax_.set_ylim(0, 0.5)
	axes[3].set_xlim(0.0, 0.5)

	dists = {k: [] for k in ("left_hand", "right_hand")}

	skip = 0

	for i, scene_name in enumerate(scene_names):
		if scene_limit is not None and i >= scene_limit:
			break
		d = read_dist(scene_name)
		axes[0].plot(d["left_hand"], label=scene_name.split("_")[1][1:])
		for k in dists.keys():
			dists[k].append(d[k])

	print(f"Number of scenes: {i+1}")

	dists = {k: np.stack(dists[k], axis=0)[:,skip:] for k in dists.keys()}
	for k, v in dists.items():
		_mean, _std = np.mean(v, axis=0), np.std(v)

		axes[2].fill_between(np.arange(len(v[0])), np.clip(_mean-_std, 0, 1), _mean+_std, alpha=0.5)
		axes[2].plot(np.arange(len(v[0])), _mean)

		# -- Hist -- #

		axes[3].hist(v.flatten(), bins=10, density=True, alpha=0.5, label=k)

	
	# Add legend to axes[0] and move it outside of the axes limits
	axes[0].legend(loc=(1.2, 0.0), title="Seed")
	axes[3].legend(loc=(0.5, 1.5), title="Hand")


	axes[1].set_axis_off()

	plt.subplots_adjust(hspace=0.5)

	#fig.tight_layout()

	if save_name is not None:
		plt.savefig(save_name)

	if show_fig:
		plt.show()
	
	plt.close(fig)

if __name__ == "__main__":

	weights = [
		[1, 0, 0, 0, 0],
		[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
		[0.8, 0.05, 0.1, 0.05, 0]
	]

	field_params = ["l", "s"]
	noise_params = ["d", "c"]
	scheduler_periods = [0.25, 1]

	for _w in weights:
		for _fp in field_params:
			for _np in noise_params:
				for _sp in scheduler_periods:
					scene_names, pattern = get_scene_name(is_rand=False, seed=(42,47), weights=_w, fp=_fp, np=_np, jp='d', sp=_sp)
				
					save_name = os.path.join("plots", pattern+".png")

					make_graph(scene_names, save_name=save_name, show_fig=False)

					print(f"Saved {save_name}")