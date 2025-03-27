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

from babybotreprise.utils import get_scene_name
import logging
import pickle
from dataclasses import dataclass
from typing import List, Optional,Dict
from dataclasses import asdict

import gc
import pandas as pd
from copy import deepcopy

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

plt.rcParams["font.family"] = "STIXGeneral"
#plt.rcParams["font.weight"] = "bold"
plt.rcParams["font.size"] = "20"

figtitlesize = 26
axistitlesize = 24
ticklabelsize = 20
axislabelsize = 22

@dataclass
class SceneParams:
	seed: Optional[List[int]] = None
	weights: Optional[List[float]] = None
	field_params: Optional[str] = None
	noise_params: Optional[str] = None
	scheduler_period: Optional[float] = None
	toys_path: Optional[str] = None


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
	try:
		buffer.load(scene_path)
	except Exception as e:
		logging.warning(f"Error loading file {scene_path}: {e}")
		return None

	buffer.set_sampler(SamplerWithoutReplacement(shuffle=False))
	buffer._batch_size = batch_size
	
	dists = {k: np.zeros((len(buffer)), dtype=np.float32) for k in ("left_hand", "right_hand")}

	for i, batch in enumerate(buffer):
		if i == 0:
			batch["eef"][0] = batch["eef"][1] # first element has uninitialized values

		for k in ("left", "right"):
			p1 = batch["eef", k+"_eye", "xpos"]
			p1_xquat = batch["eef", k+"_eye", "xquat"]
			try:
				p1_xmat = R.from_quat(me_utils.quat_wfirst_b(p1_xquat)).as_matrix()
				t = p1_xmat[..., 0]
			except ValueError:
				logging.warning(f"Invalid quaternion for {k}_eye in scene {scene_name} at index {i}. Using previous value for t")
				
			p0 = batch["eef", k+"_hand", "xpos"]
			dists[k+"_hand"][i*batch_size:(i+1)*batch_size] = np.ndarray.astype(bbr.reflexes.utils.get_line_distance(p0, p1, t_line=t), np.float32)

	buffer.empty()
	del buffer

	gc.collect() # Excplicitly call garbage collector to close up memmap'ed files

	return dists

def make_graph(scene_params: SceneParams, scene_limit: int | None = None, plotpath: str | None = None, show_fig: bool = True):
	timestep = 5e-3

	scene_names, pattern = get_scene_name(is_rand=False, **asdict(scene_params))

	save_name = os.path.join(plotpath, pattern+".png")


	fig, axes= plt.subplots(1, 2, figsize=(16, 6), dpi=300)

	fig.suptitle("Distance between hand and optical axis", fontsize=figtitlesize)
	axes = axes.flatten()
	axes[0].set_title("Mean distance", fontsize=axistitlesize)
	axes[1].set_title("Distance distribution", fontsize=axistitlesize)

	axes[0].set_xlabel("Time (s)", fontsize=axislabelsize)
	axes[0].set_ylabel("Distance (m)", fontsize=axislabelsize)
	axes[1].set_xlabel("Distance (m)", fontsize=axislabelsize)
	axes[1].set_ylabel("Distribution", fontsize=axislabelsize)
	
	axes[0].set_ylim(0, 0.5)
	axes[1].set_xlim(0.0, 0.5)

	dists = {k: [] for k in ("left_hand", "right_hand")}

	skip = 0

	for i, scene_name in enumerate(scene_names):
		if scene_limit is not None and i >= scene_limit:
			break
		d = read_dist(scene_name)
		if d is None:
			continue

		#axes[0].plot(d["left_hand"], label=scene_name.split("_")[1][1:])
		for k in dists.keys():
			dists[k].append(d[k])

	print(f"Number of scenes: {i+1}")

	dists = {k: np.stack(dists[k], axis=0)[:,skip:] for k in dists.keys()}

	tot_v = []

	for k, v in dists.items():
		_mean, _std = np.mean(v, axis=0), np.std(v)

		axes[0].fill_between(np.arange(len(v[0])) , np.clip(_mean-_std, 0, 1), _mean+_std, alpha=0.5)
		axes[0].plot(np.arange(len(v[0])) , _mean)

		# -- Hist -- #

		axes[1].hist(v.flatten(), bins=10, density=True, alpha=0.5, label=k)

		tot_v.append(v)

	tot_v = np.concatenate(tot_v, axis=0)
	tot_mean, tot_std = np.mean(tot_v, axis=0), np.std(tot_v)

	axes[1].legend(loc="upper right", title="Hand")

	axes[0].set_xticks([0, len(v[0]) // 2, len(v[0]) - 1], [0, 30, 60])
	axes[0].set_yticks([0, 0.25, 0.5], [0, 0.25, 0.5])

	#axes[1].set_axis_off()

	#plt.subplots_adjust(hspace=0.5)

	fig.tight_layout()

	if save_name is not None:
		plt.savefig(save_name)

	if show_fig:
		plt.show()
	
	plt.close(fig)

	return tot_mean, tot_std

def compute_mean_std(scene_params: SceneParams, scene_limit: int | None = None, plotpath: str | None = None) -> Dict[str, np.ndarray]:
	dists = {k: [] for k in ("left_hand", "right_hand")}
	for k in dists:
		dists[k] = np.zeros((len(scene_params.seed), 2), dtype=np.float32)

	skip = 0

	for i, seed in enumerate(scene_params.seed):

		_sparams = deepcopy(scene_params)
		_sparams.seed = seed

		scene_name, _ = get_scene_name(is_rand=False, **asdict(_sparams))

		assert len(scene_name) == 1, f"More than one scene found for seed {seed}: {scene_name}"
		scene_name = scene_name[0]

		if scene_limit is not None and i >= scene_limit:
			break

		d = read_dist(scene_name)
		if d is None:
			logging.warning(f"Error reading scene {scene_name}")
			continue

		for k in dists.keys():

			dists[k][i, 0] = np.mean(d[k])
			dists[k][i, 1] = np.std(d[k])



	return dists

def main():

	weights = [
		[1, 0, 0, 0, 0],
		[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
		[0.8, 0.05, 0.1, 0.05, 0]
	]

	field_params = ["l", "s"]
	noise_params = ["d", "c"]
	toy_params	 = ["e", "n"]
	scheduler_periods = [0.25,] #[0.25, 1]

	plotpath = os.path.join(os.getcwd(), "plots_local", "fr_dist")
	os.makedirs(plotpath, exist_ok=True)

	scene_params = SceneParams()

	dist_dict = []

	scene_params.seed = range(42, 52)

	from tqdm import tqdm
	with tqdm(total=len(weights) * len(field_params) * len(noise_params) * len(scheduler_periods) * len(toy_params), desc="Iterating Scenes") as pbar:
		for _w in weights:
			for _fp in field_params:
				for _np in noise_params:
					for _sp in scheduler_periods:
						for _tp in toy_params:
						
							scene_params.weights = _w
							scene_params.field_params = _fp
							scene_params.noise_params = _np
							scene_params.scheduler_period = _sp
							scene_params.toys_path = _tp

							#_mean, _std = make_graph(scene_params, plotpath, show_fig=False)

							mean_std_by_hand = compute_mean_std(scene_params, scene_limit=1, plotpath=plotpath)

							for hand in mean_std_by_hand.keys():

								for s, seed in enumerate(scene_params.seed):

									dist_dict.append({
										"hand": hand,
										"seed": seed,
										"mean_distance": mean_std_by_hand[hand][s, 0],
										"std_distance":  mean_std_by_hand[hand][s, 1],
										"weights": _w,
										"field_params": _fp,
										"noise_params": _np,
										"scheduler_periods": _sp,
										"toys_path": _tp,
									})
							pbar.update(1)
		
	# Save the distances to a file using pickle

	dist_df = pd.DataFrame(dist_dict)
	dist_df = dist_df.sort_values(by=["weights", "field_params", "noise_params", "scheduler_periods", "toys_path", "hand", "seed"])
	
	respath = os.path.join(os.getcwd(), "results")

	csv_path = os.path.join(respath, "distances.csv")
	dist_df.to_csv(csv_path, index=False)
	print(f"Data saved to {csv_path}")

if __name__ == "__main__":
	main()