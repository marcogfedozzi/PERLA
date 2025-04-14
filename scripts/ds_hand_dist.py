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
from tqdm import tqdm
from dataclasses import dataclass
from typing import List, Optional,Dict
from dataclasses import asdict
from numpy.typing import NDArray

import gc
import pandas as pd
from copy import deepcopy
from itertools import product

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

plt.rcParams["font.family"] = "STIXGeneral"
#plt.rcParams["font.weight"] = "bold"
plt.rcParams["font.size"] = "20"
plt.rcParams.update({
	"figure.titlesize": 26,
	"axes.titlesize": 24,
	"axes.labelsize": 22,
	"xtick.labelsize": 20,
	"ytick.labelsize": 20
})

@dataclass
class SceneParams:
	is_rand: bool = False
	prefix: str = "scene"
	seed: Optional[List[int]] = None
	weights: Optional[List[float]] = None
	field_params: Optional[str] = None
	noise_params: Optional[str] = None
	scheduler_period: Optional[float] = None
	toys_path: Optional[str] = None
	frame_skip: Optional[int] = None
	max_ctrl: Optional[float] = None

def read_buffer(scene_name: str, is_rand: bool = False):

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

	batch_size = 3
	buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer)
	try:
		buffer.load(scene_path)
	except Exception as e:
		logging.warning(f"Error loading file {scene_path}: {e}")
		return None

	buffer.set_sampler(SamplerWithoutReplacement(shuffle=False))
	buffer._batch_size = batch_size

	return buffer

def cleanup_quat(quat: torch.Tensor) -> NDArray:

	quat = quat.numpy()

	zero_indexes = np.where(np.sum(quat, axis=1) == 0)[0]

	for i in zero_indexes:
		if i > 0 and not i-1 in zero_indexes:
			quat[i] = quat[i - 1]
		elif i < len(quat) - 1 and not i+1 in zero_indexes:
			quat[i] = quat[i + 1]
		else:
			quat[i] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
	return quat

	# quat[np.isclose(quat, np.zeros(4))] = 1.0

def read_dist(scene_name: str, is_rand: bool = False):
	buffer = read_buffer(scene_name, is_rand)
	batch_size = buffer._batch_size
	
	dists = {k: np.zeros((len(buffer)), dtype=np.float32) for k in ("left_hand", "right_hand")}
	tgt_hand_dists = {k: np.zeros((len(buffer)), dtype=np.float32) for k in ("left_hand", "right_hand")}
	tgt_head_dists = {k: np.zeros((len(buffer)), dtype=np.float32) for k in ("left_hand", "right_hand")}
	eef_hand_dists = {k: np.zeros((len(buffer)), dtype=np.float32) for k in ("left_hand", "right_hand")}


	t = np.asarray([1, 0, 0], dtype=np.float32)

	for i, batch in enumerate(buffer):
		if i == 0:
			batch["eef"][0] = batch["eef"][1] # first element has uninitialized values

		for k in ("left", "right"):
			p1 = batch["eef", k+"_eye", "xpos"]
			p1_xquat = batch["eef", k+"_eye", "xquat"]

			p1_xquat = cleanup_quat(p1_xquat)

			try:
				p1_xmat = R.from_quat(me_utils.quat_wfirst_b(p1_xquat)).as_matrix()
				t = p1_xmat[..., 0]
			except ValueError:
				logging.warning(f"Invalid quaternion {p1_xquat} for {k}_eye in scene {scene_name} at index {i}. Using previous value for t")
				
			p0 = batch["eef", k+"_hand", "xpos"]
			dists[k+"_hand"][i*batch_size:(i+1)*batch_size] = np.ndarray.astype(bbr.reflexes.utils.get_line_distance(p0, p1, t_line=t), np.float32)
			eef_hand_dists[k+"_hand"][i*batch_size:(i+1)*batch_size] = np.linalg.norm(batch["eef", k+"_hand", "xpos"])

			if not is_rand:
				tgt_hand_dists[k+"_hand"][i*batch_size:(i+1)*batch_size] = np.linalg.norm(batch["targets", "head", "xpos"] - batch["eef", k+"_hand", "xpos"])
				tgt_head_dists[k+"_hand"][i*batch_size:(i+1)*batch_size] = np.linalg.norm(batch["targets", "head", "xpos"] - batch["eef", "head", "xpos"])


	buffer.empty()
	del buffer

	gc.collect() # Excplicitly call garbage collector to close up memmap'ed files

	return dists, tgt_hand_dists, tgt_head_dists, eef_hand_dists

def make_graph(scene_params: SceneParams, scene_limit: int | None = None, plotpath: str | None = None, show_fig: bool = True):
	timestep = 5e-3

	scene_names, pattern = get_scene_name(is_rand=False, **asdict(scene_params))

	save_name = os.path.join(plotpath, pattern+".png")


	fig, axes= plt.subplots(1, 2, figsize=(16, 6), dpi=300)

	fig.suptitle("Distance between hand and optical axis")
	axes = axes.flatten()
	axes[0].set_title("Mean distance")
	axes[1].set_title("Distance distribution")

	axes[0].set_xlabel("Time (s)")
	axes[0].set_ylabel("Distance (m)")
	axes[1].set_xlabel("Distance (m)")
	axes[1].set_ylabel("Distribution")
	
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

def get_mean_std(scene_params: SceneParams, scene_limit: int | None = None, plotpath: str | None = None, step: int =1) -> Dict[str, np.ndarray]:
	
	dists = []

	for i, seed in enumerate(scene_params.seed):

		_sparams = deepcopy(scene_params)
		_sparams.seed = seed

		scene_name, scene_pattern = get_scene_name(**asdict(_sparams))

		assert len(scene_name) == 1, f"More than one scene found for seed {seed}: {scene_name}"
		scene_name = scene_name[0]

		if scene_limit is not None and i >= scene_limit:
			print("Scene limit reached")
			break

		d, tgt_hand_d, tgt_head_d, eef_xpos = read_dist(scene_name, _sparams.is_rand)
		if d is None:
			logging.warning(f"Error reading scene {scene_name}")
			continue
		
		_data = {k: {} for k in ("left_hand", "right_hand")}
		for k in _data.keys():
			_data[k]["mean_distance"] = d[k].mean()
			_data[k]["std_distance"] = d[k].std()
			_data[k]["mean_hand_orig_distance"] = eef_xpos[k].mean()
			_data[k]["std_hand_orig_distance"] = eef_xpos[k].std()
			if not _sparams.is_rand:
				_data[k]["mean_tgt_hand_distance"] = tgt_hand_d[k].mean()
				_data[k]["std_tgt_hand_distance"] = tgt_hand_d[k].std()
				_data[k]["mean_tgt_head_distance"] = tgt_head_d[k].mean()
				_data[k]["std_tgt_head_distance"] = tgt_head_d[k].std()
		
		dists.append(_data)
		#	dists[k][i, 0] = np.mean(d[k])
		#	dists[k][i, 1] = np.std(d[k])

	return dists


def main():

	is_rand = False

	if is_rand:
		max_ctrl = [1,]
		field_params = [None,]
		noise_params = [None,]
		toy_params	 = ["c",]
		scheduler_periods = [None,]
		frame_skip	 = [10,]
		weights_dict = {"": None}

		columns = [
			"hand", "seed", "mean_distance", "std_distance",
			"max_ctrl", "toys_path", "mean_distance", "std_distance", "frame_skip",
			"hand_xpos"
		]

	else:

		weights_dict = {
			"attn": [1, 0, 0, 0, 0],
			"rand": [0, 1, 0, 0, 0],
			"rand_dsjnt": [0, 0, 1, 0, 0],
			#"mixed": [0.8, 0.05, 0.1, 0.05, 0]
		}

		field_params = ["l", "s"]
		noise_params = ["d", "c"]
		toy_params	 = ["e",]
		frame_skip	 = [10,]
		scheduler_periods = [0.25,1,5,10] #[0.25, 1]
		max_ctrl = [None,]
		# Pre-allocate the DataFrame
		columns = [
			"hand", "seed", "mean_distance", "std_distance",
			"weights", "field_params", "noise_params", "frame_skip",
			"scheduler_periods", "toys_path", "mean_distance", "std_distance",
			"mean_tgt_hand_distance", "std_tgt_hand_distance", "mean_tgt_head_distance",
			"std_tgt_head_distance", "mean_hand_orig_distance", "std_hand_orig_distance"
		]

	plotpath = os.path.join(os.getcwd(), "plots_local", "fr_dist")
	os.makedirs(plotpath, exist_ok=True)

	scene_params = SceneParams()
	scene_params.seed = range(0,6) #range(42, 48)
	scene_params.prefix = "scenelpc"

	# Calculate the total number of rows
	total_rows = (
		len(weights_dict) *
		len(field_params) *
		len(noise_params) *
		len(scheduler_periods) *
		len(toy_params) *
		len(scene_params.seed) *
		len(max_ctrl) *
		len(frame_skip) *
		2  # For "left_hand" and "right_hand"
	)

	dist_df = pd.DataFrame(index=range(total_rows), columns=columns)

	# Fill the DataFrame
	row_idx = 0
	with tqdm(total=total_rows, desc="Iterating Scenes") as pbar:
		for wname, _fp, _np, _sp, _tp, _fs, _mc in product(weights_dict.keys(), field_params, noise_params, scheduler_periods, toy_params, frame_skip, max_ctrl):
			
			_w = weights_dict[wname]
			
			scene_params.is_rand = is_rand
			scene_params.weights = _w
			scene_params.field_params = _fp
			scene_params.noise_params = _np
			scene_params.scheduler_period = _sp
			scene_params.toys_path = _tp
			scene_params.frame_skip = _fs
			scene_params.max_ctrl = _mc

			dists = get_mean_std(scene_params, scene_limit=None, plotpath=plotpath, step=10)

			for hand in ("left_hand", "right_hand"):
				for s, seed in enumerate(scene_params.seed):
					if not is_rand:
						d = {
							"hand": hand,
							"seed": seed,
							"weights": wname,
							"field_params": _fp,
							"noise_params": _np,
							"scheduler_periods": _sp,
							"toys_path": _tp,
							"frame_skip": _fs
						}
					else:
						d = {
							"hand": hand,
							"seed": seed,
							"max_ctrl": _mc,
							"toys_path": _tp,
							"frame_skip": _fs
						}

					d.update(dists[s][hand])
					
					dist_df.loc[row_idx] = d
					row_idx += 1
			pbar.update(len(scene_params.seed) * 2)

	# Save the DataFrame to a CSV file
	respath = os.path.join(os.getcwd(), "results")
	os.makedirs(respath, exist_ok=True)
	csv_path = os.path.join(respath, f"distances_{scene_params.prefix}_traj_fs.csv")
	dist_df.to_csv(csv_path, index=False)
	print(f"Data saved to {csv_path}")

if __name__ == "__main__":
	from babybotreprise.utils import register_resolvers

	register_resolvers()
	main()