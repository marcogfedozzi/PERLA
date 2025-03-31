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
	try:
		buffer.load(scene_path)
	except Exception as e:
		logging.warning(f"Error loading file {scene_path}: {e}")
		return None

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
		if d is None:
			continue

		axes[0].plot(d["left_hand"], label=scene_name.split("_")[1][1:])
		for k in dists.keys():
			dists[k].append(d[k])

	print(f"Number of scenes: {i+1}")

	#for i, dist in dists.items():
	#	print(i, len(dist))
	#	for d in dist:
	#		print(d.shape)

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
	toy_params	 = ["e", "n"]
	scheduler_periods = [0.25,] #[0.25, 1]

	plotpath = os.path.join(os.getcwd(), "plots", "fr_dist")
	os.makedirs(plotpath, exist_ok=True)

	scene_params = SceneParams()
	scene_params.seed = range(42, 48)

	# Calculate the total number of rows
	total_rows = (
		len(weights_dict) *
		len(field_params) *
		len(noise_params) *
		len(scheduler_periods) *
		len(toy_params) *
		len(scene_params.seed) *
		len(max_ctrl) *
		2  # For "left_hand" and "right_hand"
	)

	dist_df = pd.DataFrame(index=range(total_rows), columns=columns)

	# Fill the DataFrame
	row_idx = 0
	with tqdm(total=total_rows, desc="Iterating Scenes") as pbar:
		for wname, _fp, _np, _sp, _tp, _mc in product(weights_dict.keys(), field_params, noise_params, scheduler_periods, toy_params, max_ctrl):
			
			_w = weights_dict[wname]
			
			scene_params.is_rand = is_rand
			scene_params.weights = _w
			scene_params.field_params = _fp
			scene_params.noise_params = _np
			scene_params.scheduler_period = _sp
			scene_params.toys_path = _tp
			scene_params.max_ctrl = _mc

			mean_std_by_hand = get_trajectory(scene_params, scene_limit=None, plotpath=plotpath, step=10)

			for hand in mean_std_by_hand.keys():
				for s, seed in enumerate(scene_params.seed):
					if not is_rand:
						dist_df.loc[row_idx] = {
							"hand": hand,
							"seed": seed,
							"mean_distance": mean_std_by_hand[hand][s, 0],
							"std_distance": mean_std_by_hand[hand][s, 1],
							"weights": wname,
							"field_params": _fp,
							"noise_params": _np,
							"scheduler_periods": _sp,
							"toys_path": _tp,
						}
					else:
						dist_df.loc[row_idx] = {
							"hand": hand,
							"seed": seed,
							"mean_distance": mean_std_by_hand[hand][s, 0],
							"std_distance": mean_std_by_hand[hand][s, 1],
							"max_ctrl": _mc,
							"toys_path": _tp,
						}
					row_idx += 1
			pbar.update(len(scene_params.seed) * 2)

	# Save the DataFrame to a CSV file
	respath = os.path.join(os.getcwd(), "results")
	csv_path = os.path.join(respath, f"distances{'_rand' if is_rand else ''}_traj.csv")
	dist_df.to_csv(csv_path, index=False)
	print(f"Data saved to {csv_path}")

if __name__ == "__main__":
	main()