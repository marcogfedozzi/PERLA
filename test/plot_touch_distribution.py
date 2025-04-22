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
from omegaconf import OmegaConf, DictConfig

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
from itertools import product
from copy  import deepcopy

import seaborn as sns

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

def get_cfg(scene_name: str) -> DictConfig:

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

	return cfg, scene_path

def read_buffer(scene_name: str, is_rand: bool = False):

	cfg, scene_path = get_cfg(scene_name)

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

def get_touches(scene_params: SceneParams) -> Tuple[NDArray, NDArray]:

	touch_tot = []

	for i, seed in enumerate(scene_params.seed):

		_sparams = deepcopy(scene_params)
		_sparams.seed = seed

		scene_name, scene_pattern = get_scene_name(**asdict(_sparams))

		assert len(scene_name) == 1, f"More than one scene found for seed {seed}: {scene_name}"
		scene_name = scene_name[0]
		
		buffer = read_buffer(scene_name, scene_params.is_rand)

		touch = []

		for i, batch in enumerate(buffer):
			print(batch["touch"].cpu().numpy().shape)
			touch.append(batch["touch"].cpu().numpy())


		touch = np.stack(touch, axis=0)
		touch_tot.append(touch)
	
	touch_tot = np.stack(touch_tot, axis=0)

	return touch_tot

def get_env(scene_params: SceneParams) -> MIMoCustomEnv:
	scene_name, scene_pattern = get_scene_name(**asdict(scene_params))

	assert len(scene_name) == 1, f"More than one scene found for seed {scene_params.seed}: {scene_name}"
	scene_name = scene_name[0]

	cfg, scene_path = get_cfg(scene_name)

	env: bbr.envs.MIMoToysEnv = bbr.utils.make_env(cfg)

	return env

def split_touch_obs(touch: NDArray, env: MIMoCustomEnv) -> Dict[str, NDArray]:
	"""Split the touch observation into a dictionary of body parts and their corresponding touch sensors."""
	
	touch_dict = env.touch.get_empty_sensor_dict(env.touch.touch_size)

	tot_l = 0

	for body_id, sensors in touch_dict.items():
		print(f"Body ID: {body_id}:{env.model.body(body_id).name}, Sensor readings: {sensors.shape}")
		tot_l += sensors.shape[0]

	print(tot_l)
	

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
			#"rand": [0, 1, 0, 0, 0],
			"rand_dsjnt": [0, 0, 1, 0, 0],
			#"mixed": [0.8, 0.05, 0.1, 0.05, 0]
		}

		field_params = ["l"] #, "s"]
		noise_params = ["d"] #, "c"]
		toy_params	 = ["e",]
		frame_skip	 = [10,]
		scheduler_periods = [0.25] #,1,5,10] #[0.25, 1]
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
	scene_params.seed = range(0,1) #range(42, 48)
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
		len(frame_skip)
	)

	# Fill the DataFrame
	row_idx = 0

	touch = []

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
			
			# get touch

			touch.append(get_touches(scene_params))

			
			
			# add touch to global array

			pbar.update(len(scene_params.seed))

	sp = deepcopy(scene_params)
	sp.seed = 0
	env = get_env(sp)
	split_touch_obs(touch, env)

	return
	
	touch = np.concatenate(touch, axis=0) # [N, T, 3, S]
	# N: num of scenes
	# T: num of timesteps
	# 3: x, y, z
	# S: num of sensors

	fig, axes = plt.subplots(3, 2, figsize=(10, 10))

	_mean = np.mean(touch, axis=(0,-1))
	_std = np.std(touch, axis=(0,-1))
	for i, ax in enumerate(axes):

		data  = touch[:, :, i].reshape(-1, touch.shape[-1])
		print(data.shape)

		sns.boxplot(data, ax=ax[0], color="tab:blue", showbox=False, 
    				flierprops={"marker": ","})
		

		m = _mean[:,i]
		s = _std[:,i]
		ax[1].fill_between(touch.shape[-1], m - s, m + s, alpha=0.5, color="tab:blue")
		line, = ax[1].plot(m, label="Mean", color="tab:blue")

	plt.show()


	# TODO: init env
	# get the touch sensors for each body part (in a list)
	# fore ach body, plot the evolution in time of the magnitude of each sensor in the body

	# touch.get_empty_sensor_dict() # return a dict with body_id as key, zeros x len(sensors[body_id]) as value


if __name__ == "__main__":
	from babybotreprise.utils import register_resolvers

	register_resolvers()
	main()