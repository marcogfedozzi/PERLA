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

import gc
import pandas as pd
from copy import deepcopy
from itertools import product

import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import entropy
from collections import defaultdict

from numpy.typing import NDArray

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

	batch_size = 1
	buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer)
	try:
		buffer.load(scene_path)
	except Exception as e:
		logging.warning(f"Error loading file {scene_path}: {e}")
		return None

	buffer.set_sampler(SamplerWithoutReplacement(shuffle=False))
	buffer._batch_size = batch_size

	return buffer

def image_analysis(scene_params: SceneParams) -> Dict[str, np.ndarray]:

	results = defaultdict(lambda : [None,] * len(scene_params.seed))

	for i, seed in enumerate(scene_params.seed):

		_sparams = deepcopy(scene_params)
		_sparams.seed = seed

		scene_name, _ = get_scene_name(**asdict(_sparams))


		results["contrast"][i] = []			
		results["dissimilarity"][i] = []
		results["homogeneity"][i] = []
		results["energy"][i] = []
		results["entropy"][i] = []

		assert len(scene_name) == 1, f"More than one scene found for seed {seed}: {scene_name}"
		scene_name = scene_name[0]

		buffer = read_buffer(scene_name, _sparams.is_rand)

		for j, batch in enumerate(buffer):
			for eye in ("left", "right"):
				for image in batch["eye_" + eye]:
					image = image.numpy()

					glcm_features = compute_glcm_features(image, [5])
					results["entropy"][i].append(compute_image_entropy(image))
					#results["color_hist_entropy"].append(compute_color_histogram_entropy(image))
				
					for key, value in glcm_features.items():
						results[key][i].append(value)

		for k in results.keys():
			results[k][i] = np.array(results[k][i])
		

	for k in results.keys():
		results[k] = np.concatenate(results[k], axis=0)
		#results[k] = np.mean(results[k], axis=0)
	
	buffer.empty()
	del buffer

	gc.collect() # Excplicitly call garbage collector to close up memmap'ed files

	return results


def compute_glcm_features(image, distances=[1], angles=[0]):
	"""
	Compute GLCM texture features: Contrast, Dissimilarity, Homogeneity, Energy.
	"""
	gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)  # Convert to grayscale
	glcm = graycomatrix(gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
	
	features = {
		"contrast": graycoprops(glcm, 'contrast')[0, 0],
		"dissimilarity": graycoprops(glcm, 'dissimilarity')[0, 0],
		"homogeneity": graycoprops(glcm, 'homogeneity')[0, 0],
		"energy": graycoprops(glcm, 'energy')[0, 0]
	}
	return features

def compute_image_entropy(image):
	"""
	Compute entropy based on grayscale intensity distribution.
	"""
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
	hist /= hist.sum()  # Normalize to get probabilities
	return entropy(hist, base=2)  # Shannon entropy

def compute_color_histogram_entropy(image):
	"""
	Compute entropy for each color channel and return the mean.
	"""
	entropies = []
	for i in range(3):  # R, G, B channels
		hist = cv2.calcHist([image], [i], None, [256], [0, 256]).flatten()
		hist /= hist.sum()  # Normalize
		entropies.append(entropy(hist, base=2))  # Shannon entropy
	return np.mean(entropies)



def plot_distributions(results: Dict[str, NDArray], dataset_name_list):
	"""
	Plot histograms for computed metrics.
	"""
	metrics = ["entropy", "contrast", "dissimilarity", "homogeneity", "energy"]

	fig = plt.figure(figsize=(18, 10))
	for i, metric in enumerate(metrics, 1):
		ax = fig.add_subplot(2, 3, i)

		_m = np.min(results[metric])
		_M = np.max(results[metric])
		res = (results[metric] - _m) / (_M - _m)

		for j, name in enumerate(dataset_name_list):
			sns.histplot(res[j].squeeze(), label=name, binrange=(0, 1), bins=50, kde=True, alpha=0.5, ax=ax)

		ax.set_title(metric)
	
	ax.legend(dataset_name_list, bbox_to_anchor=(1,1))
	
	plt.show()

def main():

	is_rand = False

	if is_rand:
		max_ctrl = [1,]
		field_params = [None,]
		noise_params = [None,]
		toy_params	 = ["c",]
		scheduler_periods = [None,]
		frame_skip	 = [4,]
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

		field_params = ["l",] # "s"]
		noise_params = ["d",] # "c"]
		toy_params	 = ["c",] # "n"]
		frame_skip	 = [4,]
		scheduler_periods = [0.25,] #[0.25, 1]
		max_ctrl = [None,]
		# Pre-allocate the DataFrame
		columns = [
			"hand", "seed", "mean_distance", "std_distance",
			"weights", "field_params", "noise_params", "frame_skip",
			"scheduler_periods", "toys_path", "mean_distance", "std_distance",
			"mean_tgt_hand_distance", "std_tgt_hand_distance", "mean_tgt_head_distance",
			"std_tgt_head_distance", "hand_xpos"
		]

	plotpath = os.path.join(os.getcwd(), "plots_local", "fr_dist")
	os.makedirs(plotpath, exist_ok=True)

	scene_params = SceneParams()
	scene_params.seed = range(13,16)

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


	results = {}


	scene_names = []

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

			_, scene_name = get_scene_name(**asdict(scene_params))
			
			out = image_analysis(scene_params)

			if results == {}:
				for k in out:
					results[k] = [out[k],]

			else:
				for k in results:
					results[k].append(out[k])
			scene_names.append(scene_name)

			pbar.update(len(scene_params.seed) * 2)
	for k in results:
		results[k] = np.stack(results[k], axis=0)

	plot_distributions(results, scene_names)

if __name__ == "__main__":
	from babybotreprise.utils import register_resolvers

	register_resolvers()
	main()