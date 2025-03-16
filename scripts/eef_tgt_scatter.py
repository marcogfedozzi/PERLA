import gymnasium as gym

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from hydra import compose, initialize
from omegaconf import OmegaConf
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY

from torch.utils.data import DataLoader

from tensordict import TensorDict

from scipy.spatial.transform import Rotation as R
import mimoEnv.utils as me_utils
from matplotlib.colors import TABLEAU_COLORS as COLORS
import hydra
from tqdm import tqdm
from itertools import cycle

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement

from utils import get_scene_name

from math import floor
from matplotlib.lines import Line2D
from matplotlib.axes import Axes
import mimoEnv.utils as me_utils
from math import ceil
import random
import gc

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions


def read_points(scene_name: str, pos_type: str, is_world_coords: bool = True, step=1) -> np.ndarray:
	file_dir = os.path.dirname(os.path.abspath(__file__))
	scene_path = os.path.join(file_dir, "..",  "data", scene_name)

	with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
		cfg = compose(config_name="config")

	assert os.path.exists(scene_path), f"Directory {scene_path} does not exist"

	batch_size = step
	buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer)
	buffer.load(scene_path)
	buffer.set_sampler(SamplerWithoutReplacement(shuffle=False))
	buffer._batch_size = batch_size
	
	aux_data = torch.load(os.path.join(scene_path, "aux_data.pt"))

	room_size = aux_data["room_size"]

	points = {k: np.zeros((ceil(len(buffer)/step), 3), dtype=np.float32) for k in ("head", "left_hand", "right_hand")}

	# ignore first batch
	# this allows to have a more stable starting env
	# and avoid the first observation, when the data of the
	# eefs is not yet available

	if is_world_coords:
		env = bbr.utils.make_env(cfg)

	for i, batch in enumerate(buffer):
		if i == 0:
			batch[pos_type][0] = batch[pos_type][1] # first element has uninitialized values

		for k in points.keys():
			xpos = batch["eef", k, "xpos"].numpy()
			if is_world_coords:
				xpos = me_utils.world_pos_to_body(env.data, xpos, me_utils.get_body_id(env.model, body_name="upper_body"))
			
			points[k][i] = xpos[random.randint(0, step-1)]


	gc.collect()

	return points, room_size

def read_target(scene_name: str, step: int = 1):
	return read_points(scene_name, "targets", is_world_coords=True, step=step)

def read_eef(scene_name: str, step: int = 1):
	return read_points(scene_name, "eef", is_world_coords=False, step=step)

def plot_points(ax: Axes, weights, seed, read_func, start=0, step=1):

	with tqdm(total=len(weights), desc="Weights loop") as pbar:
		for _w, c, cmap in zip(weights, cycle(COLORS), cycle(color_maps)):
			scene_names, pattern = get_scene_name(is_rand=False, seed=seed, weights=_w, fp='l', np='d', jp='d', sp=1)
			
			with tqdm(total=len(scene_names), desc="Scene loop") as pbar2:
				for scene_name in scene_names:
					save_name = os.path.join("plots", pattern+".png")

					eef, room_size = read_func(scene_name, step)
					room_sizes.append(room_size)
					
					for k, v in eef.items():
						v_ = v[start:] #::step]
						ax.scatter(v_[:, 0], v_[:, 1], v_[:, 2], 
							c=c,
							alpha=0.5,
							marker=markers[k]
							#label=str(_w) + " " + k, 
							#c=np.linspace(0, 1, len(v_)), cmap=cmap, 
						)
				
				pbar2.update()
			pbar.update()

if __name__ == "__main__":
 
	bbr.utils.register_resolvers()
	fig = plt.figure(figsize=(12, 6))
	ax = [None, None]

	ax[0] = fig.add_subplot(1, 2, 1, projection='3d')
	ax[1] = fig.add_subplot(1, 2, 2, projection='3d')
	ax[0].set_title("EEF positions")
	ax[1].set_title("Targets positions")

	dists = []
	step = 100

	start = 0

	markers = {"head": 'o', "left_hand": 'x', "right_hand": '+'}


	color_maps = ['BuPu', 'YlGn', 'PuRd', 'YlOrBr']
	#legend_cols = ['blue', 'purple', 'green', 'brown']


	room_sizes = []

	weights = [
		[1, 0, 0, 0, 0],
		[0.8, 0.05, 0.1, 0.05, 0],
		[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
	]
	
	# -- EEF -- #

	plot_points(ax[0], weights, 42, read_eef, start=start, step=step)
	ax[0].set_aspect('equal')

	# -- TARGETS -- #

	plot_points(ax[1], weights, 42, read_target, start=start, step=step)
	ax[1].set_aspect('equal')

	# Create custom legend entries
	color_legend = [Line2D([0], [0], color=c, lw=4, label=f"w: {_w}") for _w, c in zip(weights, cycle(COLORS))]
	marker_legend = [Line2D([0], [0], color='black', marker=markers[k], linestyle='None', markersize=10, label=k) for k in markers]

	# Add the legends to the plot
	#ax[1].legend()

	handles = color_legend + marker_legend


	print(handles)

	plt.legend(handles=handles, loc='center left', bbox_to_anchor=(1.0, 0.5))
	#rs = np.stack(room_sizes, axis=0)
	#max_rs = np.max(rs, axis=0)

	#ax.set_xlim(-max_rs[0]/2, max_rs[0]/2)
	#ax.set_ylim(-max_rs[1]/2, max_rs[1]/2)
	#ax.set_zlim(0, max_rs[2])

	fig.tight_layout()

	plt.show()