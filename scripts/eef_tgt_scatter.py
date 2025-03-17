import babybotreprise as bbr

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from hydra import compose, initialize
from omegaconf import OmegaConf

import mimoEnv.utils as me_utils
from matplotlib.colors import TABLEAU_COLORS as COLORS
import hydra
from tqdm import tqdm
from itertools import cycle

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement

from utils import get_scene_name

from matplotlib.lines import Line2D
from matplotlib.axes import Axes
import mimoEnv.utils as me_utils
from math import ceil
import gc
from typing import List, Tuple, Union, Dict
from numpy.typing import NDArray
from matplotlib.animation import FuncAnimation

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

markers = {"head": 'o', "left_hand": 'x', "right_hand": '+'}

SAVE_VIDEO = True

def read_points(scene_name: str, pos_type: str, is_world_coords: bool = True, step=1) -> Tuple[Dict[str, NDArray], NDArray]:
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
	
	torch.serialization.add_safe_globals([Dict])
	aux_data = torch.load(os.path.join(scene_path, "aux_data.pt"), weights_only=False)

	room_size = aux_data["room_size"]

	points = {k: np.zeros((ceil(len(buffer)/step), 3), dtype=np.float32) for k in ("head", "left_hand", "right_hand")}

	#if is_world_coords:
	env = bbr.utils.make_env(cfg)
	env.rollout(100) # stabilize the sim

	for i, batch in enumerate(buffer):
		if i == 0:
			batch[pos_type][0] = batch[pos_type][1] # first element has uninitialized values

		for k in points.keys():
			xpos = batch[pos_type, k, "xpos"].numpy()
			if is_world_coords:
				xpos = me_utils.world_pos_to_body(env.data, xpos, me_utils.get_body_id(env.model, body_name="mimo_location"))
			else:
				xpos = me_utils.body_pos_to_body(env.data, xpos, 
									 body_id_source=me_utils.get_body_id(env.model, body_name="upper_body"),
									 body_id_target=me_utils.get_body_id(env.model, body_name="mimo_location"),
				)
			
			points[k][i] = xpos[0]


	buffer.empty()
	del buffer
	
	if is_world_coords:
		env.close()
		del env
	gc.collect()

	return points, room_size

def read_target(scene_name: str, step: int = 1):
	return read_points(scene_name, "targets", is_world_coords=False, step=step)

def read_eef(scene_name: str, step: int = 1):
	return read_points(scene_name, "eef", is_world_coords=False, step=step)

def plot_points(ax: Axes, weights, seed, read_func, start=0, step=1):
	#room_sizes = []

	with tqdm(total=len(weights), desc="Weights loop") as pbar:
		for _w, c in zip(weights, cycle(COLORS)):
			scene_names, _ = get_scene_name(is_rand=False, seed=seed, weights=_w, fp='l', np='d', jp='d', sp=1)
			
			with tqdm(total=len(scene_names), desc="Scene loop") as pbar2:
				for scene_name in scene_names:

					eef, room_size = read_func(scene_name, step)
					#room_sizes.append(room_size)
					
					for k, v in eef.items():
						v_ = v[start:]
						ax.scatter(v_[:, 0], v_[:, 1], v_[:, 2], 
							c=c,
							alpha=0.5,
							marker=markers[k]
						)
				
				pbar2.update()
			pbar.update()


if __name__ == "__main__":
 
	bbr.utils.register_resolvers()
	fig = plt.figure(figsize=(12, 6))
	ax = [None, None]
	# TODO: fix elevation 20 azimuth 60 for plots


	ax[0] = fig.add_subplot(1, 2, 1, projection='3d')
	ax[1] = fig.add_subplot(1, 2, 2, projection='3d')
	ax[0].set_title("EEF positions")
	ax[1].set_title("Targets positions")

	dists = []
	step = 1000

	start = 0

	SEED = (42,43)

	weights = [
		#[1, 0, 0, 0, 0],
		#[0.8, 0.05, 0.1, 0.05, 0],
		#[0, 1, 0, 0, 0],
		[0, 0, 1, 0, 0],
	]

	fig.suptitle(f"Seeds {SEED}")
	
	# -- EEF -- #

	plot_points(ax[0], weights, SEED, read_eef, start=start, step=step)

	# -- TARGETS -- #

	plot_points(ax[1], weights, SEED, read_target, start=start, step=step)


	# -- Plot Opts -- #

	for _ax in ax:
		_ax.set_xlabel("x")
		_ax.set_ylabel("y")
		_ax.set_zlabel("z")

		#_ax.set_xlim(-0.1, 1.5)
		#_ax.set_ylim(-1.0, 1.0)
		#_ax.set_zlim(0, 0.5)
		_ax.set_aspect('equal')


	# Create custom legend entries
	color_legend = [Line2D([0], [0], color=c, lw=4, label=f"w: {_w}") for _w, c in zip(weights, cycle(COLORS))]
	marker_legend = [Line2D([0], [0], color='black', marker=markers[k], linestyle='None', markersize=10, label=k) for k in markers]


	_, save_name = get_scene_name(is_rand=False, seed=SEED, weights=None, fp='l', np='d', jp='d', sp=1)

	plt.legend(handles=color_legend + marker_legend, loc='center left', bbox_to_anchor=(1.0, 0.5))
	fig.tight_layout()

	if SAVE_VIDEO:

		def update(angle):
			for ax_ in ax:
				ax_.view_init(azim=angle)
		

		ani = FuncAnimation(fig, update, frames=range(0, 360, 1))
		ani.save(os.path.join("plots", "eef_tgt_"+save_name+".mp4"), writer='ffmpeg', fps=30)


	#rs = np.stack(room_sizes, axis=0)
	#max_rs = np.max(rs, axis=0)

	#ax.set_xlim(-max_rs[0]/2, max_rs[0]/2)
	#ax.set_ylim(-max_rs[1]/2, max_rs[1]/2)
	#ax.set_zlim(0, max_rs[2])


	#plt.show()