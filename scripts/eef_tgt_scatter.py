import babybotreprise as bbr

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from hydra import compose, initialize
from omegaconf import OmegaConf, DictConfig

import mimoEnv.utils as me_utils
from matplotlib.colors import TABLEAU_COLORS as COLORS
import hydra
from tqdm import tqdm
from itertools import cycle

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement

from babybotreprise.utils import get_scene_name

from matplotlib.lines import Line2D
from matplotlib.axes import Axes
import mimoEnv.utils as me_utils
from math import ceil
import gc
from typing import List, Tuple, Union, Dict
from numpy.typing import NDArray
from matplotlib.animation import FuncAnimation
import logging

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

markers = {"head": 'o', "left_hand": 'x', "right_hand": '+'}

SAVE_VIDEO = True

def read_points(scene_name: str, pos_type: str, is_world_coords: bool = True, step=1, datadir="data") -> Tuple[Dict[str, NDArray], NDArray]:
	file_dir = os.path.dirname(os.path.abspath(__file__))
	scene_path = os.path.join(file_dir, "..",  datadir, scene_name)

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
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
			xpos = batch[pos_type, k, "xpos"].numpy()[0]
			if is_world_coords:
				xpos = me_utils.world_pos_to_body(env.data, xpos, me_utils.get_body_id(env.model, body_name="mimo_location"))

			points[k][i] = xpos


	buffer.empty()
	del buffer
	
	if is_world_coords:
		env.close()
		del env
	gc.collect()

	return points, room_size

def read_target(scene_name: str, step: int = 1, datadir=""):
	return read_points(scene_name, "targets", is_world_coords=True, step=step, datadir=datadir)

def read_eef(scene_name: str, step: int = 1, datadir=""):
	return read_points(scene_name, "eef", is_world_coords=False, step=step, datadir=datadir)

def plot_points(ax: Axes, read_func, scene_params: Dict, start=0, step=1, datadir=""):
	#room_sizes = []

	d = scene_params.copy()

	weights = d.pop("weights")

	with tqdm(total=len(weights), desc="Weights loop") as pbar:
		for _w, c in zip(weights, cycle(COLORS)):
			scene_names, _ = get_scene_name(weights=_w, datadir=datadir, **d)

			if len(scene_names) == 0:
				logging.warning(f"No scenes found for weights {_w} and params {d}")
				continue
			
			with tqdm(total=len(scene_names), desc="Scene loop") as pbar2:
				for scene_name in scene_names:

					eef, room_size = read_func(scene_name, step, datadir)
					#room_sizes.append(room_size)
					
					for k, v in eef.items():
						v_ = v[start:]
						ax.scatter(
							-v_[:, 2], v_[:, 1], v_[:, 0], 
							#v_[:, 0], v_[:, 1], v_[:, 2], 
							c=c,
							alpha=0.5,
							marker=markers[k]
						)
				
					pbar2.update()
			pbar.update()

@hydra.main(version_base="1.3.2", config_path="./config/simulation", config_name="scatter")
def main(cfg: DictConfig):

	logging.warning(cfg.video.save)

	fig = plt.figure(figsize=(12, 6))
	ax = [None, None]

	ax[0] = fig.add_subplot(1, 2, 1, projection='3d')
	ax[1] = fig.add_subplot(1, 2, 2, projection='3d')
	ax[0].set_title("EEF positions")
	ax[1].set_title("Targets positions")

	
	fig.suptitle(f"Seeds {cfg.scene_params.seed}")
	
	logging.info(f"Scene params: {cfg.scene_params}")

	# -- EEF -- #

	plot_points(ax[0], read_func=read_eef, scene_params=dict(cfg.scene_params), datadir=cfg.datadir, **cfg.plot_params)

	ax[0].set_xlim(-0.5, 0.5)
	ax[0].set_ylim(-0.5, 0.5)
	ax[0].set_zlim( 0.0, 0.5)

	# -- TARGETS -- #

	plot_points(ax[1], read_func=read_target, scene_params=dict(cfg.scene_params), datadir=cfg.datadir, **cfg.plot_params)
	ax[1].set_xlim(-1.0, 1.0)
	ax[1].set_ylim(-1.0, 1.0)
	ax[1].set_zlim( 0.0, 1.0)
	# -- Plot Opts -- #

	for _ax in ax:
		_ax.quiver(
			np.zeros(3), np.zeros(3), np.zeros(3),
			np.asarray([1,0,0]), np.asarray([0,1,0]), np.asarray([0,0,1]),
			length=0.1, normalize=True,
			colors=['r', 'g', 'b']
		)

		_ax.set_xlabel("x")
		_ax.set_ylabel("y")
		_ax.set_zlabel("z")

		
		_ax.set_aspect('equal')


	# Create custom legend entries
	color_legend = [Line2D([0], [0], color=c, lw=4, label=f"w: {_w}") for _w, c in zip(cfg.scene_params.weights, cycle(COLORS))]
	marker_legend = [Line2D([0], [0], color='grey', marker=markers[k], linestyle='None', markersize=8, label=k) for k in markers]


	plt.legend(handles=color_legend + marker_legend, loc='center left', bbox_to_anchor=(1.0, 0.5))
	fig.tight_layout()


	if cfg.video.save:
		sp = cfg.scene_params

		_, save_name = get_scene_name(is_rand=sp.is_rand, seed=sp.seed, weights=None, fp=sp.fp, np=sp.np, jp=sp.jp, sp=sp.sp)
		
		path = os.path.join(os.getcwd(), cfg.video.path)

		logging.info(path)

		os.makedirs(path, exist_ok=True)
		save_path = os.path.join(path, "eef_tgt_"+save_name+".gif")
		logging.info(f"#### Saving video at {save_path} ####")

		def update(angle):
			for ax_ in ax:
				ax_.view_init(azim=angle)
		
		ani = FuncAnimation(fig, update, frames=range(0, 360, 1))
		ani.save(save_path, writer=cfg.video.writer, fps=cfg.video.fps)



	#rs = np.stack(room_sizes, axis=0)
	#max_rs = np.max(rs, axis=0)

	#ax.set_xlim(-max_rs[0]/2, max_rs[0]/2)
	#ax.set_ylim(-max_rs[1]/2, max_rs[1]/2)
	#ax.set_zlim(0, max_rs[2])


	#plt.show()

if __name__ == "__main__":
	OmegaConf.register_new_resolver("tuple", lambda *args: tuple(args))
	bbr.utils.register_resolvers()

 
	main()