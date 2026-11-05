"""Plot the position in 3D cartesian space of End Effectors, attention Targets
and Toys for multiple trajectories.
"""

import perla

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np

from hydra import compose, initialize
from omegaconf import OmegaConf, DictConfig

from matplotlib.colors import TABLEAU_COLORS as COLORS
import hydra
from tqdm import tqdm
from itertools import cycle

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement

from perla.utils import get_scene_name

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

SAVE_VIDEO = False

def wxyz_to_rot_mat(q):
	# q is shape [Batch, 4] in (w, x, y, z) format
	w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
	R = np.stack([
			1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w),
			2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w),
			2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x**2 + y**2)
	], axis=-1).reshape(-1, 3, 3)
	return R

def to_frame(a_P: torch.Tensor, b_O_a: torch.Tensor, b_R_a: torch.Tensor):
	"""
	Change of coordinate frames, from {a} to {b}.  

	a_P: the position of point P as seen from the starting frame {a}  
	b_O_a: the position of the origin frame {a} as seen in the arrival frame {b}  
	b_R_a: the rotation of frame {a} w.r.t. frame {b}  
	"""
	return np.matmul(b_R_a, a_P) + b_O_a

def read_points(scene_name: str, pos_type: str, is_world_coords: bool = False, to_world_coords: bool = False, step=1, datadir="data", data_keys=("head", "left_hand", "right_hand")) -> Tuple[Dict[str, NDArray], NDArray]:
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
	w_mimoloc_xpos = aux_data["mimo_pos"]
	w_mimoloc_xquat = aux_data["mimo_quat"]
	w_mimoloc_rot = wxyz_to_rot_mat(w_mimoloc_xquat)

	num_points = ceil(len(buffer)/step)
	#print(f"Found {num_points} num points")

	if data_keys:
		points = {k: np.zeros((num_points, 3), dtype=np.float32) for k in data_keys}
	else:
		points = np.zeros((num_points, 3), dtype=np.float32)

	if is_world_coords:
		env = perla.utils.make_env(cfg)
		env.rollout(100) # stabilize the sim

	for i, batch in enumerate(buffer):
		#if i == 0:
		#	if step > 1:
		#		batch[pos_type][0] = batch[pos_type][1] # first element has uninitialized values
		#	else:
		#		continue

		if data_keys:
			for k in points.keys():
				xpos = batch[pos_type, k, "xpos"].numpy()[0]
				if is_world_coords:
					# TODO: change this using simple matrix rotation
					xpos = me_utils.world_pos_to_body(env.data, xpos, me_utils.get_body_id(env.model, body_name="mimo_location"))
				
				elif to_world_coords:
					xpos = to_frame(a_P=xpos, b_O_a=w_mimoloc_xpos, b_R_a=w_mimoloc_rot)
				points[k][i] = xpos
		else:
			xpos = batch[pos_type, "xpos"].numpy()[0]

			points[i] = xpos

	buffer.empty()
	del buffer
	
	if is_world_coords:
		env.close()
		del env
	gc.collect()

	return points, room_size

def read_target(scene_name: str, step: int = 1, datadir="", to_world_coords=False):
	return read_points(scene_name, "targets", is_world_coords=False, to_world_coords=to_world_coords, step=step, datadir=datadir)

def read_eef(scene_name: str, step: int = 1, datadir="", to_world_coords=False):
	return read_points(scene_name, "eef", is_world_coords=False, step=step, datadir=datadir, to_world_coords=to_world_coords)

def read_toys(scene_name: str, step: int = 1, datadir="", to_world_coords=False):
	return read_points(scene_name, "toy", is_world_coords=False, step=step, datadir=datadir, data_keys=None, to_world_coords=to_world_coords)

def plot_points(ax: Axes, read_func, scene_params: Dict, start=0, step=1, datadir="", to_world_coords=False):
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

					points, room_size = read_func(scene_name, step, datadir, to_world_coords)
					#room_sizes.append(room_size)
					try:
						for k, v in points.items():
							v_ = v[start:]
							if to_world_coords:
								x =  v[..., 0]
								y =  v[..., 1]
								z =  v[..., 2]
							else: # Different orientation of the root frame w.r.t. world one
								x = -v[..., 2]
								y =  v[..., 1]
								z =  v[..., 0]
								
							#print(f"---\n{k}: {len(v_)} items\n---")
							ax.scatter(
								x, y, z, 
								c=c,
								alpha=0.2,
								marker=markers[k]
							)
					except AttributeError:
						v_ = points[start:]
						#print(f"---\n{k}: {len(v_)} items\n---")
						ax.scatter(
							-v_[:, 2], v_[:, 1], v_[:, 0], 
							c=c,
							alpha=0.2,
						)
				
					pbar2.update()
			pbar.update()

@hydra.main(version_base="1.3.2", config_path=perla.utils.path_from_root("scripts/config"), config_name="scatter")
def main(cfg: DictConfig):

	logging.warning(cfg.video.save)

	fig = plt.figure(figsize=(12, 6))
	ax = [None, None, None]

	ax[0] = fig.add_subplot(1, 3, 1, projection='3d')
	ax[1] = fig.add_subplot(1, 3, 2, projection='3d')
	ax[2] = fig.add_subplot(1, 3, 3, projection='3d')
	ax[0].set_title("EEF positions")
	ax[1].set_title("Targets positions")
	ax[2].set_title("Toys positions")

	fig.suptitle(f"Seeds {cfg.scene_params.seed}")
	
	logging.info(f"Scene params: {cfg.scene_params}")

	# -- EEF -- #
	plot_points(ax[0], read_func=read_eef, scene_params=dict(cfg.scene_params), datadir=cfg.datadir, **cfg.plot_params)

	ax[0].set_xlim(-1.0, 1.0)
	ax[0].set_ylim(-1.0, 1.0)
	ax[0].set_zlim( 0.0, 1.0)
	#ax[0].set_xlim(-0.5, 0.5)
	#ax[0].set_ylim(-0.5, 0.5)
	#ax[0].set_zlim( 0.0, 0.5)

	# -- TARGETS -- #

	plot_points(ax[1], read_func=read_target, scene_params=dict(cfg.scene_params), datadir=cfg.datadir, to_world_coords=True, **cfg.plot_params)
	ax[1].set_xlim(-3.0, 3.0)
	ax[1].set_ylim(-3.0, 3.0)
	ax[1].set_zlim( 0.0, 3.0)

	
	# -- TOYS -- #
	plot_points(ax[2], read_func=read_toys, scene_params=dict(cfg.scene_params), datadir=cfg.datadir, to_world_coords=True, **cfg.plot_params)
	ax[2].set_xlim(-1.0, 1.0)
	ax[2].set_ylim(-1.0, 1.0)
	ax[2].set_zlim( 0.0, 1.0)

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

		_, save_name = get_scene_name(is_rand=sp.is_rand, seed=sp.seed, weights=None, fp=sp.fp, np=sp.np, jp=sp.jp, tp=sp.tp, sp=sp.sp)
		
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

	else:
		plt.show()


	#rs = np.stack(room_sizes, axis=0)
	#max_rs = np.max(rs, axis=0)

	#ax.set_xlim(-max_rs[0]/2, max_rs[0]/2)
	#ax.set_ylim(-max_rs[1]/2, max_rs[1]/2)
	#ax.set_zlim(0, max_rs[2])


	#plt.show()

if __name__ == "__main__":
	perla.utils.register_resolvers()

 
	main()