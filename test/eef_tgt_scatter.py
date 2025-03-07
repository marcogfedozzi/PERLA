import gymnasium as gym

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr

import torch
import os
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import cv2 as cv

from babybotreprise.vision.utils import VisionParams
from babybotreprise.touch.utils import TouchParams
from hydra import compose, initialize
from omegaconf import OmegaConf
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY

from torch.utils.data import DataLoader

from tensordict import TensorDict

from functools import partial

from scipy.spatial.transform import Rotation as R
import mimoEnv.utils as me_utils
from matplotlib.colors import TABLEAU_COLORS as COLORS

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions


def read_eef(scene_name: str):
	file_dir = os.path.dirname(os.path.abspath(__file__))
	dirpath = os.path.join(file_dir, "..",  "data", scene_name)

	with initialize(version_base="1.3.2", config_path=os.path.relpath(dirpath, file_dir), job_name="config"):
		cfg = compose(config_name="config")

	assert os.path.exists(dirpath), f"Directory {dirpath} does not exist"

	data: TensorDict = TensorDict.load_memmap(os.path.join(dirpath, "storage"))

	aux_data = torch.load(os.path.join(dirpath, "aux_data.pt"))

	room_size = aux_data["room_size"]

	batch_size = 10

	train_dl = DataLoader(data, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x)
	dists = np.zeros((len(train_dl)*batch_size,), dtype=np.float32)

	eef = {k: np.zeros((len(train_dl)*batch_size, 3), dtype=np.float32) for k in ("head", "left_hand", "right_hand")}

	# ignore first batch
	# this allows to have a more stable starting env
	# and avoid the first observation, when the data of the
	# eefs is not yet available

	for i, batch in enumerate(train_dl):
		if i == 0:
			batch["eef"][0] = batch["eef"][1] # first element has uninitialized values

		for k in eef.keys():
			eef[k][i*batch_size:(i+1)*batch_size] = batch["eef", k, "xpos"].numpy()

	return eef, room_size

if __name__ == "__main__":

	# TODO: trasform eef pos in relative coords wrt body 
	seeds = [0,1]

	fig = plt.figure()
	ax = fig.add_subplot(projection='3d')
	ax.set_title("EEF positions per seed")

	dists = []
	step = 10

	start = 0

	markers = {"head": 'o', "left_hand": 'x', "right_hand": '+'}


	color_maps = ['BuPu', 'YlGn', 'PuRd', 'YlOrBr']
	#legend_cols = ['blue', 'purple', 'green', 'brown']


	room_sizes = []
	
	for seed, c, cmap in zip(seeds, COLORS, color_maps):
		scene_name = f"scene_{seed}"

		eef, room_size = read_eef(scene_name)
		for k, v in eef.items():
			v_ = v[start::step]
			ax.scatter(v_[:, 0], v_[:, 1], v_[:, 2], 
			  label=f"{k}_seed_{seed}", 
			  #c=np.linspace(0, 1, len(v_)), cmap=cmap, 
			  c=c,
			  alpha=0.5, marker=markers[k]
			  )

		room_sizes.append(room_size)

	ax.set_aspect('equal')

	#rs = np.stack(room_sizes, axis=0)
	#max_rs = np.max(rs, axis=0)

	#ax.set_xlim(-max_rs[0]/2, max_rs[0]/2)
	#ax.set_ylim(-max_rs[1]/2, max_rs[1]/2)
	#ax.set_zlim(0, max_rs[2])

	plt.show()
	plt.legend()