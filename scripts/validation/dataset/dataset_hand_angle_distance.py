"""code to compute the angle distance of each hand from the ipsilateral and contralateral eye, as a continuous
measure of their presence in the FOV.

A list of scenes -- whose parameters are specified in the config file -- is loaded
one at a time, and its trajectory evaluated entirely, using the ObjectVisibleChecker
to compute the angle distance.
The data for the list of trajectories is stored in a dataframe and saved on disk for later retrieval and analysis.
"""

import babybotreprise as bbr
from babybotreprise.utils import get_scene_name
from babybotreprise.analysis import DataStoring
from babybotreprise.training.utils import ObjectVisibleChecker

import hydra
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
from tensordict import TensorDict

from tqdm import tqdm
import logging

import gc
import os
import re


IMG_H, IMG_W = 64, 64
BATCH_SIZE = 512

class EyeHandDistanceComputation():
	SCENE_RE = re.compile(
		r".*?_s(?P<s>[^_]+)_w(?P<w>(?:[^_]+(?:_[^_]+){0,4})?)_fp(?P<fp>[^_]+)_jp(?P<jp>[^_]+)_np(?P<np>[^_]+)_tp(?P<tp>[^_]+)_sp(?P<sp>[^_]+)_fs(?P<fs>[^_]+)_mp(?P<mp>[^_]+)_h(?P<h>[^_]+)"
	)

	def __init__(self, vis_checker: ObjectVisibleChecker):
		self.vis_checker = vis_checker

	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str):
		"""Return a dict containing the processed data to be stored
		
		Each data entry should have the angle distance of each hand from 
		ipsilateral and contralateral eye
		"""
		#print(batch_td["step_count"].squeeze().tolist())
		out = {"traj_idx": [traj_idx]*len(batch_td), "step": batch_td["step_count"].squeeze().tolist()}
		
		match = self.SCENE_RE.match(scene_name)
		if match is not None:
			out.update({k: [v] * len(batch_td) for k, v in match.groupdict().items()})

		for eye in ("left", "right"):
			for hand in ("left", "right"):
				self.vis_checker.reset()
				
				hand_3d_pos = batch_td["eef", f"{hand}_hand", "xpos"]
				eye_pos = batch_td["eef", f"{eye}_eye", "xpos"]
				eye_quat = batch_td["eef", f"{eye}_eye", "xquat"]

				self.vis_checker.target_pos = hand_3d_pos
				self.vis_checker.eye_pos = eye_pos
				self.vis_checker.eye_quat = eye_quat

				self.vis_checker.compute_radial_distance()

				hand_eye_angle = self.vis_checker.projection_angle

				out[f"E_{eye[0].capitalize()}xH_{hand[0].capitalize()}"] = hand_eye_angle.tolist()

		return out

@hydra.main(version_base="1.3.2", config_path="./config", config_name="eye_hand_distance")
def main(cfg: DictConfig):
	file_dir = os.path.dirname(os.path.abspath(__file__))

	if "scene_name" in cfg and cfg.scene_name is not None:
		scene_name_list = [cfg.scene_name]
		save_name = cfg.scene_name
	else:
		scene_name_list, save_name = get_scene_name(datadir=cfg.datadir, **dict(cfg.scene_params))

	logging.info(len(scene_name_list))

	dirpath = cfg.datadir

	
	vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, 
				heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
				img_h = IMG_H, img_w = IMG_W
			)

	eye_hand_distance_computer = EyeHandDistanceComputation(vis_checker=vis_checker)
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")

	with DataStoring(storage_datapath, eye_hand_distance_computer) as storage:
		for traj_idx in tqdm(range(len(scene_name_list)), desc="Reading Dataset", unit="Trajectory"):

			scene_name = scene_name_list[traj_idx]

			scenepath = os.path.join(dirpath, scene_name)

			hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
			with initialize(version_base="1.3.2", config_path=os.path.relpath(scenepath, file_dir), job_name="config"):
				cfg_env = compose(config_name="config")

			
			assert os.path.exists(scenepath), f"Directory {scenepath} does not exist"


			buffer: ReplayBuffer = hydra.utils.instantiate(cfg_env.buffer, batch_size=BATCH_SIZE)

			#logging.info(f"Loading from {scenepath}")
			buffer.load(scenepath)

			buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))
			buffer._batch_size = BATCH_SIZE


			for batch_idx, batch in enumerate(buffer):
				storage.add(batch, traj_idx, scene_name)


			# Delete dangling references to avoid OOM
			buffer.empty()
			del buffer
			gc.collect()

	logging.info("Collected all trajectories")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()