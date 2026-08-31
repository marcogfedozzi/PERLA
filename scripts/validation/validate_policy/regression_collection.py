"""
A script for running a trajectory with a scripted policy, collecting the 3D pose regressed by a pretrained net and
optionally plotting it in a collected video.
"""


import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import logging
from tqdm import tqdm

from tensordict import TensorDict, NestedKey
from tensordict.nn import TensorDictModule
from typing import Dict

import babybotreprise as bbr
from babybotreprise.utils import get_scene_name

from babybotreprise.analysis import DataStoring
from babybotreprise.training.utils import ObjectVisibleChecker, get_trained_module

import hydra
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
from tensordict import TensorDict

from contextlib import nullcontext

import gc
import os
import re
import numpy as np


class AblateModality:
	"""
	Context manager to temporarily zero-out the output of a specific neural network module.
	"""
	def __init__(self, target_module: TensorDictModule):
		self.target_module = target_module
		self.handle = None

	def __enter__(self):
		# This hook intercepts the output of the module and replaces it with zeros
		def zero_hook(module, args, output):
			return torch.zeros_like(output)
			
		# Register the hook
		self.handle = self.target_module.register_forward_hook(zero_hook)

	def __exit__(self, exc_type, exc_val, exc_tb):
		# Safely remove the hook when the 'with' block ends
		self.handle.remove()

class FakeStorage():
	def update(self, *args, **kwargs):
		pass

class RegrStorage():
	SCENE_RE = re.compile(
		r".*?_s(?P<s>[^_]+)_w(?P<w>(?:[^_]+(?:_[^_]+){0,4})?)_fp(?P<fp>[^_]+)_jp(?P<jp>[^_]+)_np(?P<np>[^_]+)_tp(?P<tp>[^_]+)_sp(?P<sp>[^_]+)_fs(?P<fs>[^_]+)_mp(?P<mp>[^_]+)_h(?P<h>[^_]+)"
	)
	def __init__(self, 
				run_id: str,
				vis_checker:ObjectVisibleChecker,
				dominant_side: str = "left"
				):
		self.run_id = run_id
		self.vis_checker = vis_checker
		self.dominant_side = dominant_side

	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str, ablation_mode="full") -> Dict:
		batch_td = batch_td.detach().cpu()

		out = {
			"Run_ID": [self.run_id,]*len(batch_td),
			"Traj_ID": [traj_idx,]*len(batch_td),
			"Ablation": [ablation_mode,]*len(batch_td),
			#"step": batch_td["step_count"].squeeze().tolist()
		}

		match = self.SCENE_RE.match(scene_name)
		if match is not None:
			out.update({k: [v] * len(batch_td) for k, v in match.groupdict().items()})

		return out

	
	def get_2d_pos(self, td: TensorDict, tgt_key: str):
		self.vis_checker.reset()

		self.vis_checker.target_pos = td[tgt_key]
		self.vis_checker.eye_pos 	= td["eef", f"{self.dominant_side}_eye", "xpos"]
		self.vis_checker.eye_quat 	= td["eef", f"{self.dominant_side}_eye", "xquat"]

		self.vis_checker.compute_plane_projection()

		return self.vis_checker.target_pos_2d.to(dtype=torch.int32)
	

class ToyPos3DStorage(RegrStorage):
	def __init__(self, 
				run_id: str,
				vis_checker: ObjectVisibleChecker,
				dominant_side: str,
				real_toy_pos_key: str,
				regr_toy_pos_key: str,
				* args, **kwargs
			  ):

		super().__init__(run_id, vis_checker, dominant_side)
		
		self.toy3d_keys = {
			"real": real_toy_pos_key,
			"regr": regr_toy_pos_key
		}

	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str, ablation_mode="full") -> Dict:
		out = super().__call__(batch_td, traj_idx, scene_name, ablation_mode)

		for is_real, toy_k in self.toy3d_keys.items():
			# Get 3D pos
			for k, f in zip(('x', 'y', 'z'), batch_td[toy_k].T):
				out[is_real+'_toy3d_'+k] = f.tolist()
			# Get 2D projection
			for k, f in zip(('x', 'y'), self.get_2d_pos(batch_td, toy_k).T):
				out[is_real+'_toy2d_'+k] = f.tolist()

		return out


class DistanceStorage(RegrStorage):
	def __init__(self, 
				run_id: str,
				vis_checker:ObjectVisibleChecker,
				dominant_side: 	str,
				real_dist_key: 	NestedKey,
				regr_dist_key: 	NestedKey,
				real_hand_key: 	NestedKey,
				real_toy_key: 	NestedKey,
				* args, **kwargs
				):
		
		super().__init__(run_id, vis_checker, dominant_side)

		self.dist_keys = {
			"real": real_dist_key,
			"regr": regr_dist_key
		}

		NestedKey

		self.extra_keys = {
			"real":
				{"hand": real_hand_key, "toy": real_toy_key},
			"regr":
				{"hand": "regr_hand", "toy": "regr_toy"}
		}

	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str, ablation_mode="full") -> Dict:
		out = super().__call__(batch_td, traj_idx, scene_name, ablation_mode)
		
		for is_real, dist_k in self.dist_keys.items():
			# Get 3D pos
			for k, f in zip(('x', 'y', 'z'), batch_td[dist_k].T):
				out[is_real+'_dist_'+k] = f.tolist()

		# Toy = hand + \tilde{dist}
		batch_td[self.extra_keys["regr"]["toy"]] = batch_td[self.extra_keys["real"]["hand"]] + batch_td[self.dist_keys["regr"]]

		# Hand = toy - \tilde{dist}
		batch_td[self.extra_keys["regr"]["hand"]] = batch_td[self.extra_keys["real"]["toy"]] - batch_td[self.dist_keys["regr"]]

		for is_real, key_dict in self.extra_keys.items():
			for ht, ht_key in key_dict.items():
				# Get 3D pos
				for k, f in zip(('x', 'y', 'z'), batch_td[ht_key].T):
					out[f'{is_real}_{ht}3d_{k}'] = f.tolist()

				# Get 2D  projection
				for k, f in zip(('x','y'), self.get_2d_pos(batch_td, ht_key).T):
						out[f'{is_real}_{ht}2d_{k}'] = f.tolist()

		# DEBUG
		#real = np.array(out["real_hand2d_x"])
		#regr = np.array(out["regr_hand2d_x"])
		#print("Real ",real[(real>=0) & (real < 63)])
		#print("Regr ",regr[(real>=0) & (real < 63)])
		#print("*----------------------*")
		 

		return out

	

IMG_H, IMG_W = 64, 64

BATCH_SIZE = 512

@hydra.main(version_base="1.3.2", config_path="./config", config_name="toy_regression_collection")
def main(cfg: DictConfig):
	file_dir = os.path.dirname(os.path.abspath(__file__))

	if "scene_name" in cfg and cfg.scene_name is not None:
		scene_name_list = [cfg.scene_name]
		save_name = cfg.scene_name
	else:
		scene_name_list, save_name = get_scene_name(datadir=cfg.datadir, **dict(cfg.scene_params))

	logging.info(len(scene_name_list))

	dirpath = cfg.datadir

	# -- Pretrained Net -- #

	regression_module, transform = get_trained_module(
		cfg.module.project_name, cfg.module.run_id, cfg.module.entity_name,
		cfg.module.checkpoint_path,
		transforms_name=cfg.module.transforms,
		freeze_module=True
	)

	ablation_context = {"full": nullcontext()}
	
	if OmegaConf.select(cfg, "collect.ablation", default=False):
		# TODO: think about using th keys instead of module names for more robust and clearer operation

		#LABELS += ["Trained-NoVis", "Trained-NoPPC", "Trained-NoVel"]
		vis_net, ppc_net = None, None

		for mod_name, submodule in regression_module.module.named_modules():
			name_suffix = mod_name.split('.')[-1]
			if name_suffix == "vis_encoder":
				vis_net = list(submodule.modules())[-1]
				ablation_context["novis"] = AblateModality(vis_net)

			elif name_suffix ==  "ppc_encoder":
				ppc_net = list(submodule.modules())[-1]
				ablation_context["noppc"] = AblateModality(ppc_net)


	# -- VisChecker for projecting to 2d -- #

	vis_checker = ObjectVisibleChecker(img_h = IMG_H, img_w = IMG_W)

	# - Storage -- #
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")

		collector_class = cfg.collect.collector.type
		if collector_class == "toy":
			collClass = ToyPos3DStorage
		elif collector_class == "distance":
			collClass = DistanceStorage

		# Would be nice to use Hydra instantiate, but would need to add
		# all the collectors to the bbr env, polluting it
		data_extractor = collClass(
			run_id=cfg.module.run_id,
			vis_checker=vis_checker,
			**cfg.collect.collector.params,
		)

	else:
		logging.info("Skipping trajectory storage")
		data_extractor = FakeStorage()

	
	# -- Collect Trajectories -- #

	with DataStoring(storage_datapath, data_extractor) as storage:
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
				for abl_mode, abl_cntxt in ablation_context.items():
					with abl_cntxt:
						
						batch_out = regression_module(transform(batch.copy()))

						storage.add(batch_out, traj_idx, scene_name, abl_mode)
			
			# Delete dangling references to avoid OOM
			buffer.empty()
			del buffer
			gc.collect()


	logging.info("Completed run")
	

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()