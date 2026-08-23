"""
A script for running a trajectory with a scripted policy, collecting the 3D pose regressed by a pretrained net and
optionally plotting it in a collected video.
"""


import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import logging
from tqdm import tqdm

from tensordict import TensorDict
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

class ToyPos3DStorage():
	SCENE_RE = re.compile(
		r".*?_s(?P<s>[^_]+)_w(?P<w>(?:[^_]+(?:_[^_]+){0,4})?)_fp(?P<fp>[^_]+)_jp(?P<jp>[^_]+)_np(?P<np>[^_]+)_tp(?P<tp>[^_]+)_sp(?P<sp>[^_]+)_fs(?P<fs>[^_]+)_mp(?P<mp>[^_]+)_h(?P<h>[^_]+)"
	)
	def __init__(self, 
				run_id: str,
				real_toy_pos_key: str,
				regr_toy_pos_key: str,
				real_toy2d_pos_key: str,
				regr_toy2d_pos_key: str
			  ):
		self.run_id = run_id

		self.toy3d_keys = {
			"real": real_toy_pos_key,
			"regr": regr_toy_pos_key
		}
		self.toy2d_keys = {
			"real": real_toy2d_pos_key,
			"regr": regr_toy2d_pos_key
		}

	
	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str, ablation_mode="full") -> Dict:
		batch_td = batch_td.detach().cpu()

		#print(batch_td["normed","output","toy","xpos"])
		#print(batch_td["output","toy","xpos"])
		#print(batch_td["input","toy","xpos"])

		out = {
			"Run_ID": [self.run_id,]*len(batch_td),
			"Traj_ID": [traj_idx,]*len(batch_td),
			"Ablation": [ablation_mode,]*len(batch_td),
			#"step": batch_td["step_count"].squeeze().tolist()
		}

		match = self.SCENE_RE.match(scene_name)
		if match is not None:
			out.update({k: [v] * len(batch_td) for k, v in match.groupdict().items()})

		for is_real, k in self.toy3d_keys.items():
			for k, f in zip(('x', 'y', 'z'), batch_td[k].T):
				out[is_real+'_toy3d_'+k] = f.tolist()

		for is_real, k in self.toy2d_keys.items():
			for k, f in zip(('x', 'y'), batch_td[k].T):
				out[is_real+'_toy2d_'+k] = f.tolist()

		return out
	
REAL_TOY_KEY 	=	("input","toy","xpos")
REGR_TOY_KEY 	=	("output","toy","xpos")
REAL_TOY2D_KEY	=	("input","toy","2d")
REGR_TOY2D_KEY	=	("output","toy","2d")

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

	trsfs_names = [
		#"to_device", # stay on cpu
		"extract_proprio_transform",

		"rename_transform_vis_target", 
		"rename_transform_vis",
		"rename_transform_ppc",
		"rename_transform",
		"rename_transform_toy",

		"to_tensor_image",
		"ppcaug_angle2sincos",

		"double_to_float_transform_ppc",
		"double_to_float_transform_qpos",

		"select_transform",
	]

	toy_regression_module, transform = get_trained_module(
		cfg.module.project_name, cfg.module.run_id, cfg.module.entity_name,
		cfg.module.checkpoint_path,
		transforms_name=trsfs_names,
		freeze_module=True
	)

	ablation_context = {"full": nullcontext()}
	
	if OmegaConf.select(cfg, "collect.ablation", default=False):
		# TODO: think about using th keys instead of module names for more robust and clearer operation

		#LABELS += ["Trained-NoVis", "Trained-NoPPC", "Trained-NoVel"]
		vis_net, ppc_net = None, None

		for mod_name, submodule in toy_regression_module.module.named_modules():
			name_suffix = mod_name.split('.')[-1]
			if name_suffix == "vis_encoder":
				vis_net = list(submodule.modules())[-1]
				ablation_context["novis"] = AblateModality(vis_net)

			elif name_suffix ==  "ppc_encoder":
				ppc_net = list(submodule.modules())[-1]
				ablation_context["noppc"] = AblateModality(ppc_net)


	# -- VisChecker for projecting to 2d -- #

	vis_checker = ObjectVisibleChecker(img_h = IMG_H, img_w = IMG_W)

	def get_2d_pos(td: TensorDict, toy_key: str):
		vis_checker.reset()

		vis_checker.target_pos 	= td[toy_key]
		vis_checker.eye_pos 	= td["eef", "left_eye", "xpos"]
		vis_checker.eye_quat 	= td["eef", "left_eye", "xquat"]

		vis_checker.compute_plane_projection()

		return vis_checker.target_pos_2d.to(dtype=torch.int32)


	# - Storage -- #
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")

		toypos_extractor = ToyPos3DStorage(
			run_id=cfg.module.run_id,
			real_toy_pos_key=REAL_TOY_KEY,
			regr_toy_pos_key=REGR_TOY_KEY,
			real_toy2d_pos_key=REAL_TOY2D_KEY,
			regr_toy2d_pos_key=REGR_TOY2D_KEY,
		)

	else:
		logging.info("Skipping trajectory storage")
		toypos_extractor = FakeStorage()

	
	# -- Collect Trajectories -- #

	with DataStoring(storage_datapath, toypos_extractor) as storage:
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
						
						batch_toy = toy_regression_module(transform(batch.copy()))

						batch_toy[REAL_TOY2D_KEY] = get_2d_pos(batch_toy, REAL_TOY_KEY)
						batch_toy[REGR_TOY2D_KEY] = get_2d_pos(batch_toy, REGR_TOY_KEY)

						storage.add(batch_toy, traj_idx, scene_name, abl_mode)
			
			# Delete dangling references to avoid OOM
			buffer.empty()
			del buffer
			gc.collect()


	logging.info("Completed run")
	

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()