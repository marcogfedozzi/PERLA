from tensordict import TensorDict
from babybotreprise.training.regressor import LitRegressor
from babybotreprise.training.utils import (
    get_wandb_config, replace_cfg_targetpath, 
	find_checkpoint,
	instantiate_transforms,
	order_td_modules,
)
from babybotreprise.utils import convert_key_tuple, convert_keylist_tuple, convert_all_keys_tuple

import lightning.pytorch as pl
import hydra
import torch
import omegaconf
from omegaconf import DictConfig, OmegaConf
from typing import Dict

class TrainedPolicy(torch.nn.Module):

	_ordered_trsf_list = [
		#"to_device", # stay on cpu
		"extract_proprio_transform",

		"rename_transform_vis_target", 
		"rename_transform_vis",
		"rename_transform_ppc",
		"rename_transform",
		#"rename_transform_action",

		"to_tensor_image",

		#"double_to_float_transform",
		"double_to_float_transform_vision",
		"double_to_float_transform_ppc",
		"double_to_float_transform_qpos",
		#"double_to_float_transform_action"

		"select_transform",
	]

	
	
	def __init__(self,
		project_name: str, run_id: str, entity_name: str,
		checkpoint_path: str,
		*args, **kwargs):

		super().__init__()
			
		# 1. Load checkpoint

		# 2. get cfg from wandb save file
		cfg = get_wandb_config(project_name, entity_name, run_id)

		# 3. get module from cfg
		# TODO: check against multiple versions of regressors definition if this works

		# TAPULLO:
		#if "head_in_keys" not in cfg["module"]:
		#	cfg["module"]["head_in_keys"]  = [["embedding", "hq"]]
		#	
		#if "head_out_keys" not in cfg["module"]:
		#	cfg["module"]["head_out_keys"] = [["output","action"]]

		convert_all_keys_tuple(cfg["module"], "_keys")

		#if "heads" in cfg["module"]:
		#	cfg["module"]["heads"] = order_td_modules(cfg["module"]["heads"])

		self.module: pl.LightningModule = hydra.utils.instantiate(cfg["module"])
		#self.module.load_from_checkpoint(ckpt_path)

		if checkpoint_path is not None:
			ckpt_path = find_checkpoint(checkpoint_path)

			sd = torch.load(ckpt_path, weights_only=False)
			
			self.module.load_state_dict(sd['state_dict'], strict=False)

		self.module.freeze()
		self.module.eval()

		# 4. load transforms
		#print('='*10)
		#print("About to instantiate transforms")
		self.transforms = self._init_transforms(cfg["transforms"])

	def _init_transforms(self, cfg_transforms: Dict):

		for name, trsf in cfg_transforms.items():
			if "in_keys" in trsf:
				trsf["in_keys"] 	= convert_keylist_tuple(trsf["in_keys"])
			if "out_keys" in trsf:
				trsf["out_keys"] 	= convert_keylist_tuple(trsf["out_keys"])
			if "_args_" in trsf:
				trsf["_args_"] 		= convert_keylist_tuple(trsf["_args_"])

		trsf_dict = OmegaConf.create({name: cfg_transforms[name] for name in self._ordered_trsf_list if name in cfg_transforms})

		return instantiate_transforms(trsf_dict)
	
	def forward(self, td: TensorDict) -> TensorDict:
		td_trsf = td.unsqueeze(0)
		td_trsf = self.transforms(td_trsf)
		#print(td_trsf[('input', 'qpos')])

		td_out = self.module(td_trsf).squeeze()
		
		td.set("action", td_out[("output", "action")])
		return td