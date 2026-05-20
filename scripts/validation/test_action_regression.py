
import os
import math
import logging
from collections import OrderedDict

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

import hydra
from omegaconf import DictConfig, OmegaConf
import omegaconf
import lightning as pl

import babybotreprise as bbr
from babybotreprise.training.utils import ObjectVisibleChecker

# =========================================================================
# CONFIGURATION
# =========================================================================
RUN_DICT = {
	"Contrastive_Multi":     	["93ad7370", "bf498c42", "d7f65f85", "d4539349", "49ba8d97"],	# faabe27f
	"JEPA_Contrastive":         ["ef8848fd", "01e8e7c4", "25938f6e", "cffaa69b", "47921a6d"], 	# d92da750
	"JEPA_MSE": 				["51afd13c", "239d26ad", "aafb260c", "77cda217", "653f4d14"],	# 266a7eb7
	"JEPA_MSE_Contrastive":		["e55f7f21", "ea406de5", "917d5374", "4e0eeb5f", "3bf8342c"] 	# 
	
}


TEST_SIZE = 32 #128 # number of test scenes
BATCH_SIZE = 2048
DATA_SEED = 42
_w_type = "attn" #  "none", "attn", "rand_multi"

if _w_type == "none":
	WEIGHTS = None 

elif _w_type == "attn":
	WEIGHTS = [1,0,0,0,0]

elif _w_type == "rand_multi":
	WEIGHTS = [0,0,1,0,0]


def convert_keylist_tuple(key_list):
	return [convert_key_tuple(v) for v in key_list]
	
def convert_key_tuple(maybe_key_list):
	return "${{tuple:{}}}".format(", ".join(map(str, maybe_key_list))) if not isinstance(maybe_key_list, str) else maybe_key_list


def redirect_path(path: str):
	project_name = os.path.basename(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
	if project_name in path:
		relative_path = path.split(project_name)[-1].lstrip(os.sep)
		# Find project root by looking for the scripts directory parent
		current_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
		return os.path.join(current_root, relative_path)
	return path


@hydra.main(version_base="1.3.2", config_path="../config", config_name="cam")
def main(cfg: DictConfig):
	
	for run_type, run_ids in RUN_DICT.items():
		logging.info(f"Loading datamodule from first run_id: {run_ids[0]}")
		base_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, run_ids[0])
		base_cfg = OmegaConf.create(base_cfg)

		pl.seed_everything(base_cfg.seed)

		trsf_dict = OrderedDict()
		ordered_trsf_list = [
			#"to_device", # stay on cpu
			"rename_transform_vis_target", 
			"rename_transform_vis",
			"select_transform",
			"to_tensor_image",
			"double_to_float_transform"
		]

		for name, trsf in base_cfg.transforms.items():
			try:
				if "in_keys" in trsf:
					trsf.in_keys = convert_keylist_tuple(trsf.in_keys)
				if "out_keys" in trsf:
					trsf.out_keys = convert_keylist_tuple(trsf.out_keys)
				
				if "_args_" in trsf:
					trsf._args_ = convert_keylist_tuple(trsf._args_)
			except omegaconf.errors.ConfigAttributeError:
				pass

		trsf_dict = OmegaConf.create({name: base_cfg.transforms[name] for name in ordered_trsf_list})
		#print(OmegaConf.to_yaml(trsf_dict))
		transforms = bbr.training.utils.instantiate_transforms(trsf_dict)

		base_cfg.datamodule.scene_params.seed 		= convert_key_tuple(base_cfg.datamodule.scene_params.seed)
		base_cfg.datamodule.val_scene_params.seed 	= convert_key_tuple(base_cfg.datamodule.val_scene_params.seed)
		base_cfg.datamodule.test_scene_params.seed 	= convert_key_tuple(base_cfg.datamodule.test_scene_params.seed)

		base_cfg.datamodule.test_scene_params.weights = WEIGHTS

		# Init Datamodule
		logging.info("Loading data")
		datamodule: pl.LightningDataModule = hydra.utils.instantiate(base_cfg.datamodule, transforms=transforms, 
															train_size=1, val_size=1, test_size=TEST_SIZE, 
															batch_size=BATCH_SIZE, seed=DATA_SEED)
		datamodule.prepare_data()
		datamodule.setup('test')

		logging.info("Data loaded")

		dl = datamodule.test_dataloader()
		test_loss = []

		for r_idx, run_id in enumerate(run_ids):
			logging.info(f"Processing {run_type} | Run ID: {run_id}")
			dl = datamodule.test_dataloader()
			
			# 1. Load configuration and model
			module_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, run_id)
			module_cfg = OmegaConf.create(module_cfg)
			pl.seed_everything(module_cfg.seed)

			# --- Module CFG patch --- #

			if module_cfg.module.load_path is not None:
				module_cfg.module.load_path = redirect_path(module_cfg.module.load_path)
			module_cfg.datamodule.datapath = redirect_path(module_cfg.datamodule.datapath)

			# --- Module --- #

			module_cfg.module.embedding_key = convert_key_tuple(module_cfg.module.embedding_key)
			module_cfg.module.heads.toy_head.in_keys = convert_key_tuple(module_cfg.module.heads.toy_head.in_keys)
			module_cfg.module.heads.toy_head.out_keys = convert_key_tuple(module_cfg.module.heads.toy_head.out_keys)

			#module_cfg.module._target_ = module_cfg.module._target_.replace('Toy2DRegressor', 'Pos2DRegressor')
			
			# Init Model
			module: pl.LightningModule = hydra.utils.instantiate(module_cfg.module)
			ckpt_path = bbr.training.utils.find_checkpoint(os.path.join(cfg.load_path, run_id, "checkpoints"))
			
			if "Random_Init" not in run_type: # Only load weights if it's not the random baseline
				sd = torch.load(ckpt_path, weights_only=False)
				module.load_state_dict(sd['state_dict'])
				
			module = module.to(device="cuda")
			module.eval() # Set to eval mode!

			for b_idx, batch_td in enumerate(dl):
				batch_td = batch_td.to(device="cuda")

				batch_td = module(batch_td).detach().cpu()

				if batch_td["mask"].int().sum() == 0:
					continue

				out  = batch_td["output", "action"]
				tgt  = batch_td["input",  "action"]


				test_loss.append(torch.nn.functional.mse_loss(out, tgt, reduction="mean"))

				if dl.ran_out:
					break

		test_loss = np.array(test_loss)

		logging.info("="*50)
		logging.info(f"{run_type} Test loss statistics")
		logging.info("-"*50)

		logging.info(f"Mean: {test_loss.mean()}")
		logging.info(f"Std:  {test_loss.std()}")
		logging.info("="*50)


if __name__ == "__main__":
	bbr.utils.register_resolvers()

	main()