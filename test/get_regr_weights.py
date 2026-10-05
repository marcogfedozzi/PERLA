"""Return the mean, loc, and weights of a given param in a list of trajectories.

Useful to do noralize or weight a regression training.
"""

import arche

import torch
import os
from hydra import compose, initialize

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
import hydra

import tqdm

from functools import partial
from arche.utils import get_scene_name
from omegaconf import DictConfig
import logging
import gc

# NOTE on actions:
# only the actuators controlled by the reflexes are present in the stored actions
# while the proprioception contains all the joints.
# The two can be mapped using the qpos_ids in the active_joints dictionary (for qpos)
# and "actuator_ids" for the actions

LABEL = ("toy", "xpos")

def compute_weights(all_targets, mode="inv_std", var_floor=1e-4, max_weight_ratio=15.0, weight_map = None):
	"""
	all_targets: (N_total, n_joints) tensor, ALL timesteps from the training set
				 flattened together (ignore temporal/episode structure here).
	mode: "inv_std" (milder, recommended starting point) or "inv_var" (more aggressive).
	var_floor: minimum variance before inversion, to avoid huge weights on
			   near-dead/noise-only joints.
	max_weight_ratio: clip so max(weight)/min(weight) doesn't exceed this,
			   after flooring — a second safety net against runaway weighting.
	"""
	print("Action 95 quartile ", torch.quantile(all_targets, q=0.95, dim=0), " ", torch.quantile(all_targets, q=0.05, dim=0))
	var = all_targets.var(dim=0, unbiased=True)          # (n_joints,)
	print(var)
	var_clamped = torch.clamp(var, min=var_floor)

	if mode == "inv_std":
		raw_weights = 1.0 / torch.sqrt(var_clamped)
	elif mode == "inv_var":
		raw_weights = 1.0 / var_clamped
	else:
		raise ValueError(mode)

	if weight_map is None:
		weight_map = torch.full_like(raw_weights, 1.0)



	# clip the ratio between max and min weight
	min_w, max_w = raw_weights.min(), raw_weights.max()
	if max_w / min_w > max_weight_ratio:
		allowed_max = min_w * max_weight_ratio
		raw_weights = torch.clamp(raw_weights, max=allowed_max)
		
	raw_weights *= weight_map

	# normalize so mean weight = 1 -> overall loss scale/learning rate stays comparable
	# to what you had with unweighted MSE
	weights = raw_weights / raw_weights.mean()
	return weights  # (n_joints,)



@hydra.main(version_base="1.3.2", config_path="./config", config_name="dataset_read")
def main(cfg: DictConfig):
	file_dir = os.path.dirname(os.path.abspath(__file__))

	if "scene_name" in cfg and cfg.scene_name is not None:
		scene_name_list = [cfg.scene_name]
		save_name = cfg.scene_name
	else:
		scene_name_list, save_name = get_scene_name(datadir=cfg.datadir, **dict(cfg.scene_params))

	print(len(scene_name_list))

	if isinstance(scene_name_list, str):
		scene_name_list = [scene_name_list]


	param_list = []

	from tqdm import tqdm

	with tqdm(total=len(scene_name_list), desc="Scene num") as scene_pbar:
		for scene_idx, scene_name in enumerate(scene_name_list):
			#print(scene_idx)

			dirpath = os.path.join(file_dir, "..",  cfg.datadir)

			scenepath = os.path.join(dirpath, scene_name)

			hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
			with initialize(version_base="1.3.2", config_path=os.path.relpath(scenepath, file_dir), job_name="config"):
				cfg_env = compose(config_name="config")

			
			assert os.path.exists(scenepath), f"Directory {scenepath} does not exist"

			# aux_data = torch.load(os.path.join(dirpath, "aux_data.pt"))

			# Load using the same replay buffer used for dumping

			buffer: ReplayBuffer = hydra.utils.instantiate(cfg_env.buffer, batch_size=1)

			is_tmpdir = False

			#logging.info(f"Loading from {scenepath}")
			buffer.load(scenepath)

			buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))
			buffer._batch_size = len(buffer) # return all in a single pass

			param = next(buffer.__iter__())[LABEL].detach().cpu()
			#actions = next(buffer.__iter__())["action"].detach().cpu()
			#actions = buffer[:].detach().cpu().copy()

			param_list.append(param)

			scene_pbar.update()

			buffer.empty()
			del buffer
			gc.collect()

	all_param = torch.cat(param_list, dim=0)
	print(all_param.shape)

	"""
	weight_map = torch.asarray([
		0.1, 0.1, 0.1, # hip
		1, 1, 1, # head
		5, 5, 5, # eye l
		5, 5, 5, # eye r
		1, 1, 1, 1, # r arm
		0.5, 0.5, 0.5, 0.1, # r hand
		1, 1, 1, 1, # l arm
		0.5, 0.5, 0.5, 0.1, # l hand,
		0.5, 0.5, 0.5, 0.5, # r leg
		0.1, 0.1, 0.1, 0.1, # r foot
		0.5, 0.5, 0.5, 0.5, # l leg
		0.1, 0.1, 0.1, 0.1, # l foot
	])
	"""
	# vvv Action Only vvv
	#weight_map = torch.asarray([
	#	0.1, 0.1, 0.1, # hip
	#	1, 1, 1, # head
	#	1, 1, 1, # eye l
	#	1, 1, 1, # eye r
	#	1, 1, 1, 1, # r arm
	#	0.5, 0.5, 0.5, 0.1, # r hand
	#	1, 1, 1, 1, # l arm
	#	0.5, 0.5, 0.5, 0.1, # l hand,
	#	0.1, 0.1, 0.1, 0.1, # r leg
	#	0.1, 0.1, 0.1, 0.1, # r foot
	#	0.1, 0.1, 0.1, 0.1, # l leg
	#	0.1, 0.1, 0.1, 0.1, # l foot
	#])

	print("Mean: ", all_param.mean(dim=0))
	print("Std: ", all_param.std(dim=0))

	print(compute_weights(all_param, mode="inv_std", var_floor=1e-4, max_weight_ratio=10, weight_map=None)) #weight_map))


if __name__ == "__main__":
	arche.utils.register_resolvers()
	main()