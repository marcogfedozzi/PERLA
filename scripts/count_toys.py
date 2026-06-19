import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
import numpy as np
import babybotreprise as bbr
import hydra
from omegaconf import DictConfig, open_dict, OmegaConf
import omegaconf
import lightning as pl
import os
from collections import OrderedDict
from tensordict import TensorDict
from babybotreprise.training.utils import ObjectVisibleChecker
from typing import Dict
from numpy.typing import NDArray
from scipy import stats
from collections import defaultdict
from functools import partial

def convert_keylist_tuple(key_list):
	return [convert_key_tuple(v) for v in key_list]
	
def convert_key_tuple(maybe_key_list):
	return "${{tuple:{}}}".format(", ".join(map(str, maybe_key_list))) if not isinstance(maybe_key_list, str) else maybe_key_list


def rates(rates_canalizing, rates_agnostic, target_name="Hand and Toy"):
	# 1. Binarize the data: True if the hand appeared > 0 times in the trajectory
	can_has_hand = (np.array(rates_canalizing) > 0)
	agn_has_hand = (np.array(rates_agnostic) > 0)

	# 2. Tally the counts for the 2x2 table
	can_yes, can_no = can_has_hand.sum(), (~can_has_hand).sum()
	agn_yes, agn_no = agn_has_hand.sum(), (~agn_has_hand).sum()

	contingency_table = np.array([
		[can_yes, can_no],
		[agn_yes, agn_no]
	])

	# 3. Run the Chi-Square Test
	chi2_stat, p_val, dof, expected = stats.chi2_contingency(contingency_table)

	print(f"Canalizing trajs with {target_name}: {can_yes} / {len(can_has_hand)} ({(can_yes/len(can_has_hand))*100:.1f}%)")
	print(f"Agnostic trajs with {target_name}:   {agn_yes} / {len(agn_has_hand)} ({(agn_yes/len(agn_has_hand))*100:.1f}%)")
	print("-" * 40)
	print(f"Chi-Square Stat (Z) = {chi2_stat:.2f}")
	print(f"p-value             = {p_val:.2e}")

def analyze_visibility_differences(rates_canalizing, rates_agnostic, target_name="Hand and Toy"):
	"""
	rates_canalizing: List or 1D numpy array of visibility proportions per trajectory [0.0 to 1.0]
	rates_agnostic: List or 1D numpy array of visibility proportions per trajectory [0.0 to 1.0]
	"""
	
	# 1. Descriptive Statistics (Medians and Interquartile Ranges are best for non-parametric data)
	med_can = np.median(rates_canalizing)
	iqr_can = np.percentile(rates_canalizing, 75) - np.percentile(rates_canalizing, 25)
	
	med_agn = np.median(rates_agnostic)
	iqr_agn = np.percentile(rates_agnostic, 75) - np.percentile(rates_agnostic, 25)
	
	# 2. The Statistical Test
	stat, p_val = stats.mannwhitneyu(rates_canalizing, rates_agnostic, alternative='two-sided')
	
	# 3. Calculate Effect Size (Rank-Biserial Correlation)
	# This tells the reviewer HOW BIG the difference is, not just that it exists.
	n1, n2 = len(rates_canalizing), len(rates_agnostic)
	effect_size = 1 - (2 * stat) / (n1 * n2)
	
	# 4. Print Paper-Ready Results
	print(f"=== Visibility Analysis: {target_name} ===")
	print(f"Canalizing (N={n1} trajs): Median = {med_can:.5f} (IQR: {iqr_can:.5f})")
	print(f"Agnostic   (N={n2} trajs): Median = {med_agn:.5f} (IQR: {iqr_agn:.5f})")
	print("-" * 40)
	print(f"Mann-Whitney U stat = {stat:.1f}")
	print(f"p-value             = {p_val:.2e}")
	print(f"Effect Size (r)     = {abs(effect_size):.3f} (0.1=Small, 0.3=Medium, 0.5=Large)")
	print("=" * 40)

def analyze_visibility_means(rates_canalizing, rates_agnostic, target_name="Hand"):
	"""
	rates_canalizing: List or 1D numpy array of visibility proportions per trajectory [0.0 to 1.0]
	rates_agnostic: List or 1D numpy array of visibility proportions per trajectory [0.0 to 1.0]
	"""
	
	# 1. Calculate Means and Standard Deviations
	mean_can = np.mean(rates_canalizing)
	std_can = np.std(rates_canalizing)
	
	mean_agn = np.mean(rates_agnostic)
	std_agn = np.std(rates_agnostic)
	
	# 2. Welch's T-Test (equal_var=False handles the different spreads perfectly)
	stat, p_val = stats.ttest_ind(rates_canalizing, rates_agnostic, equal_var=False)
	
	# 3. Calculate Cohen's d for Effect Size (Difference in means / pooled std)
	pooled_std = np.sqrt(((len(rates_canalizing)-1)*std_can**2 + (len(rates_agnostic)-1)*std_agn**2) / (len(rates_canalizing) + len(rates_agnostic) - 2))
	effect_size = (mean_can - mean_agn) / (pooled_std + 1e-8)

	# 4. Chance of appearance
	chance_can = (rates_canalizing > 0).mean() * 100
	chance_agn = (rates_agnostic > 0).mean() * 100
	
	# 4. Print Results
	print(f"=== Visibility Analysis (Means): {target_name} ===")
	print(f"Canalizing (N={len(rates_canalizing)} trajs): Mean = {mean_can:.3f} (Std: {std_can:.3f}) [Appearance chance: {chance_can:.3f}%]")
	print(f"Agnostic   (N={len(rates_agnostic)} trajs): Mean = {mean_agn:.3f} (Std: {std_agn:.3f}) [Appearance chance: {chance_agn:.3f}%]")
	print("-" * 40)
	print(f"Welch's t-stat  = {stat:.2f}")
	print(f"p-value         = {p_val:.2e}")
	print(f"Cohen's d       = {abs(effect_size):.2f} (0.2=Small, 0.5=Medium, 0.8=Large)")
	print("=" * 40)

@hydra.main(version_base="1.3.2", config_path="./config", config_name="count_toys")
def main(cfg: DictConfig):

	use_test = True
	batch_size = 512
	num_batches = 128 # 64
	datamodule_seed = 42
	t_size = 128 # 64

	weights = {
		"canalized": [1,0,0,0,0],
		"agnostic": [0,0,1,0,0],
	}

	d = defaultdict(dict)

	# 1. Load the module
	module_cfg = bbr.training.utils.get_wandb_config(cfg.project_name, cfg.entity_name, cfg.run_id)
	module_cfg = OmegaConf.create(module_cfg)

	pl.seed_everything(module_cfg.seed)

	# modify load_path and data_path to point to the data in this dir tree, even if they were collected in a different system

	def redirect_path(path: str):
		project_name = os.path.basename(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
		if project_name in path:
			relative_path = path.split(project_name)[-1].lstrip(os.sep)
			# Find project root by looking for the scripts directory parent
			current_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
			return os.path.join(current_root, relative_path)
		return path

	if module_cfg.module.load_path is not None:
		module_cfg.module.load_path = redirect_path(module_cfg.module.load_path)
	module_cfg.datamodule.datapath = redirect_path(module_cfg.datamodule.datapath)

	# --- Module --- #

	module_cfg.module.embedding_key = convert_key_tuple(module_cfg.module.embedding_key)
	module_cfg.module.heads.toy_head.in_keys = convert_key_tuple(module_cfg.module.heads.toy_head.in_keys)
	module_cfg.module.heads.toy_head.out_keys = convert_key_tuple(module_cfg.module.heads.toy_head.out_keys)

	module_cfg.module._target_ = module_cfg.module._target_.replace('Toy2DRegressor', 'Pos2DRegressor')

	# print(OmegaConf.to_yaml(module_cfg.module))

	# print(module_cfg.module.heads.toy_head)

	module: pl.LightningModule = hydra.utils.instantiate(module_cfg.module)
	ckpt_path = bbr.training.utils.find_checkpoint(os.path.join(cfg.load_path, cfg.run_id, "checkpoints"))

	if cfg.pretrained:
		sd = torch.load(ckpt_path, weights_only=False)
		module.load_state_dict(sd['state_dict'])
	module = module.to(device="cuda")

	# print(module.modules())
	# print(module.module["backbone"]["vis_encoder"].layers[-1])
	
	#module.freeze() # maybe I should not freeze if I want the grads backprop

	# --- Datamodule --- #
	# Hack to convert keys bask into tuples, will need to find a better way to handle this

	trsf_dict = OrderedDict()
	ordered_trsf_list = [
		#"to_device", # stay on cpu
		"rename_transform_vis_target", 
		"rename_transform_vis",
		"select_transform",
		"to_tensor_image",
		"double_to_float_transform"
	]

	for name, trsf in module_cfg.transforms.items():
		try:
			if "in_keys" in trsf:
				trsf.in_keys = convert_keylist_tuple(trsf.in_keys)
			if "out_keys" in trsf:
				trsf.out_keys = convert_keylist_tuple(trsf.out_keys)
			
			if "_args_" in trsf:
				trsf._args_ = convert_keylist_tuple(trsf._args_)
		except omegaconf.errors.ConfigAttributeError:
			pass

	trsf_dict = OmegaConf.create({name: module_cfg.transforms[name] for name in ordered_trsf_list})
	#print(OmegaConf.to_yaml(trsf_dict))
	transforms = bbr.training.utils.instantiate_transforms(trsf_dict)

	module_cfg.datamodule.scene_params.seed 		= convert_key_tuple(module_cfg.datamodule.scene_params.seed)
	module_cfg.datamodule.val_scene_params.seed 	= convert_key_tuple(module_cfg.datamodule.val_scene_params.seed)
	#module_cfg.datamodule.test_scene_params.seed 	= convert_key_tuple(module_cfg.datamodule.test_scene_params.seed)
	module_cfg.datamodule.test_scene_params.seed 	= convert_key_tuple((186,299))

	if use_test:
		train_size = 1
		test_size = t_size
		
		module_cfg.datamodule.test_replay_buffer_params.sample_from_all=False
		module_cfg.datamodule.test_replay_buffer_params.num_buffer_sampled=1
	else:
		train_size = t_size
		test_size = 1
		
		module_cfg.datamodule.train_replay_buffer_params.sample_from_all=False
		module_cfg.datamodule.train_replay_buffer_params.num_buffer_sampled=1

	for w_name, w in weights.items():


		module_cfg.datamodule.test_scene_params.weights = w

		datamodule: pl.LightningDataModule  = hydra.utils.instantiate(module_cfg.datamodule, transforms=transforms, 
																train_size=train_size, val_size=1, test_size=test_size, 
																batch_size=batch_size, seed=datamodule_seed,
																sample_weights_table=None)
		#print(datamodule.test_scene_names)

		# NOTE: use test dataloader
		datamodule.prepare_data()
		if use_test:
			datamodule.setup('test')
			dl = datamodule.test_dataloader()

		else:
			datamodule.setup('fit')
			dl = datamodule.train_dataloader()

		# print("---")
		# print(batch_td)


		tot_toy_in_view = np.zeros(t_size)
		tot_hand_in_view = np.zeros(t_size)
		tot_hand_n_toy_in_view = np.zeros(t_size)
		tot_hand_n_notoy_in_view = np.zeros(t_size)
		tot_nohand_n_toy_in_view = np.zeros(t_size)

		# --- Sampling --- #

		_exit = False
		tot_len = 0
		batch_len = 0
		

		sampled = set()

		for batch_idx, batch_td in enumerate(dl):
			if len(sampled) >= num_batches:
				break
			if _exit:
				break

			buffer_id = batch_td["index", "buffer_ids"][0]

			if buffer_id in sampled or dl.sampler._samplers[buffer_id].ran_out: # skip if already completely sampled
				sampled.add(buffer_id)
				continue
			
			tot_len += len(batch_td)

			batch_td: TensorDict
			batch_td = batch_td.to(device="cuda")
			
			module.zero_grad()
			
			# 1. Forward pass
			batch_td = module(batch_td) 

			# --- Get hand 2D XPOS --- #
			vis_checker = ObjectVisibleChecker(fovy=60, angle_threshold=30, 
				heading=[1.0, 0.0, 0.0], front_plane_distance=0.02,
				img_h = 64, img_w = 64
			)

			hand_3d_pos = batch_td["eef", "left_hand", "xpos"]
			eye_pos = batch_td["eef", "left_eye", "xpos"]
			eye_quat = batch_td["eef", "left_eye", "xquat"]

			vis_checker.target_pos = hand_3d_pos
			vis_checker.eye_pos = eye_pos
			vis_checker.eye_quat = eye_quat

			vis_checker.compute_plane_projection()
			vis_checker.compute_mask()

			hand_2d_pos = vis_checker.normalized_target_pos_2d # for similarity with toy pos, I could return non norm
			hand_mask = vis_checker.mask
			#print(hand_2d_pos)
			tot_hand_in_view[buffer_id] += hand_mask.int().sum().detach().cpu().item()
			tot_toy_in_view[buffer_id] += batch_td["mask"].int().sum().detach().cpu().item()

			# --- Plot HMP --- #

			hand_n_toy_mask = hand_mask.logical_and(batch_td["mask"])
			hand_n_notoy_mask = hand_mask.logical_and(batch_td["mask"].logical_not())
			nohand_n_toy_mask = (hand_mask.logical_not()).logical_and(batch_td["mask"])

			# Plot imgs with objects AND hands visible
			num_hnt = hand_n_toy_mask.int().sum().detach().cpu().item()
			num_hnnot = hand_n_notoy_mask.int().sum().detach().cpu().item()
			num_nohnt = nohand_n_toy_mask.int().sum().detach().cpu().item()

			tot_hand_n_toy_in_view[buffer_id] += num_hnt
			tot_hand_n_notoy_in_view[buffer_id] += num_hnnot
			tot_nohand_n_toy_in_view[buffer_id] += num_nohnt

		print(f"Frac toy in view: {tot_toy_in_view.sum() / tot_len}")
		print(f"Frac hand in view: {tot_hand_in_view.sum() / tot_len}")
		print(f"Frac hand n toy in view: {tot_hand_n_toy_in_view.sum() / tot_len}")
		
		#print(f"Weight {w}")
		#print(f"Batch size: {batch_size}")
		#print(f"Toy in view: {tot_toy_in_view.mean()} +- {tot_toy_in_view.std()}")
		#print(f"Hand in view: {tot_hand_in_view.mean()} +- {tot_hand_in_view.std()}")
		#print(f"Hand&Toy in view: {tot_hand_n_toy_in_view.mean()} +- {tot_hand_n_toy_in_view.std()}")
		#print(f"Hand&NoToy in view: {tot_hand_n_notoy_in_view.mean()} +- {tot_hand_n_notoy_in_view.std()}")
		#print(f"NoHand&NToy in view: {tot_nohand_n_toy_in_view.mean()} +- {tot_nohand_n_toy_in_view.std()}")
		#print('-'*10)

		d["fraction_toy_in_view"][w_name] = tot_toy_in_view/batch_size
		d["fraction_hand_in_view"][w_name] = tot_hand_in_view/batch_size
		d["fraction_hand_n_toy_in_view"][w_name] = tot_hand_n_toy_in_view/batch_size
		d["fraction_hand_n_notoy_in_view"][w_name] = tot_hand_n_notoy_in_view/batch_size
		d["fraction_nohand_n_toy_in_view"][w_name] = tot_nohand_n_toy_in_view/batch_size


	for k, v in d.items():
		tname = ' '.join(k.split('_')).capitalize()

		rates(rates_canalizing=v["canalized"], rates_agnostic=v["agnostic"], target_name=tname)
		analyze_visibility_differences(rates_canalizing=v["canalized"], rates_agnostic=v["agnostic"], target_name=tname)
		analyze_visibility_means(rates_canalizing=v["canalized"], rates_agnostic=v["agnostic"], target_name=tname)

		print('-'*10)
		print('\n')
	
	"""
	for s_name, count in d.items():

		x_data = count[list(weights.keys())[0]]
		y_data = count[list(weights.keys())[1]]
		
		r_val, p_val = stats.pearsonr(x_data, y_data)
		
		# Generate standard significance asterisks
		if p_val < 0.001:
			stars = "***"
		elif p_val < 0.01:
			stars = "**"
		elif p_val < 0.05:
			stars = "*"
		else:
			stars = "ns" # Not significant

		print(f"{s_name}")
		print(f"Averages: {x_data.mean()} +-{x_data.std()} v {y_data.mean()} +-{y_data.std()}")
		print(f"Correlation: {r_val} {stars} ({p_val})")
	"""

if __name__ == "__main__":

	bbr.utils.register_resolvers()

	main()