import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import cv2

import hydra
import omegaconf
from omegaconf import DictConfig, OmegaConf
from babybotreprise.utils import get_scene_name
import babybotreprise as bbr
import os
import gc
import re
from tqdm import tqdm
from babybotreprise.analysis import DataStoring


from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

from torchrl.data import ReplayBuffer, SamplerWithoutReplacement
from tensordict import TensorDict
from functools import partial
import logging


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMBEDDING_SIZE = 64
IMG_H, IMG_W = 64, 64


class VisionEncodingComputation():
	SCENE_RE = re.compile(
		r".*?_s(?P<s>[^_]+)_w(?P<w>(?:[^_]+(?:_[^_]+){0,4})?)_fp(?P<fp>[^_]+)_jp(?P<jp>[^_]+)_np(?P<np>[^_]+)_tp(?P<tp>[^_]+)_sp(?P<sp>[^_]+)_fs(?P<fs>[^_]+)_mp(?P<mp>[^_]+)_h(?P<h>[^_]+)"
	)

	PPC_SIZE = {
		"actuation": 88,
		"limits": 47,
		"qpos": 47,
		"torque": 63,
		"qvel": 47
	}

	def __init__(self, img_encoders, img_key, ppc_key, step_key):
		self.img_encoders = img_encoders
		self.img_key = img_key
		self.ppc_key = ppc_key
		self.step_key = step_key

	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str):
		"""Return a dict containing the processed data to be stored
		
		Each data entry should have the angle distance of each hand from 
		ipsilateral and contralateral eye
		"""
		#print(batch_td["step_count"].squeeze().tolist())
		out = {"traj_idx": [traj_idx]*len(batch_td), "step": batch_td["step_count"].squeeze().tolist()}

		batch_td = batch_td.to(device=DEVICE)

		match = self.SCENE_RE.match(scene_name)
		if match is not None:
			out.update({k: [v] * len(batch_td) for k, v in match.groupdict().items()})

		imgs = extract_trajectory_images(batch_td, self.img_key, self.step_key)          # (T,C,H,W) float [0,1]
		qpos = extract_trajectory_proprioception(batch_td, self.ppc_key, self.step_key)
		num_joints = qpos.shape[-1]

		h = self.img_encoders(imgs)
		enc_len = h.shape[-1]

		out.update({f"emb_{el}": h[:,el].tolist() for el in range(enc_len)})

		out.update({f"joint_{j}": qpos[:,j].tolist() for j in range(num_joints)})

	
		return out

# ------------------------------------------------------------------
# 1. Encoders
# ------------------------------------------------------------------


def make_random_encoder(encoder_cls, **kwargs) -> nn.Module:
	"""Frozen, randomly-initialized encoder; no pretrained weights."""

	model = encoder_cls(**kwargs).to(DEVICE)
	fake_image = torch.zeros((1, 3, IMG_H, IMG_H), device=DEVICE)
	model.eval()
	model(fake_image) # Init lazy modules

	for p in model.parameters():
		p.requires_grad_(False)
	return model

# ------------------------------------------------------------------
# 3. Buffer -> ordered trajectory tensor
#    Adjust this if your TorchRL buffer/storage API differs.
# ------------------------------------------------------------------

def extract_trajectory_images(buffer, image_key="image", step_key="step") -> torch.Tensor:
	"""
	Reads out one full trajectory in temporal order from a single-trajectory buffer.
	"""
	td = buffer[:]  # full storage as a TensorDict
	if step_key in td.keys():
		order = torch.argsort(td[step_key].reshape(-1))
		td = td[order]

	imgs = td[image_key]
	is_int = imgs.dtype == torch.uint8
	imgs = imgs.float()
	if imgs.shape[-1] == 3:              # (T, H, W, C) -> (T, C, H, W)
		imgs = imgs.permute(0, 3, 1, 2)
	if is_int:                 # uint8 -> [0,1]
		imgs = imgs / 255.0
	return imgs.contiguous()

def extract_trajectory_proprioception(buffer, ppc_key="qpos", step_key="step") -> torch.Tensor:
	td = buffer[:]  # full storage as a TensorDict
	if step_key in td.keys():
		order = torch.argsort(td[step_key].reshape(-1))
		td = td[order]

	ppc = td[ppc_key]

	return ppc
# ------------------------------------------------------------------
# 4. Per-trajectory / per-dataset aggregation
# ------------------------------------------------------------------

#def compute_trajectory_stability(buffer, encoders: dict, image_key="image", step_key="step") -> dict:
#	imgs = extract_trajectory_images(buffer, image_key, step_key)          # (T,C,H,W) float [0,1]
#	imgs_uint8 = (imgs.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)  # (T,H,W,C)
#
#	out = {"n_frames": imgs.shape[0]}
#
#	for name, (encoder, preprocess) in encoders.items():
#		cos_dist, l2_dist = embedding_frame_distances(imgs, encoder, preprocess=preprocess)
#		out[f"{name}_mean_cos_dist"] = cos_dist.mean()
#		out[f"{name}_median_cos_dist"] = np.median(cos_dist)
#		out[f"{name}_mean_l2_dist"] = l2_dist.mean()
#
#	flow_mag = optical_flow_magnitudes(imgs_uint8)
#	out["mean_flow_mag"] = flow_mag.mean()
#	out["median_flow_mag"] = np.median(flow_mag)
#	out["std_flow_mag"] = flow_mag.std()
#
#	return out
#

BATCH_SIZE = 512

@hydra.main(version_base="1.3.2", config_path="./config", config_name="vision_diversity")
def main(cfg: DictConfig):
	file_dir = os.path.dirname(os.path.abspath(__file__))

	if "scene_name" in cfg and cfg.scene_name is not None:
		scene_name_list = [cfg.scene_name]
		save_name = cfg.scene_name
	else:
		scene_name_list, save_name = get_scene_name(datadir=cfg.datadir, **dict(cfg.scene_params))

	dirpath = cfg.datadir


	encoders = {
			"CNN": (make_random_encoder(
				bbr.training.nets.VisionEncoder,
				
				input_channels = 3,
				embedding_size = EMBEDDING_SIZE,
				hidden_channels = [16,32,64],

				activation_fn = None,
				normalization = None,
				dropout = None,
				conv_block = partial(
					bbr.training.nets.ResBlock,
					stride=2,
					padding_mode="reflect",
					activation_fn = torch.nn.GELU,
					resnet_version = 'D',
					normalization=partial(
						torch.nn.GroupNorm,
						num_groups=8
					)
				)
			), 
			None),
			# "dinov2": (load_dinov2(), preprocess_for_dino),  # uncomment if you want the comparison
		}
	
	storage_datapath = OmegaConf.select(cfg, "collect.datapath", default=None)

	if storage_datapath:
		logging.info(f"Storing trajectory at {storage_datapath}")


	vision_consistency_computer = VisionEncodingComputation(encoders["CNN"][0], "eye_left", "qpos", "step_count")

	with DataStoring(storage_datapath, vision_consistency_computer) as storage:

		for traj_idx in tqdm(range(len(scene_name_list)), desc="Reading Dataset", unit="Trajectory"):

			scene_name = scene_name_list[traj_idx]

			scenepath = os.path.join(dirpath, scene_name)

			hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
			with initialize(version_base="1.3.2", config_path=os.path.relpath(scenepath, file_dir), job_name="config"):
				cfg_env = compose(config_name="config")

			assert os.path.exists(scenepath), f"Directory {scenepath} does not exist"

			extract_proprio_transform = bbr.training.transforms.ExtractProprioTransform(
				in_keys=["observation"],
				out_keys=["actuation","limits","qpos","torque","qvel"],
				out_keys_lengths=[88, 47, 47, 63, 47]
			)
			buffer: ReplayBuffer = hydra.utils.instantiate(cfg_env.buffer, batch_size=BATCH_SIZE, transform=extract_proprio_transform, pin_memory=True)

			#logging.info(f"Loading from {scenepath}")
			buffer.load(scenepath)

			buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))

			storage.add(buffer[:], traj_idx, scene_name)

			# Delete dangling references to avoid OOM
			buffer.empty()
			del buffer
			del extract_proprio_transform
			gc.collect()

	logging.info("Collected all trajectories")


# ------------------------------------------------------------------
# Usage sketch
# ------------------------------------------------------------------
if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()