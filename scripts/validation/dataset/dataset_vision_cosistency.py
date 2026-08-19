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


class VisionConsistencyComputation():
	SCENE_RE = re.compile(
		r".*?_s(?P<s>[^_]+)_w(?P<w>(?:[^_]+(?:_[^_]+){0,4})?)_fp(?P<fp>[^_]+)_jp(?P<jp>[^_]+)_np(?P<np>[^_]+)_tp(?P<tp>[^_]+)_sp(?P<sp>[^_]+)_fs(?P<fs>[^_]+)_mp(?P<mp>[^_]+)_h(?P<h>[^_]+)"
	)

	def __init__(self, img_encoders, img_key, step_key):
		self.img_encoders = img_encoders
		self.img_key = img_key
		self.step_key = step_key

	def __call__(self, batch_td: TensorDict, traj_idx: int, scene_name: str):
		"""Return a dict containing the processed data to be stored
		
		Each data entry should have the angle distance of each hand from 
		ipsilateral and contralateral eye
		"""
		#print(batch_td["step_count"].squeeze().tolist())
		out = {"traj_idx": [traj_idx]*(len(batch_td)-1), "step": batch_td["step_count"][1:].squeeze().tolist()}

		match = self.SCENE_RE.match(scene_name)
		if match is not None:
			out.update({k: [v] * (len(batch_td)-1) for k, v in match.groupdict().items()})

		imgs = extract_trajectory_images(batch_td, self.img_key, self.step_key)          # (T,C,H,W) float [0,1]
		imgs_uint8 = (imgs.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)  # (T,H,W,C)
	
		for name, (encoder, preprocess) in self.img_encoders.items():
			cos_dist, l2_dist = embedding_frame_distances(imgs, encoder, preprocess=preprocess)
			out[f"{name}_cos_dist"] = cos_dist
			out[f"{name}_l2_dist"] = l2_dist
	
		flow_mag = optical_flow_magnitudes(imgs_uint8)
		out["flow_mag"] = flow_mag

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


def load_dinov2(device=DEVICE) -> nn.Module:
	"""Optional comparison encoder. Requires internet access for torch.hub."""
	model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
	model.eval().to(device)
	for p in model.parameters():
		p.requires_grad_(False)
	return model


_DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def preprocess_for_dino(imgs: torch.Tensor, device=DEVICE) -> torch.Tensor:
	"""imgs: (T, C, H, W) float in [0,1] -> upsampled + normalized for DINOv2."""
	imgs = F.interpolate(imgs, size=224, mode="bilinear", align_corners=False)
	imgs = (imgs - _DINO_MEAN.to(device)) / _DINO_STD.to(device)
	return imgs


# ------------------------------------------------------------------
# 2. Per-trajectory signals
# ------------------------------------------------------------------

@torch.no_grad()
def embedding_frame_distances(imgs: torch.Tensor, encoder: nn.Module, preprocess=None):
	"""
	imgs: (T, C, H, W) float in [0,1], time-ordered.
	Returns (cosine_dist, l2_dist) between consecutive-frame embeddings, each length T-1.
	"""
	imgs = imgs.to(DEVICE)
	if preprocess is not None:
		imgs = preprocess(imgs, device=DEVICE)
	z = encoder(imgs)
	if z.ndim > 2:               # e.g. DINOv2 patch tokens -> pool to a single vector
		z = z.mean(dim=1)
	z_prev, z_next = z[:-1], z[1:]
	cos_dist = 1 - F.cosine_similarity(z_prev, z_next, dim=-1)
	l2_dist = torch.norm(z_next - z_prev, dim=-1)
	return cos_dist.cpu().numpy(), l2_dist.cpu().numpy()


def optical_flow_magnitudes(imgs_uint8: np.ndarray) -> np.ndarray:
	"""
	imgs_uint8: (T, H, W, C) uint8, time-ordered.
	Returns mean Farneback flow magnitude per consecutive frame pair, length T-1.
	"""
	gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in imgs_uint8]
	mags = []
	for i in range(len(gray) - 1):
		flow = cv2.calcOpticalFlowFarneback(
			gray[i], gray[i + 1], None,
			pyr_scale=0.5, levels=3, winsize=9,
			iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
		)
		mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
		mags.append(mag.mean())
	return np.array(mags)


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

@hydra.main(version_base="1.3.2", config_path="./config", config_name="vision_embeddings")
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


	vision_consistency_computer = VisionConsistencyComputation(encoders, "eye_left", "step_count")

	with DataStoring(storage_datapath, vision_consistency_computer) as storage:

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

			storage.add(buffer[:], traj_idx, scene_name)

			# Delete dangling references to avoid OOM
			buffer.empty()
			del buffer
			gc.collect()

	logging.info("Collected all trajectories")


# ------------------------------------------------------------------
# Usage sketch
# ------------------------------------------------------------------
if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()