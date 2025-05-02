import hydra.core
import hydra.core.global_hydra
import torch
import torchrl.envs.transforms as T
import lightning.pytorch as pl
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
import os
import babybotreprise as bbr

from typing import Dict, List, Any, Optional

import logging
import tempfile
import shutil
import numpy as np
from torchrl.data import ReplayBuffer, ReplayBufferEnsemble, SamplerWithoutReplacement
import hydra
from hydra import compose, initialize
from tensordict import TensorDict
from math import floor

import hydra
from omegaconf import DictConfig, OmegaConf


class WrapperReplayBufferEnsemble(ReplayBufferEnsemble):
	"""
	Wrapper for the ReplayBufferEnsemble to use it as a dataloader
	"""
	def __init__(self, *args, steps_per_epoch=None, **kwargs):
		super().__init__(*args, **kwargs)

		self.steps_per_epoch = steps_per_epoch if (steps_per_epoch is not None and steps_per_epoch > 0) else floor(len(self.storage._storages[0])*len(self.storage._storages)/self._batch_size)
	
	def batch_sampler(self):
		# Return the batch sampler
		return self.sampler

	def state_dict(self) -> Dict[str, Any]:
		# Monkeypatch to avoid trying to save the storage, not serializable
		return {
			#"_storage": self._storage.state_dict(),
			"_sampler": self._sampler.state_dict(),
			#"_writer": self._writer.state_dict(),
			"_transforms": self._transform.state_dict(),
			"_batch_size": self._batch_size,
			"_rng": (self._rng.get_state().clone(), str(self._rng.device))
			if self._rng is not None
			else None,
		}
	def __len__(self) -> int:
		# Return the size of the dataset
		return self.steps_per_epoch
	
class LitDataModule(pl.LightningDataModule):
	"""
	Data module for loading the dataset.
	"""
	def __init__(self, 
				scene_params: Dict, test_scene_params: Dict,
				datapath: str,
				batch_size: int = 64,
				prefetch: int = None,
				train_val_split: float = 0.8,
				download_nonlocal_data: bool = False, local_datapath: str = None,
				steps_per_epoch: int = None,
				transforms: T.Transform = None,
				val_scene_params: Dict | None = None):
		"""
		Args:
			scene_params (Dict): Parameters for the scene names.
			test_scene_params (Dict): Parameters for the test scene names.
			datapath (str): Path to the data.
			batch_size (int): Batch size for the dataloader.
			prefetch (int): Number of samples to prefetch.
			local_datapath (str): Local path to the data. If None, the data will be downloaded to a temporary directory.
		"""

		super().__init__()

		self._cleanup_data = lambda: None

		self._batch_size = batch_size
		self.train_val_split = train_val_split

		self.download_nonlocal_data = download_nonlocal_data
		self.datapath = datapath
		self.local_datapath = local_datapath
		self.data_storage = None
		self.steps_per_epoch = steps_per_epoch
		self.prefetch = prefetch

		self.scene_names, scene_pattern = bbr.utils.get_scene_name(**scene_params, datadir=self.datapath)
		self.val_scene_names, val_pattern = bbr.utils.get_scene_name(**val_scene_params, datadir=self.datapath) if val_scene_params is not None else [None, None]
		self.test_scene_names, test_pattern = bbr.utils.get_scene_name(**test_scene_params, datadir=self.datapath)

		assert len(self.scene_names) > 0, f"No scene names found for pattern {scene_pattern} in path {self.datapath}"
		assert self.val_scene_names is None or len(self.val_scene_names) > 0, f"No validation scene names found for pattern {val_pattern} in path {self.datapath}"
		assert len(self.test_scene_names) > 0, f"No test scene names found for pattern {test_pattern} in path {self.datapath}"

		if self.val_scene_names is None and self.train_val_split is not None:
			logging.warning("Validation scene parameters were specified, together with a train-val split: the latter will be ignored.")

		msg = " " if self.val_scene_names is None else f", {len(self.val_scene_names)} for validation, "
		logging.info(f"Found {len(self.scene_names)} scenes for training{msg}and {len(self.test_scene_names)} scenes for testing")

		self._check_batch_size()

		self._rng = np.random.default_rng()


		self.replay_buffers: Dict[str, List[ReplayBuffer]] = {"train": [], "val": [], "test": []}

		self.transforms = transforms

	def _check_batch_size(self) -> None:

		assert  self._batch_size % len(self.scene_names) == 0, "Batch size must be divisible by the number of scenes"
		assert  self._batch_size % len(self.test_scene_names) == 0, "Batch size must be divisible by the number of test scenes"
		
		if self.val_scene_names is not None:
			assert  self._batch_size % len(self.val_scene_names) == 0, "Batch size must be divisible by the number of validation scenes"

	def prepare_data(self) -> None:
		# NOTE: while some values are set in this function, that is called only on rank 0,
		# they won't be accessed by the other ranks (the only other call, self._cleanup_data, will be the potential
		# data deletion, that has in any case to only be executed on the rank 0).

		# Retrieve all the names of the scenes
		# Download all those data if needed

		self.data_storage = self.datapath

		if os.path.ismount(self.datapath):
			# If the path is a mount, we need to download the data
			if self.download_nonlocal_data:

				# Note that this will mean recreating the dataset every time
				if self.local_datapath is None:
					# Create a temporary directory
					self.local_datapath = tempfile.mkdtemp()
					logging.info(f"Temporary directory created at {self.local_datapath}")

					def close_tmp_dir():
						if os.path.exists(self.local_datapath):
							try:
								shutil.rmtree(self.local_datapath)
								logging.info(f"Temporary directory {self.local_datapath} removed")
							except Exception as e:
								logging.warning(f"Failed to remove temporary directory {self.local_datapath}: {e}")

					self._cleanup_data = close_tmp_dir

				self.data_storage = self.local_datapath
				# Download the data

				logging.info(f"Downloading data from {self.datapath} to {self.local_datapath}. This might take a while.")
				
				from tqdm import tqdm
				with tqdm(total=len(self.scene_names), desc="Downloading data") as pbar:
					for scene_name in self.scene_names:
						remote_scene_path = os.path.join(self.datapath, scene_name)
						local_scene_path = os.path.join(self.local_datapath, scene_name)

						if os.path.exists(local_scene_path):
							logging.info(f"Avoided copy of {scene_name} as it already exists in {self.local_datapath}")
							continue

						if not os.path.exists(remote_scene_path):
							logging.warning(f"Scene {scene_name} not found in {self.datapath}")
							continue

						# Copy the data to the local directory
						logging.info(f"Copying data from {remote_scene_path} to {local_scene_path}")
						shutil.copytree(remote_scene_path, local_scene_path)
						pbar.update(1)
				logging.info(f"Data downloaded to {self.local_datapath}")
			else:
				logging.warning(f"Data at {self.datapath} is not local. Loading the data from the mount will incur in extra time for each sample.")
			
		
	
	def _get_replay_buffer(self, scene_path: str, shuffle: bool = True) -> ReplayBuffer:
	   
		file_dir = os.path.dirname(os.path.abspath(__file__))
		hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
		with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
			try:
				cfg = compose(config_name="config")
			except hydra.errors.MissingConfigException as e:
				logging.error(f"No config file found for {scene_path}")
				raise e
			
		buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer, prefetch=self.prefetch, batch_size=self._batch_size)
		buffer.load(scene_path)
		buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=shuffle))
		
		return buffer

	def setup(self, stage: str) -> None:
		# Perform splits
		logging.debug(f"###\nDatamodule setup for stage {stage}\n###")

		logging.debug(f"Rank {self.trainer.global_rank} rng {np.random.get_state()[1][0]}")


		# TODO: select only a portion of the scenes for each GPU (aka Datamodule instance)
		# to avoid race conditions or locks on the memmap data in the case of distributed training

		if stage in ("fit", "validate"):

			self.replay_buffers["train"] = []
			self.replay_buffers["val"] = []

			scenes = {}
			shuffle = {"train": True, "val": False}
			
			num_scenes = len(self.scene_names) // self.trainer.world_size
			_from 	= int(self.trainer.global_rank*num_scenes)
			_to 	= int((self.trainer.global_rank+1)*num_scenes)

			logging.debug(f"Rank {self.trainer.global_rank} loading scenes from {_from} to {_to}")

			if self.val_scene_names is None:
				

				rng_scenes	 	= self._rng.permutation(self.scene_names)
				scenes["train"] = rng_scenes[_from:_from+int(num_scenes * self.train_val_split)]
				scenes["val"]	= rng_scenes[_from+int(num_scenes * self.train_val_split):_to]
			else:
				scenes["train"] = self.scene_names[_from:_to]
				scenes["val"] 	= self.val_scene_names[_from:_to]
			
			if stage == "validate":
				scenes.pop("train")

			for  _stage, _scenes in scenes.items():
				for scene_name in _scenes:
					logging.debug(f"Loading {os.path.join(self.data_storage, scene_name)}")
					self.replay_buffers[_stage].append(self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=shuffle[_stage]))
					logging.debug("Load ok")


			logging.info(f"Loaded {len(self.replay_buffers['train'])} training scenes and {len(self.replay_buffers['val'])} validation scenes")
		
		

		if stage == "test":
			self.replay_buffers["test"] = []
			for i, scene_name in enumerate(self.test_scene_names):
				# Note that test examples are not shuffled

				self.replay_buffers["test"].append(self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=False))

		# check if among the transforms there is an ObservationNorm not initialized

		self.on_before_batch_transfer = self._init_norm_transform_func


	def _init_norm_transform_func(self, batch: TensorDict, dataloader_idx: int):

		# BIG QUESTION:
		# does the update on self.transforms also update the transforms in the dataloader?
		# I would assume yes, unless there is a copy operation somewhere


		# A: apparently, they are copied. Move this code block into the setup()
		# generate a new train_dataloader and get the statistics from there
		# Adds extra overhead, but is only done once

		logging.info("Initializing transforms with batch data")

		for trsf in self.transforms:
			if isinstance(trsf, T.ObservationNorm):
				_loc = torch.as_tensor(trsf.loc)
				_scale = torch.as_tensor(trsf.scale)

				if torch.allclose(_loc, torch.zeros(1).to(_loc)) and \
					torch.allclose(_scale, torch.ones(1).to(_scale)):
					
					assert len(trsf.in_keys) == 1, "ObservationNorm is computed for each in_key individually"

					if len(batch.batch_size) > 1:
						batch = batch.reshape(-1)
					
					# The following code works for both images and 1D data
					# in either shape (B, C, H, W) or (B, C), or any (B, C, ...)
					# by computing loc and scale over all dimensions except the channels
					dims = list(range(batch[trsf.in_keys[0]].ndim))
					dims.remove(1)
					dims = tuple(dims)

					loc 	= batch[trsf.in_keys[0]].mean(dims, keepdim=True).squeeze(0)
					scale 	= batch[trsf.in_keys[0]].std( dims, keepdim=True).squeeze(0)
					
					trsf.loc = loc
					trsf.scale = scale

					# Since this batch was retrieved without the proper transform
					# we need to manually apply it here
					batch[trsf.in_keys[0]] = trsf(batch[trsf.in_keys[0]])

		
		# Reset to avoid repeated calls
		self.on_before_batch_transfer = super().on_before_batch_transfer

		return batch



	def train_dataloader(self) -> TRAIN_DATALOADERS:
		# Note: with torch.cat as collate_fn we lose iormation on which scene the data comes from
		# which is preferred for training
		return WrapperReplayBufferEnsemble(*self.replay_buffers["train"], 
									 batch_size=self._batch_size, steps_per_epoch=self.steps_per_epoch,
									 sample_from_all=True, transform=self.transforms)
	
	def val_dataloader(self) -> TRAIN_DATALOADERS:
		return WrapperReplayBufferEnsemble(*self.replay_buffers["val"], 
									 batch_size=self._batch_size, steps_per_epoch=self.steps_per_epoch,
									 sample_from_all=True, transform=self.transforms)
	
	def test_dataloader(self) -> TRAIN_DATALOADERS:
		return WrapperReplayBufferEnsemble(*self.replay_buffers["test"], 
									 batch_size=self._batch_size, steps_per_epoch=self.steps_per_epoch,
									 sample_from_all=True, transform=self.transforms)


	def __del__(self):
		self._cleanup_data()

	@property
	def batch_size(self) -> int:
		return torch.Size([self.scene_names, self._batch_size // self.scene_names])
	
	@batch_size.setter
	def batch_size(self, value: int) -> None:
		self._batch_size = value
		self._check_batch_size()
	
	@property
	def norm_loc_scale(self):
		loc = {}
		scale = {}

		for trsf in self.transforms.transforms:
			if isinstance(trsf, T.ObservationNorm):
				for k in trsf.in_keys:
					loc[k] = trsf.loc
					scale[k] = trsf.scale

		return loc, scale

	

@hydra.main(version_base="1.3.2", config_path=os.path.relpath(os.path.join(os.getcwd(),"config/training"), os.path.dirname(os.path.abspath(__file__))), config_name="default")
def main(cfg: DictConfig):

	from matplotlib import pyplot as plt

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)

	datamodule: LitDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms, 
															   scene_params={"prefix": "scenelpc", "seed":0},
															   val_scene_params={"prefix": "scenelpc"},
															   test_scene_params={"prefix": "scenelpc"},
															   )


	datamodule.prepare_data()
	datamodule.setup("fit")
	print(len(datamodule.train_dataloader()))

	input_td = next(iter(datamodule.train_dataloader()))

	bbr.training.utils.init_transforms(datamodule.transforms, input_td)

	def _to_img(imgs):
		imgs = imgs.detach().cpu().numpy()
		imgs = (imgs*255).astype(np.uint8).transpose(0, 2, 3, 1)
		return imgs
	

	fig, axes = plt.subplots(8, 10, figsize=(20, 20))

	K = ("target", "eye_left")
	loc, scale = datamodule.norm_loc_scale

	for axis, batch in zip(axes, datamodule.train_dataloader()):
		batch: TensorDict
		print("--------------------------")
		batch = batch.reshape(-1)

		eye = batch[K] * scale[K] + loc[K]
		# eye = batch[K]
		print(eye.shape)
		print(torch.min(eye), torch.max(eye))
		print(torch.mean(eye[:, 0]), torch.mean(eye[:, 1]), torch.mean(eye[:, 2]))
		print(torch.std(eye[:, 0]), torch.std(eye[:, 1]), torch.std(eye[:, 2]))
		images = _to_img(eye)[:10]  # Get the first 10 images
		for ax, img in zip(axis, images):
			ax.imshow(img)
			ax.axis("off")
		"""
		print(batch[("index", "buffer_ids")], batch[("index", "index")])
		print(batch["index"].shape)
		#print(batch.reshape(-1))
		batch = batch.reshape(-1)
		print(batch[("index", "buffer_ids")], batch[("index", "index")])
		print(batch["index"].shape)
		"""
	
	fig.tight_layout()
	plt.savefig("plots/datamodule_test.png")
		
	datamodule.teardown("fit")




if __name__ == "__main__":
	from babybotreprise.utils import register_resolvers

	register_resolvers()
	main()