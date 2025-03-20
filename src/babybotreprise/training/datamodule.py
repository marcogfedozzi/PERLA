import hydra.core
import hydra.core.global_hydra
import torch
import torchrl.envs.transforms as T
#import torchvision.transforms as T
import lightning.pytorch as pl
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
import os
import babybotreprise as bbr

from typing import Dict, List

import logging
import tempfile
import shutil
import numpy as np
from torchrl.data import ReplayBuffer, ReplayBufferEnsemble, SamplerWithoutReplacement
import hydra
from hydra import compose, initialize
from torchrl.data.replay_buffers.storages import _stack_anything
from tensordict import TensorDict
from torchrl.data.replay_buffers.utils import pin_memory_output

from tensordict import (
	LazyStackedTensorDict,
	TensorDict,
	TensorDictBase,
)

from tensordict.utils import expand_as_right, expand_right

class DLWrapperReplayBufferEnsemble(ReplayBufferEnsemble):
	"""
	Wrapper for the ReplayBufferEnsemble to use it as a dataloader
	"""
	
	def batch_sampler(self):
		# Return the batch sampler
		return self.sampler
	
	@pin_memory_output
	def _sample(self, *args, **kwargs):

		sample, info = super(ReplayBufferEnsemble, self)._sample(*args, **kwargs)

		print(info, info["index"], info["index"].shape)

		if isinstance(sample, TensorDictBase):
			buffer_ids = info.get(("index", "buffer_ids"))
			info.set(
				("index", "buffer_ids"), expand_right(buffer_ids, sample.batch_size)
			)
			if isinstance(info, LazyStackedTensorDict):
				for _info, _sample in zip(
					info.unbind(info.stack_dim), sample.unbind(info.stack_dim)
				):
					_info.batch_size = _sample.batch_size
				info = torch.stack(info.tensordicts, info.stack_dim)
			else:
				info.batch_size = sample.batch_size
			sample.update(info)

		return sample, info

class LitDataModule(pl.LightningDataModule):
	"""
	Data module for loading the dataset.
	"""
	def __init__(self, 
				scene_params: Dict, test_scene_params: Dict,
				datapath: str,
				batch_size: int = 64,
				train_val_split: float = 0.8,
				download_nonlocal_data: bool = False, local_datapath: str = None,
				transforms: T.Transform = None,):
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

		self.batch_size = batch_size
		self.train_val_split = train_val_split

		self.download_nonlocal_data = download_nonlocal_data
		self.datapath = datapath
		self.local_datapath = local_datapath
		self.data_storage = None

		self.scene_names, _         = bbr.utils.get_scene_name(**scene_params, datadir=self.datapath)
		self.test_scene_names, _    = bbr.utils.get_scene_name(**test_scene_params, datadir=self.datapath)

		assert len(self.scene_names) > 0, "No scene names found"
		assert len(self.test_scene_names) > 0, "No test scene names found"

		assert  self.batch_size % len(self.scene_names) == 0, "Batch size must be divisible by the number of scenes"
		assert  self.batch_size % len(self.test_scene_names) == 0, "Batch size must be divisible by the number of test scenes"
		
		self._rng = np.random.default_rng()

		self.replay_buffers: Dict[str, List[ReplayBuffer]] = {"train": [], "val": [], "test": []}

		self.transforms = transforms


	def prepare_data(self) -> None:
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
	   
		#hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
		
		file_dir = os.path.dirname(os.path.abspath(__file__))
		hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
		with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
			try:
				cfg = compose(config_name="config")
			except hydra.errors.MissingConfigException as e:
				print(f"No config file found for {scene_path}")
				raise e
			
		buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer)
		buffer.load(scene_path)
		buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=shuffle))
		

		return buffer

	def setup(self, stage: str) -> None:
		# Perform splits

		if stage in ("fit", "validate"):
			num_scenes = len(self.scene_names)

			# only use the scenes of the current stage
			# split the scenes into train and validation
			idx = self._rng.permutation(num_scenes)
			split_idx = int(num_scenes * self.train_val_split)
			train_idx = idx[:split_idx] if stage == "fit" else []
			val_idx = idx[split_idx:]

			for i, scene_name in enumerate(self.scene_names):
				# Create a replay buffer for each scene
				# Load the data in the replay buffer
				if (i in train_idx) or (i in val_idx):
						
					logging.debug(f"Loading {os.path.join(self.data_storage, scene_name)}")
					_rb = self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=True)
					logging.debug("Load ok")

					if i in train_idx:
						self.replay_buffers["train"].append(_rb)

					elif i in val_idx:
						self.replay_buffers["val"].append(_rb)
		
		if stage == "test":
			for i, scene_name in enumerate(self.test_scene_names):
				# Note that test examples are not shuffled

				self.replay_buffers["test"].append(self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=False))

	def train_dataloader(self) -> TRAIN_DATALOADERS:
		# Note: with torch.cat as collate_fn we lose iormation on which scene the data comes from
		# which is preferred for training
		return DLWrapperReplayBufferEnsemble(*self.replay_buffers["train"], batch_size=self.batch_size, sample_from_all=True, transform=self.transforms)
	
	def val_dataloader(self) -> TRAIN_DATALOADERS:
		return DLWrapperReplayBufferEnsemble(*self.replay_buffers["val"], batch_size=self.batch_size, sample_from_all=True, transform=self.transforms)
	
	def test_dataloader(self) -> TRAIN_DATALOADERS:
		return DLWrapperReplayBufferEnsemble(*self.replay_buffers["test"], batch_size=self.batch_size, sample_from_all=True, transform=self.transforms)


	def __del__(self):
		self._cleanup_data()



if __name__ == "__main__":

	from functools import partial
	from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage, NestedStorageCheckpointer

	scene_params = dict(
		is_rand=False,
		seed=[42, 43],
		weights=[0,1,0,0,0],
		fp='l',
		jp='d',
		np='d',
		tp='e',
		sp=0.25
	)

	

	test_scene_params = scene_params.copy()
	test_scene_params["seed"] = 46

	datapath = os.path.join(os.getcwd(), "data")

	datamodule = LitDataModule(
		scene_params, test_scene_params,
		datapath=datapath,
		batch_size=64,
		train_val_split=1.0
	)

	datamodule.prepare_data()
	datamodule.setup("fit")
	print(len(datamodule.train_dataloader()))

	for batch in datamodule.train_dataloader():
		batch: TensorDict
		print("--------------------------")
		print(batch[("index", "buffer_ids")], batch[("index", "index")])
		print(batch["index"].shape)
		#print(batch.reshape(-1))
		batch = batch.reshape(-1)
		print(batch[("index", "buffer_ids")], batch[("index", "index")])
		print(batch["index"].shape)
		break
	datamodule.teardown("fit")