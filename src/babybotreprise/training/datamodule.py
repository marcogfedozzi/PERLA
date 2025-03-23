import hydra.core
import hydra.core.global_hydra
import torch
import torchrl.envs.transforms as T
import lightning.pytorch as pl
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
import os
import babybotreprise as bbr

from typing import Dict, List, Any

import logging
import tempfile
import shutil
import numpy as np
from torchrl.data import ReplayBuffer, ReplayBufferEnsemble, SamplerWithoutReplacement
import hydra
from hydra import compose, initialize
from tensordict import TensorDict
from math import floor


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

		self.scene_names        = bbr.utils.get_scene_name(**scene_params, datadir=self.datapath)[0]
		self.val_scene_names	= bbr.utils.get_scene_name(**val_scene_params, datadir=self.datapath)[0] if val_scene_params is not None else None
		self.test_scene_names   = bbr.utils.get_scene_name(**test_scene_params, datadir=self.datapath)[0]

		assert len(self.scene_names) > 0, "No scene names found"
		assert self.val_scene_names is None or len(self.val_scene_names) > 0, "No validation scene names found"
		assert len(self.test_scene_names) > 0, "No test scene names found"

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

		if stage in ("fit", "validate"):
			num_scenes = len(self.scene_names)

			self.replay_buffers["train"] = []
			self.replay_buffers["val"] = []

			scenes = {}

			if self.val_scene_names is None:
				rng_scenes	 	= self._rng.permutation(self.scene_names)
				scenes["train"] = rng_scenes[:int(num_scenes * self.train_val_split)]
				scenes["val"]	= rng_scenes[int(num_scenes * self.train_val_split):]
			else:
				scenes["train"] = self.scene_names
				scenes["val"] 	= self.val_scene_names
			
			if stage == "validate":
				scenes.pop("train")

			for  _stage, _scenes in scenes.items():
				for scene_name in _scenes:
					logging.debug(f"Loading {os.path.join(self.data_storage, scene_name)}")
					self.replay_buffers[_stage].append(self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=True))
					logging.debug("Load ok")

			"""
			# only use the scenes of the current stage
			# split the scenes into train and validation
			idx = self._rng.permutation(num_scenes)
			split_idx = int(num_scenes * self.train_val_split)
			train_idx = idx[:split_idx] if stage == "fit" else []
			val_idx = idx[split_idx:]

			for i, scene_name in enumerate(self.scene_names):
				# Create a replay buffer for each scene
				# Load the data in the replay buffer
					
				logging.debug(f"Loading {os.path.join(self.data_storage, scene_name)}")
				_rb = self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=True)
				logging.debug("Load ok")

				if i in train_idx:
					self.replay_buffers["train"].append(_rb)

				elif i in val_idx:

					self.replay_buffers["val"].append(_rb)"
			"""
					
			logging.info(f"Loaded {len(self.replay_buffers['train'])} training scenes and {len(self.replay_buffers['val'])} validation scenes")
		
		if stage == "test":
			self.replay_buffers["test"] = []
			for i, scene_name in enumerate(self.test_scene_names):
				# Note that test examples are not shuffled

				self.replay_buffers["test"].append(self._get_replay_buffer(os.path.join(self.data_storage, scene_name), shuffle=False))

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


if __name__ == "__main__":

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

	for i, batch in enumerate(datamodule.train_dataloader()):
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