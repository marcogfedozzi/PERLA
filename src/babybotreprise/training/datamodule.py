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
from torchrl.data.replay_buffers.checkpointers import StorageCheckpointerBase
import hydra
from hydra import compose, initialize
from tensordict import TensorDict
from math import floor

import hydra
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigAttributeError
from torchrl.data import LazyMemmapStorage, FlatStorageCheckpointer
from functools import partial
import json

class WrapperReplayBufferEnsemble(ReplayBufferEnsemble):
	"""
	Wrapper for the ReplayBufferEnsemble to use it as a dataloader
	"""
	def __init__(self, *args, steps_per_epoch=None, squeeze_ensemble: bool = False, randomize_ensemble: bool = False, **kwargs):
		super().__init__(*args, **kwargs)

		self.steps_per_epoch = steps_per_epoch if (steps_per_epoch is not None and steps_per_epoch > 0) else floor(min([len(s) for s in self.storage._storages])*len(self.storage._storages)/self._batch_size)
		
		self.operate_on_batch = lambda x: x
		if squeeze_ensemble:
			if randomize_ensemble:
				self.operate_on_batch = self.squeeze_and_shuffle_batch
			else:
				self.operate_on_batch = self.squeeze_batch
		else:
			if randomize_ensemble:
				raise NotImplementedError("Randomizing batch order without squeezing not implemented yet.")
	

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

	def sample(self, batch_size = None, return_info = False):
		out = super().sample(batch_size, return_info)
		return self.operate_on_batch(out)
	
	def squeeze_and_shuffle_batch(self, batch: TensorDict) -> Any:
		"""This function reshapes the batch to avoid the split of the batch size by the number of buffers.

		It also randomizes the order of the samples in the batch to reduce correlation between samples (making them "more IID")
		"""

		batch = batch.reshape(-1)
		perm = torch.randperm(batch.shape[0])
		batch = batch[perm]

		return batch

	def squeeze_batch(self, batch: TensorDict) -> Any:
		"""This function reshapes the batch to avoid the split of the batch size by the number of buffers.
		"""

		batch = batch.reshape(-1)
		return batch
	
	def reset(self):
		for sampler in self.sampler:
			#sampler.ran_out = True
			sampler._empty()

	@property
	def ran_out(self):
		_ran_out = True
		for idx, _s in enumerate(self.sampler):
			_ran_out = _ran_out & _s.ran_out
			print(f"{idx}:{_s.ran_out}")
		return _ran_out
	
	
	@property
	def some_ran_out(self):
		for _s in self.sampler:
			if _s.ran_out:
				return True
		return False
	
class LitDataModule(pl.LightningDataModule):
	"""
	Data module for loading the dataset.
	"""

	DEFAULT_RB_PARAMS = dict(sample_from_all=True)

	def __init__(self, 
				scene_params: Dict, test_scene_params: Dict,
				datapath: str,
				batch_size: int = 64,
				prefetch: int = None,
				train_val_split: float = 0.8,
				download_nonlocal_data: bool = False, local_datapath: str = None,
				use_temp_local_datapath: bool = False,
				steps_per_epoch: int = None,
				transforms: T.Transform = None,
				shuffle_scenes: bool = True,
				shuffle_val_scenes: Optional[bool] = None,
				shuffle_test_scenes: Optional[bool] = None,
				squeeze_batch: bool = True,
				randomize_batch_order: bool = True,
				val_scene_params: Dict | None = None,
				train_size: int | None = None,
				val_size: int | None = None,
				test_size: int | None = None,
				permute_scenes: bool = True,
				sample_weights_table: Dict = {}, 
				train_replay_buffer_params: Dict = {},
				validation_replay_buffer_params: Dict = {},
				test_replay_buffer_params: Dict = {},
				seed: int = 0):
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
		self.use_temp_local_datapath = use_temp_local_datapath
		self.steps_per_epoch = steps_per_epoch
		self.prefetch = prefetch
		self.randomize_batch_order = randomize_batch_order
		self.squeeze_batch = squeeze_batch
		self.shuffle_scenes = shuffle_scenes	
		self.shuffle_val_scenes = shuffle_val_scenes if shuffle_val_scenes is not None else shuffle_scenes	
		self.shuffle_test_scenes = shuffle_test_scenes if shuffle_test_scenes is not None else shuffle_scenes

		self.scene_names 	= {}	
		scene_pattern 		= {}

		self.scene_names["train"], scene_pattern["train"] 	= bbr.utils.get_scene_name(**scene_params, datadir=self.datapath)
		self.scene_names["val"],   scene_pattern["val"] 	= bbr.utils.get_scene_name(**val_scene_params, datadir=self.datapath) if val_scene_params is not None else [None, None]
		self.scene_names["test"],  scene_pattern["test"] 	= bbr.utils.get_scene_name(**test_scene_params, datadir=self.datapath)

		#self.scene_weights = bbr.utils.weight_scene_name(self.scene_names, sample_weights_table)
		#self.val_scene_weights = bbr.utils.weight_scene_name(self.val_scene_names, sample_weights_table) if self.val_scene_names is not None else None
		#self.test_scene_weights = bbr.utils.weight_scene_name(self.test_scene_names, sample_weights_table)
		
		# Q: are there cons to shuffling the training and validation scenes?
		
		self._seed = seed
		
		self._rng = np.random.default_rng(self._seed)
		

		_maybe_shuffle = lambda x: self._rng.permutation(x) if (permute_scenes and x is not None) else x

		# def _sample_N_names(scene_names, scene_weights, N):
		# 	return self._rng.choice(scene_names, N, p=scene_weights, replace=False)
		
		_maybe_sample = partial(bbr.utils.sample_from_subsets, weights_table=sample_weights_table, rng_generator=self._rng) if sample_weights_table else lambda scene_names, N: scene_names[:N]

		assert len(self.scene_names["train"]) > 0, f"No scene names found for pattern {scene_pattern['train']} in path {self.datapath}"
		assert self.scene_names["val"] is None or len(self.scene_names["val"]) > 0, f"No validation scene names found for pattern {scene_pattern['val']} in path {self.datapath}"
		assert len(self.scene_names["test"]) > 0, f"No test scene names found for pattern {scene_pattern['test']} in path {self.datapath}"

		if self.scene_names["val"] is None and self.train_val_split is not None:
			logging.warning("Validation scene parameters were specified, together with a train-val split: the latter will be ignored.")

		msg = " " if self.scene_names["val"] is None else f", {len(self.scene_names['val'])} for validation, "
		logging.debug(f"Found {len(self.scene_names['train'])} scenes for training{msg}and {len(self.scene_names['test'])} scenes for testing")

		if train_size is not None and val_size is not None and self.train_val_split is not None:
			logging.warning("Both train_size/val_size and train_val_split were specified: the latter will be overridden by train_size/val_size.")
			self.train_val_split = train_size / (train_size + val_size)

		# Pick the first x, y, z entries if max sizes are specified

		if test_size is not None:
			assert test_size > 0, "max_test_sizes must be positive"
			assert len(self.scene_names["test"]) >= test_size, f"Not enough test scenes available; got {len(self.scene_names['test'])}, requested {test_size}"

			self.scene_names["test"] = _maybe_shuffle(_maybe_sample(self.scene_names["test"], test_size))
			logging.debug(f"Using only the first {test_size} test scenes")

		if self.scene_names["val"] is not None and val_size is not None:
			assert val_size > 0, "max_val_sizes must be positive"
			assert len(self.scene_names["val"]) > 0, "No validation scenes available to limit"
			assert len(self.scene_names["val"]) >= val_size, f"Not enough validation scenes available; got {len(self.scene_names['val'])}, requested {val_size}"

			self.scene_names["val"] = _maybe_shuffle(_maybe_sample(self.scene_names["val"], val_size))
			logging.debug(f"Using only the first {val_size} validation scenes")

		if train_size is not None:
			assert train_size > 0, "max_train_sizes must be positive"

			if self.scene_names["val"] is None and val_size is not None:
				# Val is not specified and will be split from train each epoch
				#
				assert len(self.scene_names["train"]) >= (train_size + val_size), f"Not enough training scenes to limit both training and validation sets; got {len(self.scene_names['train'])}, requested {train_size + val_size}"
				self.scene_names["val"] = _maybe_shuffle(_maybe_sample(self.scene_names["train"][train_size:], val_size))
				self.scene_names["train"] = _maybe_shuffle(_maybe_sample(self.scene_names["train"], train_size))

				logging.debug(f"Using only the first {train_size} training scenes and {val_size} validation scenes")

			else:
				assert len(self.scene_names["train"]) >= train_size, f"Not enough training scenes available; got {len(self.scene_names['train'])}, requested {train_size}"
				self.scene_names["train"] = _maybe_shuffle(_maybe_sample(self.scene_names["train"], train_size))
				logging.debug(f"Using only the first {train_size} training scenes")

		logging.debug(f"Train scene pattern {scene_pattern['train']}, Val scene pattern {scene_pattern['val']}, Test scene pattern {scene_pattern['test']}")

		self._check_batch_size()

		
		# -- Define data storage path -- #

		if self.use_temp_local_datapath or \
			(os.path.ismount(self.datapath) and self.download_nonlocal_data and self.local_datapath is None):
			# Create a temporary directory
			self.local_datapath = tempfile.mkdtemp()
			logging.info(f"Temporary directory created at {self.local_datapath}")

		self.data_src = self.local_datapath if self.download_nonlocal_data else self.datapath
		self.data_dst = self.local_datapath if self.use_temp_local_datapath else self.datapath

		# NOTE: is tmp local datapath is used, data_src points to the original (memmap'd) files,
		# while data_dst points to the temporary local directory where the data will be recreated,
		# needed if the memmap'd version is compressed (e.g. flat) and we do not want to modify the
		# original data.

		# --- Transforms --- #

		self.transforms = transforms

		# --- Replay Buffers --- #

		self.replay_buffers: Dict[str, List[ReplayBuffer]] = {"train": [], "val": [], "test": []}

		self.shared_replay_buffers_params = {}
		self.shared_replay_buffers_params["batch_size"] 			= self._batch_size
		self.shared_replay_buffers_params["squeeze_ensemble"] 		= self.squeeze_batch
		self.shared_replay_buffers_params["randomize_ensemble"] 	= self.randomize_batch_order
		self.shared_replay_buffers_params["transform"] 				= self.transforms

		self.replay_buffers_params = {}

		self.replay_buffers_params["train"] = self.DEFAULT_RB_PARAMS if not train_replay_buffer_params else train_replay_buffer_params
		self.replay_buffers_params["val"] 	= self.DEFAULT_RB_PARAMS if not validation_replay_buffer_params else validation_replay_buffer_params
		self.replay_buffers_params["test"] 	= self.DEFAULT_RB_PARAMS if not test_replay_buffer_params else test_replay_buffer_params


		self.min_scene_len = {stage: self.steps_per_epoch or np.inf for stage in self.replay_buffers}

		# Compute shortest trajectory to inform the replaybuffers in case of multigpu env
		for stage in self.scene_names:
			for scene_name in self.scene_names[stage]:
				# read length in datapath/scenename/storage/_storage_shape/meta.json:data[0]
				with open(os.path.join(self.data_src, scene_name, "storage", "_storage_shape", "meta.json")) as file:
					data = json.load(file)
					scene_len = data["data"][0]
					if scene_len < self.min_scene_len[stage]:
						self.min_scene_len[stage] = scene_len

		self.operate_on_batch = self._init_norm_transform_func

	def _check_batch_size(self) -> None:

		assert  self._batch_size % len(self.scene_names["train"]) == 0, f"Batch size must be divisible by the number of scenes; got {self._batch_size} and {len(self.scene_names['train'])}"
		assert  self._batch_size % len(self.scene_names["test"]) == 0, f"Batch size must be divisible by the number of test scenes; got {self._batch_size} and {len(self.scene_names['test'])}"
		
		if self.scene_names["val"] is not None:
			assert  self._batch_size % len(self.scene_names["val"]) == 0, f"Batch size must be divisible by the number of validation scenes; got {self._batch_size} and {len(self.scene_names['val'])}"

	def prepare_data(self) -> None:
		# NOTE: while some values are set in this function, that is called only on rank 0,
		# they won't be accessed by the other ranks (the only other call, self._cleanup_data, will be the potential
		# data deletion, that has in any case to only be executed on the rank 0).

		# Retrieve all the names of the scenes
		# Download all those data if needed
		

		def close_tmp_dir():
			if os.path.exists(self.local_datapath):
				try:
					shutil.rmtree(self.local_datapath)
					logging.info(f"Temporary directory {self.local_datapath} removed")
				except Exception as e:
					logging.warning(f"Failed to remove temporary directory {self.local_datapath}: {e}")

		if self.use_temp_local_datapath:
			self._cleanup_data = close_tmp_dir
			return

		if os.path.ismount(self.datapath):
			# If the path is a mount, we need to download the data
			if self.download_nonlocal_data:
				
				self._cleanup_data = close_tmp_dir

				# Download the data

				logging.info(f"Downloading data from {self.datapath} to {self.local_datapath}. This might take a while.")
				
				from tqdm import tqdm
				with tqdm(total=len(self.scene_names["train"]), desc="Downloading data") as pbar:
					for scene_name in self.scene_names["train"]:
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

			
	def _get_replay_buffer(self, scene_path: str, storage_path: str, shuffle: bool = True) -> ReplayBuffer:
		# https://docs.pytorch.org/rl/0.9/reference/data.html#checkpointing-replay-buffers
	   
		file_dir = os.path.dirname(os.path.abspath(__file__))
		hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
		with initialize(version_base="1.3.2", config_path=os.path.relpath(scene_path, file_dir), job_name="config"):
			try:
				cfg = compose(config_name="config")
			except hydra.errors.MissingConfigException as e:
				logging.error(f"No config file found for {scene_path}")
				raise e
		
		# TO FIX: if use tmp local datapath, then make a new data_dst for each buffer
		try:
			buffer: ReplayBuffer = hydra.utils.instantiate(cfg.buffer, storage=dict(scratch_dir=storage_path), prefetch=self.prefetch, batch_size=self._batch_size)
		except ConfigAttributeError as e:
			logging.error(f"Error instantiating buffer for scene {scene_path}: {e}")
			raise e
		# WARN:
		# if we use a LazyMemmapStorage and a FlatStorageCheckpointer, we *must* use a local scratch_dir, otherwise the
		# unflattening procedure will not happen, as the memmapped data will not be modified.

		assert not (
			isinstance(buffer.storage, LazyMemmapStorage) and \
			isinstance(buffer.storage.checkpointer, FlatStorageCheckpointer) and \
			self.data_src == storage_path
			), f"Using a LazyMemmapStorage with a FlatStorageCheckpointer requires a temporary scratch_dir, while {storage_path} was set instead; please set 'use_temp_local_datapath' to True." 


		logging.debug(f"Loading buffer from {scene_path}")
		
		buffer.load(scene_path)
		buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=shuffle))
		
		return buffer

	def setup(self, stage: str) -> None:
		# Perform splits
		logging.debug(f"### Datamodule setup for stage {stage} ###")
		logging.debug(f"Rank {self.trainer.global_rank if self.trainer else 0} rng {np.random.get_state()[1][0]}")

		_global_rank = self.trainer.global_rank if self.trainer else 0
		_world_size = self.trainer.world_size if self.trainer else 1
		shuffle = {"train": self.shuffle_scenes, "val": self.shuffle_val_scenes, "test": self.shuffle_test_scenes} # Always true to handle the SimCLR scenario
		if stage in ("fit", "validate"):

			self.replay_buffers["train"] = []
			self.replay_buffers["val"] = []

			scenes = {}

			num_scenes = len(self.scene_names["train"]) // _world_size
			_from 	= int(_global_rank*num_scenes)
			_to 	= int((_global_rank+1)*num_scenes)				
			logging.debug(f"Rank {_global_rank} loading scenes from {_from} to {_to}")

			vnum_scenes = len(self.scene_names["val"]) // _world_size
			_vfrom 	= int(_global_rank*vnum_scenes)
			_vto 	= int((_global_rank+1)*vnum_scenes)		

			scenes["train"] = self.scene_names["train"][_from:_to]
			scenes["val"] 	= self.scene_names["val"][_vfrom:_vto]

			logging.debug(f"Rank {_global_rank} loading val scenes from {_vfrom} to {_vto} for training and {_vfrom} to {_vto} for validation")
			
			if stage == "validate":
				scenes.pop("train")

			for  _stage, _scenes in scenes.items():
				for scene_name in _scenes:
					logging.debug(f"[{_stage.upper()}] Loading {os.path.join(self.data_src, scene_name)}")
					try:
						self.replay_buffers[_stage].append(self._get_replay_buffer(os.path.join(self.data_src, scene_name), os.path.join(self.data_dst, scene_name), shuffle=shuffle[_stage]))
					except TypeError as E:
						logging.error(f"Error loading {os.path.join(self.data_src, scene_name)} OR {os.path.join(self.data_dst, scene_name)}")
						raise E
					logging.debug(f"[{_stage.upper()}] Load ok")

				self.replay_buffers_params[_stage]["steps_per_epoch"] = floor(self.min_scene_len[_stage]*len(self.replay_buffers[_stage])/self.batch_size)

				if self.replay_buffers_params[_stage].get("num_buffer_sampled"):
					self.replay_buffers_params[_stage]["num_buffer_sampled"] = min(len(self.replay_buffers['train']), int(self.replay_buffers_params[_stage]["num_buffer_sampled"] / _world_size))


				logging.info(f"{_stage}{_global_rank}\t: Steps-per-epoch: {self.replay_buffers_params[_stage].get('steps_per_epoch')}\t--- " +
				 f"Num-buffer-sampled: {self.replay_buffers_params[_stage].get('num_buffer_sampled')}\t--- " +
				 f"Len-buffers: {len(self.replay_buffers[_stage])}")

			logging.info(f"Loaded {len(self.replay_buffers['train'])} training scenes and {len(self.replay_buffers['val'])} validation scenes")

		if stage == "test":
			self.replay_buffers["test"] = []
			for i, scene_name in enumerate(self.scene_names["test"]):
				# Note that test examples are not shuffled

				self.replay_buffers["test"].append(self._get_replay_buffer(os.path.join(self.data_src, scene_name), os.path.join(self.data_dst, scene_name), shuffle=shuffle[stage]))

			
			self.replay_buffers_params[stage]["steps_per_epoch"] = floor(self.min_scene_len[stage]*len(self.replay_buffers[stage])/self.batch_size)

			if self.replay_buffers_params[stage].get("num_buffer_sampled"):
				self.replay_buffers_params["test"]["num_buffer_sampled"] = int(self.replay_buffers_params["test"]["num_buffer_sampled"] / _world_size)




	# WARN: currently not implemented, need to rethink this
	def _init_norm_transform_func(self, batch: TensorDict):
		raise NotImplementedError("Normalization transform initialization not implemented yet.")
		logging.debug("Initializing transforms with batch data")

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
		self.operate_on_batch = self.squeeze_and_shuffle_batch if self.randomize_batch_order else self.squeeze_batch

		return self.operate_on_batch(batch)

	def train_dataloader(self) -> TRAIN_DATALOADERS:
		_torch_rng = torch.Generator()
		_torch_rng.manual_seed(self._seed)
		
		return WrapperReplayBufferEnsemble(
			*self.replay_buffers["train"], 
			**self.shared_replay_buffers_params, 
			**self.replay_buffers_params["train"],
			generator=_torch_rng
		)
	
	def val_dataloader(self) -> TRAIN_DATALOADERS:

		_torch_rng = torch.Generator()
		_torch_rng.manual_seed(self._seed)

		return WrapperReplayBufferEnsemble(
			*self.replay_buffers["val"], 
			**self.shared_replay_buffers_params, 
			**self.replay_buffers_params["val"],
			generator=_torch_rng
		)
	
	def test_dataloader(self) -> TRAIN_DATALOADERS:
		_torch_rng = torch.Generator()
		_torch_rng.manual_seed(self._seed)

		return WrapperReplayBufferEnsemble(
			*self.replay_buffers["test"], 
			**self.shared_replay_buffers_params, 
			**self.replay_buffers_params["test"],
			generator=_torch_rng
		)


	def __del__(self):
		self._cleanup_data()

	@property
	def batch_size(self) -> int:
		if self.squeeze_batch:
			return self._batch_size
		else:
			return torch.Size([len(self.scene_names["train"]), self._batch_size // len(self.scene_names["train"])])
	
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