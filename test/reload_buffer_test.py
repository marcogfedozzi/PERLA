# This scripts aims at collecting observations resulting from the application
# of fixed policies to env's interactions with the environment.
# 
# Each trajectory is stored separately, and is characterized by the motion
# of a single object in front of env.
# 
# Each dataset has a fixed set of controller's parameters.
#
# The collection of observations begins T1 seconds before the object starts
# moving, and ends T2 seconds after the object stops moving.
#
# Q: should I create a new environment for every object?
# A: no, I can save time by having a single environment with N objects, and
# simply storing as separate trajectories the observations resulting from the
# interaction with each object. I need to make sure that object controller samples each object
# once for a scene, and I should close a scene as soon as all objects have been moved.
#
# 

from torchrl.data.replay_buffers.utils import Flat2TED
import hydra
from omegaconf import DictConfig, OmegaConf
import random
import torch
import os
import logging
from tqdm import tqdm
import gc

import numpy as np

import torchrl
from torchrl.data import TensorDictReplayBuffer, H5StorageCheckpointer, FlatStorageCheckpointer, LazyMemmapStorage, SamplerWithoutReplacement
from torchrl.collectors import SyncDataCollector
from torchrl.envs import ExcludeTransform

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv

import tempfile
import shutil
from contextlib import nullcontext

from pathlib import Path
from tensordict import is_tensor_collection
import json
from torchrl.data.replay_buffers.utils import _save_pytree

from tensordict.memmap import MemoryMappedTensor
from tensordict import TensorDict
from torchrl._utils import _STRDTYPE2DTYPE

# TODO: see https://pytorch.org/rl/0.6/reference/data.html#checkpointing-replay-buffers to compress saved information

class TestCheckpointer(FlatStorageCheckpointer):
	""" Custom checkpointer to avoid saving memmap files when using temporary directories."""

	def dumps(self, storage, path):
		
		self._save_shift_is_full(storage)
		path = Path(path)
		path.mkdir(exist_ok=True)

		if not storage.initialized:
				raise RuntimeError("Cannot save a non-initialized storage.")
		metadata = {}
		_storage = storage._storage
		for hook in self._save_hooks:
				_storage = hook(_storage, path=path)
		if is_tensor_collection(_storage):
				if (
						_storage.is_memmap()
						and _storage.saved_path
						and Path(_storage.saved_path).absolute() == Path(path).absolute()
				):
						print(os.listdir(path))
						print("-----------------------------------")
						print(f"Refreshing memmap at {path}")
						print(f"Pre refresh storage: {_storage}")
						# Storage at this point is squeezed, we do not have a "next" entry
						# What we are doing with the memmap refresh:
						#
						# sotrage.memmap_refresh calls tensordictbase.load_memmap
						# load_Memmap unlocks the memmap and then loads the tensorict FROM disk
						# it then calls the _load_memmap function from the TensorDict
						# this creates a MemoryMappedTensor from a filename
						# 
						# I have no idea when and how this updates the underlying memmap files on disk
						# to remove the "next" entries.
						# Is there a chance that the "next" is not removed, but the remaining files
						# are actually correctly updated?
						# Also, isn't it better at this point to just avoid the LazyMemmapStorage
						# and instead collect data to then dump? This might load too much data in RAM though,
						# but I could make up with that by dumping often... I think.

						_storage.memmap_refresh_()
						print(os.listdir(_storage.saved_path))
						print(f"Post refresh storage: {_storage}")
						# Storage at this point is STILL squeezed, we do not have a "next" entry
						# however, the underlying memmap folders do not reflect this change,
						# as the "next" entries are still there.

						print("###############################àà")
				else:
						print(f"Creating memmap at {path}")
						
						# try to load the path and overwrite.
						_storage.memmap(
								path,
								copy_existing=True,  # num_threads=torch.get_num_threads()
						)
				is_pytree = False
		else:
				_save_pytree(_storage, metadata, path)
				is_pytree = True

		with open(path / "storage_metadata.json", "w") as file:
				json.dump(
						{
								"metadata": metadata,
								"is_pytree": is_pytree,
								"len": storage._len,
						},
						file,
				)
	def loads(self, storage, path):
		with open(path / "storage_metadata.json") as file:
			metadata = json.load(file)
		is_pytree = metadata["is_pytree"]
		_len = metadata["len"]
		if is_pytree:
			if self._load_hooks:
				raise RuntimeError(
					"Loading hooks are not compatible with PyTree storages."
				)
			path = Path(path)
			for local_path, md in metadata["metadata"].items():
				# load tensor
				local_path_dot = local_path.replace(".", "/")
				total_tensor_path = path / (local_path_dot + ".memmap")
				shape = torch.Size(md["shape"])
				dtype = _STRDTYPE2DTYPE[md["dtype"]]
				tensor = MemoryMappedTensor.from_filename(
					filename=total_tensor_path, shape=shape, dtype=dtype
				)
				# split path
				local_path = local_path.split(".")
				# replace potential dots
				local_path = [_path.replace("_<dot>_", ".") for _path in local_path]
				if storage.initialized:
					# copy in-place
					_storage_tensor = storage._storage
					# in this case there is a single tensor, so we skip
					if local_path != ["_-single-tensor-_"]:
						for _path in local_path:
							if _path.isdigit():
								_path_attempt = int(_path)
								try:
									_storage_tensor = _storage_tensor[_path_attempt]
									continue
								except IndexError:
									pass
							_storage_tensor = _storage_tensor[_path]
					_storage_tensor.copy_(tensor)
				else:
					raise RuntimeError(
						"Cannot fill a non-initialized pytree-based TensorStorage."
					)
		else:
			_storage = TensorDict.load_memmap(path)
			if storage.initialized:
				dest = storage._storage
			else:
				# TODO: This could load the RAM a lot, maybe try to catch this within the hook and use memmap instead
				dest = None

			print("Applying load hooks ", self._load_hooks)
			print("pre hooks storage: ", _storage)
			print("--------------------------------------")
			for hook in self._load_hooks:
				_storage = hook(_storage, out=dest)
			print("post hooks storage: ", _storage)
			print("--------------------------------------")
			print(storage._storage)
			print("*************")

			if not storage.initialized:
				from torchrl.data.replay_buffers.storages import LazyMemmapStorage

				if (
					isinstance(storage, LazyMemmapStorage)
					and storage.scratch_dir
					and Path(storage.scratch_dir).absolute() == Path(path).absolute()
				):
					print("Storage Loading memmap")
					storage._storage = TensorDict.load_memmap(path)
					storage.initialized = True
				else:
					# this should not be reached if is_pytree=True
					print("Init storage")
					storage._init(_storage[0])
					storage._storage.update_(_storage)
			elif (
				storage._storage.is_memmap()
				and storage._storage.saved_path
				and Path(storage._storage.saved_path).absolute()
				== Path(path).absolute()
			):
				# If the storage is already where it should be, we don't need to load anything.
				print("Refreshing memmap storage")
				storage._storage.memmap_refresh_()

			else:
				storage._storage.copy_(_storage)
		storage._len = _len
		print(_storage)
		print(";;;;;;;;;;;;;;;;;;;;;;;")
		print(storage._storage)
		print("]]]]]]]]]]]]]]]]]]]][[[[[[[[[[[[]]]]]]]]]]]]")


@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="dataset_cnlzd")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	run_dir_name =  cfg.logging.name
	dirpath = os.path.join(cfg.dataset.path, run_dir_name)
	scratch_dir = os.path.join(dirpath, 'storage')

	# -- Reload -- #
	with tempfile.TemporaryDirectory() as dumpdir:
		buffer: TensorDictReplayBuffer = hydra.utils.instantiate(cfg.buffer, storage=dict(scratch_dir=dumpdir), batch_size=10)
		#buffer.storage.checkpointer = None
		#buffer.storage.checkpointer = TestCheckpointer()
		#buffer.storage.checkpointer = FlatStorageCheckpointer()
		print(buffer.storage.checkpointer)
		
		buffer.load(dirpath)
		print("Len buffer ", len(buffer))
		buffer._batch_size = 10
		buffer.set_sampler(SamplerWithoutReplacement(drop_last=True, shuffle=False))
		print(buffer)
		print(os.listdir(dumpdir)) #os.path.join(dumpdir, "storage")))

		# -- Cleanup -- #
		# probably not needed, but just in case

		buffer.empty()

		del buffer
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()