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
from torchrl.data import TensorDictReplayBuffer, H5StorageCheckpointer, FlatStorageCheckpointer
from torchrl.collectors import SyncDataCollector
from torchrl.envs import ExcludeTransform

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv

import tempfile
import shutil
from contextlib import nullcontext

# TODO: see https://pytorch.org/rl/0.6/reference/data.html#checkpointing-replay-buffers to compress saved information

class TestCheckpointer(FlatStorageCheckpointer):
	""" Custom checkpointer to avoid saving memmap files when using temporary directories."""

	def dumps(self, storage, path):
		from pathlib import Path
		from tensordict import is_tensor_collection
		import json
		from torchrl.data.replay_buffers.utils import _save_pytree
		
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
						_storage.memmap_refresh_()
						print(os.listdir(_storage.saved_path))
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


@hydra.main(version_base="1.3.2", config_path="../config/simulation", config_name="dataset_cnlzd")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)

	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	# -- Environment -- #

	env: MIMoToysEnv = bbr.utils.make_env(cfg)

	# -- Policy -- #

	policy: ReflexivePolicy = bbr.utils.make_policy(cfg, env)

	# -- Preparation -- #

	run_dir_name =  cfg.logging.name
	dirpath = os.path.join(cfg.dataset.path, run_dir_name)

	if not(cfg.overwrite) and os.path.exists(dirpath):
		logging.warning(f"Directory {dirpath} already exists, skipping this run. Use 'overwrite=true' to overwrite it.")
		return

	#os.makedirs(dirpath, exist_ok=False)

	aux_path = os.path.join(dirpath, "aux_data.pt")

	num_trajectories = env.num_sample_toys

	# Saving data as TensorDict
	# both state and action data will be stored in a single memmap file;
	# however, auxiliary metadata such as each trajctory length and the active joints
	# will be stored in a separate dictionary, as they are not batched data.

	# See https://pytorch.org/rl/0.7/reference/data.html#ted-format

	# See https://pytorch.org/rl/0.7/reference/generated/torchrl.data.TED2Flat.html#torchrl.data.TED2Flat
	# for datastorage format <-- currently not working, reason unclear

	# See here https://github.com/pytorch/rl/tree/main/torchrl/data/datasets for examples on datasets provided
	# as custom ReplayBuffers

	aux_data = {}

	try:
		aux_data["active_joints"] = policy.active_joints
	except AttributeError:
		logging.warning("Policy does not have active_joints attribute. Ignore this is random policy is being used.")
		pass
	aux_data.update(env.scene_data)
	# Appears on documentation, but is not implemente in the mem storage
	# buffer.register_save_hook(TED2Flat())
	# it is, however, called under the hood when setting a checkpointer for the buffer

	# -- Collector -- #

	collector: SyncDataCollector = hydra.utils.instantiate(cfg.collector, create_env_fn=env, policy=policy,
				postproc=ExcludeTransform(
					"eye_left_trsf", "eye_right_trsf", 
					("next", "eye_left_trsf"),
					("next", "eye_right_trsf"), 
					"achieved_goal", "desired_goal",
					("next", "achieved_goal"),
					("next", "desired_goal"),
					"collector")
	)

	# -- Collection -- #

	pbar = tqdm(total=collector.total_frames)
	with tempfile.TemporaryDirectory() if cfg.dataset.use_tempdir else nullcontext(dirpath) as dumpdir:
		# -- Buffer -- #

		logging.info(f"Storing data inside directory {dumpdir}")

		scratch_dir = os.path.join(dumpdir, 'storage') 

		#buffer: TensorDictReplayBuffer = hydra.utils.instantiate(cfg.buffer, checkpointer=None)
		buffer: TensorDictReplayBuffer = hydra.utils.instantiate(cfg.buffer, storage=dict(scratch_dir=scratch_dir))
		buffer.storage.checkpointer = TestCheckpointer()
		
		#buffer.storage.checkpointer = hydra.utils.instantiate(cfg.checkpointer)
		logging.info(f"Checkpointer: {buffer.storage.checkpointer}")
		logging.info(buffer.storage.checkpointer._save_hooks)


		for i, data in enumerate(collector):
			pbar.update(data.numel())
			buffer.extend(data[::cfg.simulation.skip])
		
		buffer.dump(dumpdir)
		
		if cfg.dataset.use_tempdir:
			logging.info(f"Moving data from {dumpdir} to {dirpath}")
			shutil.move(dumpdir, dirpath)

	# -- Saving -- #

	torch.save(aux_data, aux_path)
	
	with open(os.path.join(dirpath, "config.yaml"), "w") as f:
			OmegaConf.save(cfg, f)

	logging.info("Completed data collection")
	logging.info(f"Data is stored in {dirpath}")
	

	# -- Cleanup -- #
	# probably not needed, but just in case

	collector.shutdown()
	buffer.empty()

	del collector
	del buffer
	del policy
	del env

	gc.collect()
	
	print("# ---------------- #")

if __name__ == "__main__":
	bbr.utils.register_resolvers()
	main()