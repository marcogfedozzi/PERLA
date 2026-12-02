# If you haven't done so yet, go check the `collect_trajectory_minimal.py` file in this folder
# for a more streamlined data collection process.
# Here we add a couple of utility functions and checks that make the collection more
# efficient or do some cleanup for us.
#
# Instead of individual steps (as done in the minimal example), we use a Collector to execute fast environment updates in batches
# 
# Collector: what will actually apply the policy to the environment. 
#		 Differently from running the control inside a python loop, e.g.
#		 ```
#		 x = env.reset()
#		 while ...:
#				action = policy(x)
#				x = env.step(action)
#		 ```
#		 The Collector allows parallel execution of multiple environments, among other things

import errno
import gc
import logging
import os
import random
import shutil
import tempfile
import time
from contextlib import nullcontext
from functools import partial

import hydra
import mujoco
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from torchrl.collectors import SyncDataCollector
from torchrl.data import (
    FlatStorageCheckpointer,
    TED2Flat,
    TensorDictReplayBuffer,
    TensorStorageCheckpointer,
)
from torchrl.envs import ExcludeTransform

import perla
from perla.actors import CoordinatedPolicy
from perla.envs import MIMoToysEnv

# We might specify to transform the data collected in order to remove the redundant 
# items (the `next` entry for an observation is also the default value of the next time step),
# with the `torchrl.data.TED2Flat` hook of the `torchrl.data.replay_buffers.checkpointers.FlatStorageCheckpointer``.
# However, this currently may skip deleting the redundant files, even tho it correctly applies
# the transform.
# See https://pytorch.org/rl/0.7/reference/data.html#ted-format

def _is_next_redundant(buffer: TensorDictReplayBuffer, dumpdir: str) -> bool:
	_ckpt: TensorStorageCheckpointer = buffer.storage.checkpointer

	is_flat = isinstance(_ckpt, FlatStorageCheckpointer)

	has_flat2ted = False
	if hasattr(_ckpt, "_save_hooks"):
		for hook in _ckpt._save_hooks:
			if isinstance(hook, TED2Flat):
				has_flat2ted = True
				break
	exists_next = os.path.exists(os.path.join(dumpdir, "storage", "next"))

	return (is_flat or has_flat2ted) and exists_next

def retrying_rmtree(d):
	# Recent versions of linux and/or python started exhibiting issues when removing trees of directories.
	# This forces a retry for 3 time, and eventually gives up and continues without throwing the error.

	for _ in range(3):
		try:
			return shutil.rmtree(d)
		except OSError as e:
			if e.errno == errno.ENOTEMPTY or e.strerror == "Directory not empty":
				# wait a bit and try again up to 3 tries
				time.sleep(0.1)
			elif e.errno == errno.ENOENT:
				if os.path.exists(d):
					time.sleep(0.1)
			else:
				raise

	return shutil.rmtree(d, ignore_errors=True)
# ----- ///////////////// ----- #

@hydra.main(version_base="1.3.2", config_path="config", config_name="default")
def main(cfg: DictConfig):
	# -- Prep work -- #
	# Logging level for messages to be displayed on the command line
	perla.utils.set_logging(cfg.loglevel)

	# Setting all seeds for reproducibility
	np.random.seed(cfg.simulation.seed)
	torch.manual_seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)


	
	# -- Environment -- #

	env: MIMoToysEnv = perla.utils.make_env(cfg)

	# -- Policy -- #

	policy: CoordinatedPolicy = perla.utils.make_policy(cfg, env)


	# -- Preparation -- #

	logging.info("Made Policy")


	run_dir_name =  cfg.logging.name
	dirpath = os.path.join(cfg.dataset.path, run_dir_name)

	if not(cfg.overwrite) and os.path.exists(dirpath):
		logging.warning(f"Directory {dirpath} already exists, skipping this run. Use 'overwrite=true' to overwrite it.")
		return

	aux_path = os.path.join(dirpath, "aux_data.pt")

	# Saving data as TensorDict
	# both state and action data will be stored in a single memmap file;
	# however, auxiliary metadata such as each trajectory length and the active joints
	# will be stored in a separate dictionary, as they are not batched data.

	# See here https://github.com/pytorch/rl/tree/main/torchrl/data/datasets for examples on datasets provided
	# as custom ReplayBuffers

	aux_data = {}

	try:
		aux_data["active_joints"] = policy.active_joints
	except AttributeError:
		logging.warning("Policy does not have active_joints attribute. Ignore this is random policy is being used.")
		pass
	aux_data.update(env.scene_data)

	# -- Collector -- #
	logging.info("Making the Collector")

	collector: SyncDataCollector = hydra.utils.instantiate(
		cfg.collector, 
		create_env_fn=env, 
		policy=policy,
		postproc=ExcludeTransform(
			"eye_left_trsf", "eye_right_trsf", 
			("next", "eye_left_trsf"),
			("next", "eye_right_trsf"), 
			"achieved_goal", "desired_goal",
			("next", "achieved_goal"),
			("next", "desired_goal"),
			"collector")
	)
	logging.info("Made the Collector")

	# -- Collection -- #

	pbar = tqdm(total=collector.total_frames)

	# We might want to store data in a temporary directory, and to only move it after the 
	# buffer has been dumped.
	# This might come in handy if using a `torchrl.data.LazyMemmapStorage`, that already writes 
	# data to the disk when extended.
	# If the storage directory `dirpath` is on another file system (e.g. a NAS), and we are using a 
	# small batch size, moving only at the end will do one single (large) write instead of multiple
	# (smaller) ones. 

	with tempfile.TemporaryDirectory() if cfg.dataset.use_tempdir else nullcontext(dirpath) as dumpdir:
		# -- Buffer -- #

		logging.info(f"Storing data inside directory {dumpdir}")

		scratch_dir = os.path.join(dumpdir, 'storage') 

		buffer: TensorDictReplayBuffer = hydra.utils.instantiate(cfg.buffer, storage=dict(scratch_dir=scratch_dir))

		for data in collector:
			pbar.update(data.numel())
			buffer.extend(data[::cfg.simulation.skip])
		
		buffer.dump(dumpdir)

		if _is_next_redundant(buffer, dumpdir):
			logging.info("Removing 'next' folder, containing duplicate data after the flattening done by the checkpointer.")
			retrying_rmtree(os.path.join(dumpdir, "storage", "next"))
		
		if cfg.dataset.use_tempdir:
			logging.info(f"Moving data from {dumpdir} to {dirpath}")
			shutil.move(dumpdir, dirpath)

	# -- Saving -- #

	torch.save(aux_data, aux_path)
	
	with open(os.path.join(dirpath, "config.yaml"), "w") as f:
			OmegaConf.save(cfg, f)

	# Save the complete XML of the scene
	mujoco.mj_saveLastXML(os.path.join(dirpath, "scene.xml"), env.model)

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
	perla.utils.register_resolvers()
	main()