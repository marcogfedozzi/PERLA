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

from torchrl.data import TensorDictReplayBuffer, FlatStorageCheckpointer, TED2Flat, TensorStorageCheckpointer
from torchrl.collectors import SyncDataCollector
from torchrl.envs import ExcludeTransform

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.envs import MIMoToysEnv

import tempfile
import shutil
from contextlib import nullcontext
import time
import errno
import mujoco


# TODO: see https://pytorch.org/rl/0.6/reference/data.html#checkpointing-replay-buffers to compress saved information

def _is_next_redundant(buffer: TensorDictReplayBuffer, dumpdir: str) -> bool:
	out = False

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
	"""Recent versions of linux and/or python started exhibiting issues when remving trees of directories.
	This forces a retry for 3 time, and eventually gives up and continues without throwing the error.
	"""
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

		buffer: TensorDictReplayBuffer = hydra.utils.instantiate(cfg.buffer, storage=dict(scratch_dir=scratch_dir))

		for i, data in enumerate(collector):
			pbar.update(data.numel())
			buffer.extend(data[::cfg.simulation.skip])
		
		buffer.dump(dumpdir)

		if _is_next_redundant(buffer, dumpdir):
			logging.info("Removing 'next' folder, containing duplicate data after the flattening done by the checkpointer.")
			retrying_rmtree(os.path.join(dumpdir, "storage", "next"))
			#shutil.rmtree(os.path.join(dumpdir, "storage", "next"), ignore_errors=True)
		
		if cfg.dataset.use_tempdir:
			logging.info(f"Moving data from {dumpdir} to {dirpath}")
			shutil.move(dumpdir, dirpath)

	# -- Saving -- #

	torch.save(aux_data, aux_path)
	
	with open(os.path.join(dirpath, "config.yaml"), "w") as f:
			OmegaConf.save(cfg, f)

	#with open(os.path.join(dirpath, "scene.xml"), "w") as f:
	#		scene = mujoco.
	#		f.write(env.scene_composer.scene,)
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
	bbr.utils.register_resolvers()
	main()