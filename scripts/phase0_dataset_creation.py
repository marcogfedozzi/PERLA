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

import gymnasium as gym
import numpy as np

from tensordict import TensorDict
from tensordict.nn import TensorDictModule

import torchrl
from torchrl.data import TensorDictReplayBuffer, ReplayBuffer, LazyMemmapStorage, TED2Flat
from torchrl.collectors import SyncDataCollector
from torchrl.envs import GymEnv, TransformedEnv, ToTensorImage, ExcludeTransform

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy
from babybotreprise.vision.utils import VisionParams
from babybotreprise.touch.utils import TouchParams

@hydra.main(version_base="1.3.2", config_path="../config/dataset", config_name="default")
def main(cfg: DictConfig):
	np.random.seed(cfg.simulation.seed)
	random.seed(cfg.simulation.seed)

	bbr.utils.set_logging()

	vision_params = VisionParams(**dict(cfg.env.vision))
	touch_params = TouchParams(cfg.env.version)

	env: GymEnv = TransformedEnv(
			GymEnv("MIMoToysEnv-v0",
				init_pose=cfg.env.pose,
				vision_params=vision_params.params, 
				vision_class=vision_params.vision_class, 
				proprio_params={'components': cfg.env.proprio}, 
				touch_params=touch_params.params,
				render_mode="rgb_array",
				scene_params=dict(cfg.scene),
				is_toy_control_active=True,
				goals_in_observation=False),
			ToTensorImage(from_int=True, 
				 in_keys=["eye_left", "eye_right"], 
				 out_keys=["eye_left_trsf", "eye_right_trsf"],
				 dtype=torch.float32)
	)
	env.set_seed(cfg.simulation.seed)
	env.auto_register_info_dict()
	
	# -- Reflexive Policy -- #

	policy = TensorDictModule(
		ReflexivePolicy(env, 
			cfg.prereaching_reflex, cfg.env.control, cfg.grasp_reflex, 
			vision_params, touch_params, 
			vis_device=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
		),
		in_keys=["eye_left_trsf", "eye_right_trsf"],
		out_keys=["action", "targets_xpos", "target_xquat"]

	)

	# -- Init Env -- #

	td: TensorDict = env.rollout(cfg.simulation.n_pre_steps)

	# -- Preparation -- #

	os.makedirs(cfg.dataset.path, exist_ok=True)

	run_dir_name =  f"scene_{cfg.simulation.seed}"
	dirpath = os.path.join(cfg.dataset.path, run_dir_name)
	os.makedirs(dirpath, exist_ok=True)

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
	
	aux_data["trajectory_lengths"] = torch.zeros(
		num_trajectories, 
		dtype=torch.int32
	)

	aux_data["active_joints"] = policy.active_joints

	buffer = TensorDictReplayBuffer(storage=LazyMemmapStorage(cfg.simulation.n_steps))

	# QAppears on documentation, but is not implemente in the mem storage
	# buffer.register_save_hook(TED2Flat())

	# NOTE: could use "interruptor" argument of SyncDataCollector to stop the collection
	# after having sampled all objects

	collector = SyncDataCollector(
		env, policy,
		frames_per_batch=cfg.dataset.frames_per_batch,
		total_frames=cfg.simulation.n_steps,
		max_frames_per_traj=cfg.dataset.max_trajectory_length,
		postproc=ExcludeTransform(
			"eye_left_trsf", "eye_right_trsf", 
			("next", "eye_left_trsf"), ("next", "eye_right_trsf"),
			"collector"),
	)

	pbar = tqdm(total=collector.total_frames)
	for i, data in enumerate(collector):
		pbar.update(data.numel())
		buffer.extend(data)
		buffer.dump(dirpath)


	torch.save(aux_data, aux_path)
	
	with open(os.path.join(dirpath, "config.yaml"), "w") as f:
			OmegaConf.save(cfg, f)
	
	logging.info("Completed data collection")

if __name__ == "__main__":
	main()