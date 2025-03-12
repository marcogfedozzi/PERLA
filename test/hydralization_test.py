
import hydra
from omegaconf import DictConfig, OmegaConf
import random
import torch
import os
import logging
import torchrl.envs
from tqdm import tqdm

import gymnasium as gym
import numpy as np
from matplotlib import pyplot as plt

from tensordict import TensorDict
from tensordict.nn import TensorDictModule

import torchrl
from torchrl.data import TensorDictReplayBuffer, ReplayBuffer, LazyMemmapStorage, TED2Flat
from torchrl.data import Binary, UnboundedContinuous, Composite, Categorical
from torchrl.collectors import SyncDataCollector
from torchrl.envs import GymEnv, TransformedEnv, ToTensorImage, ExcludeTransform, default_info_dict_reader, Compose, RenameTransform

from mimoEnv.envs.custom import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.actors import ReflexivePolicy

from babybotreprise.envs import MIMoToysEnv
from babybotreprise.visualizers import AttentionVisualizer
from babybotreprise.control.utils import IndexGetter

from torchrl.envs.gym_like import BaseInfoDictReader

OmegaConf.register_new_resolver("deg2rad", 	lambda x: float(np.deg2rad(x)))
OmegaConf.register_new_resolver("type", 	lambda x: hydra.utils.get_object(x))
OmegaConf.register_new_resolver("cls", 		lambda x: hydra.utils.get_class(x))
OmegaConf.register_new_resolver("pi_times", lambda x: float(np.pi * x))
OmegaConf.register_new_resolver("get_thetas", lambda x: [float(np.pi * i / x) for i in range(x)])

@hydra.main(version_base="1.3.2", config_path="../config", config_name="v1")
def main(cfg: DictConfig):

	# -- Environment -- #

	env: MIMoToysEnv = hydra.utils.instantiate(cfg.env)

	env.set_seed(cfg.simulation.seed)
	env.auto_register_info_dict()
	orig_keys, split_keys = env.split_keys(env.fake_tensordict())
	env.append_transform(RenameTransform(orig_keys, split_keys))

	#print(env.rollout(10))

	policy: ReflexivePolicy = hydra.utils.instantiate(cfg.policy, module=dict(env=env))

	print(env.rollout(10, policy))


if __name__ == "__main__":
	main()