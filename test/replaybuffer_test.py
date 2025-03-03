

import gymnasium as gym
import numpy as np

import babybotreprise as bbr

import hydra
from omegaconf import DictConfig, OmegaConf
from mimoEnv.envs.custom import MIMoCustomEnv
import tempfile
from tensordict import TensorDict
from torchrl.collectors import SyncDataCollector
from torchrl.data import ReplayBuffer, TED2Flat, LazyMemmapStorage
from torchrl.envs import GymEnv
import torch


def main():
    env = GymEnv("CartPole-v1")
    env.set_seed(0)
    torch.manual_seed(0)

    td: TensorDict = env.rollout(5)

    collector = SyncDataCollector(env, policy=env.rand_step, total_frames=200, frames_per_batch=200)
    rb = ReplayBuffer(storage=LazyMemmapStorage(200))
    #rb.register_save_hook(TED2Flat())

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, data in enumerate(collector):
            rb.extend(data)
            rb.dumps(tmpdir)
        # load the data to represent it
        td = TensorDict.load(tmpdir + "/storage/")
        print(td)

if __name__ == "__main__":
    main()