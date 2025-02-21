import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from typing import Dict, Optional
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os

class PrereachingDataset(Dataset):
    def __init__(self, 
                 pt_path: str, 
                 observation_window: int = 1,
                 last_is_future: bool = False,
                 transform = None):
        """
        PyTorch Dataset for transition data
        """
        
        data = torch.load(pt_path, mmap=True)
        self.states = data['states']
        self.actions = data['actions']
        self.trajectory_lengths = data['trajectory_lengths']
        
        # Number of transitions to put together
        self.observation_window = observation_window

        # Consider the last observation in the window as the future state
        self.last_is_future = last_is_future

        # Optional transformation
        self.transform = transform
        
        # Precompute cumulative trajectory lengths
        self._traj_real_len = self.trajectory_lengths - (self.observation_window - 1)
        self._cum_traj_len = torch.cumsum(self._traj_real_len, dim=0)

    def __len__(self):
        return torch.sum(self._traj_real_len)

    def __getitem__(self, index):
        # Find trajectory index
        traj_idx = torch.searchsorted(self._cum_traj_len, index, right=True)
        
        # Transition index within trajectory
        transition_index = index - (0 if traj_idx == 0 else self._cum_traj_len[traj_idx-1])

        # Extract data
        states  = self.states[traj_idx, transition_index:transition_index+self.observation_window]
        actions = self.actions[traj_idx, transition_index:transition_index+self.observation_window]
        rewards = self.rewards[traj_idx, transition_index:transition_index+self.observation_window]
        dones   = self.dones[traj_idx, transition_index:transition_index+self.observation_window]

        # Apply optional transforms
        if self.transform:
            states = torch.stack([self.transform(state) for state in states])

        return {
            'states': states,
            'actions': actions.float(),
            'rewards': rewards.float(),
            'dones': dones
        }
    
    def _get_x(self, batch, slice):

        # shape [B, T, C, (H, W)]

        return {
            'states':   batch['states' ][:, slice],
            'actions':  batch['actions'][:, slice],
            'rewards':  batch['rewards'][:, slice],
            'dones':    batch['dones'  ][:, slice]
        }
    
    @property
    def has_future(self):
        return self.last_is_future and self.observation_window > 1 
    
    @property
    def has_past(self):
        return self.observation_window > 1 + int(self.last_is_future)
    
    @property
    def _future_index(self):
        return self.observation_window - 1 if self.has_future else None
    
    @property
    def _present_index(self):
        return self.observation_window - (1 + int(self.has_future))
    
    @property
    def _past_index(self):
        return self._present_index - 1 if self.has_past else None
    
    def get_future(self, batch, keepdims=False):
        assert self.has_future, "Future states are only available when observation_window > 1 and last_is_future=True"

        if keepdims:
            return self._get_x(batch, np.s_[self._future_index:])
        else:
            return self._get_x(batch, np.s_[self._future_index])
    
    def get_past(self, batch):
        assert self.has_past, "Past states are only available when observation_window > 1"

        return self._get_x(batch, np.s_[:self._past_index+1])
    
    def get_current(self, batch, keepdims=False):

        if keepdims:
            return self._get_x(batch, np.s_[self._present_index:self._present_index+1])
        else:
            return self._get_x(batch, np.s_[self._present_index])
        
class UintToFloatImage:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() / 255.0

def main():
    import os
    # Example usage

    dir_path = os.path.dirname(os.path.realpath(__file__))
    path_name = os.path.join(dir_path, '..', 'data')

    """
    dataloader = create_trajectory_dataloader(
        os.path.join(path_name, 'trajectories.h5'), 
        batch_size=32, 
        shuffle=True
    )
    
    # Iterate through the dataloader
    for batch in dataloader:
        print("Batch States Shape:", batch['states'].shape)
        print("Batch Actions Shape:", batch['actions'].shape)
        print("Trajectory Lengths:", batch['lengths'])
        break
    """

    observation_window = 1

    # Create a TransitionDataset
    transition_dataset = TransitionDataset(
        os.path.join(path_name, 'trajectories.h5'),
        observation_window=observation_window, last_is_future=True)
    
    dataloader = DataLoader(
        transition_dataset, 
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )


    # Iterate through the dataloader

    #for batch in dataloader:
    #    print("Batch States Shape:", batch['states'].shape)
    #    print("Batch Actions Shape:", batch['actions'].shape)

    #    print("Current States Shape:", transition_dataset.get_current(batch, True)['states'].shape)
    #    print("Future States Shape:", transition_dataset.get_future(batch, True)['states'].shape)
    #    print("Past States Shape:", transition_dataset.get_past(batch)['states'].shape)
    #    break

    # Plotting

    batch = next(iter(dataloader))

    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(1, observation_window, figsize=(10, 5))
    if observation_window == 1:
        ax = [ax]

    for i in range(observation_window):
        ax[i].imshow(batch['states'][0, i])
        ax[i].axis('off')

        action = (batch['actions'][0, i].numpy() * 100).astype(np.int32) / 100

        if transition_dataset.has_past and i <= transition_dataset._past_index:
            title = f"t {-transition_dataset._past_index-1 + i} A {action}"
        elif i == transition_dataset._present_index:
            title = f"t 0 A {action}"
        elif transition_dataset.has_future and i >= transition_dataset._future_index:
            title = f"t + {i - transition_dataset._present_index} A {action}"

        ax[i].set_title(title)
    
    plt.show()

def timebatch():

    import time
    import os
    import torchvision.transforms as T
    import psutil

    dir_path = os.path.dirname(os.path.realpath(__file__))
    path_name = os.path.join(dir_path, '..', 'data')

    #for chunk_size_mb in [100, 400, 1000]:

    for batch_size in [32, 64]:

        for observation_window in [1, 4, 8]:

            # Create a TransitionDataset
            transition_dataset = TransitionDataset(
                os.path.join(path_name, 'train_torch_trajectories.pt'),
                observation_window=observation_window, last_is_future=True,
                transform=T.Compose([UintToFloatImage(), T.Normalize(mean=0.5, std=0.5)])
            )

            dataloader = DataLoader(
                transition_dataset, 
                batch_size=batch_size,
                shuffle=False,
                num_workers=16,
            )

            N_REP = 100

            start = time.perf_counter()

            for _ in range(N_REP):
                batch = next(iter(dataloader))

            duration = time.perf_counter() - start

            avg_time = duration / N_REP


            print(f"Batch {batch_size} | Observation win: {observation_window} | Average time per batch: {avg_time:.6f} seconds")

if __name__ == '__main__':
    timebatch()