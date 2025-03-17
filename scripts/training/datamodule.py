import torch
from torch.utils.data import DataLoader
import lightning.pytorch as pl
from lightning.pytorch.utilities.types import TRAIN_DATALOADERS
from copy import copy
import os
from babybotreprise.utils import get_scene_name

from typing import Dict

import logging

class LitDataModule(pl.LightningDataModule):
    """
    Data module for loading the dataset.
    """
    def __init__(self, 
                scene_params: Dict, datapath: str, batch_size: int = 64, prefetch: int = None, 
                download_nonlocal_data: bool = False, local_datapath: str = None):

        super().__init__()
        self.scene_params = scene_params
        self.datapath = datapath
        self.batch_size = batch_size
        self.dataset = None
        self.dataloader = None
        self.download_nonlocal_data = download_nonlocal_data
        self.local_datapath = local_datapath

        self.scene_names = get_scene_name(**self.scene_params)


    def prepare_data(self) -> None:
        # Retrieve all the names of the scenes
        # Download all those data if needed

        if os.path.ismount(self.datapath):
            # If the path is a mount, we need to download the data
            if self.download_nonlocal_data:
                # Download the data
                # if local_datapath is None create a temporary directory
                # Note that this will mean recreating the dataset every time

                pass
            else:
                logging.warning(f"Data at {self.datapath} is not local. Loading the data from the mount will incur in extra time for each sample.")
                pass
        
       

    def setup(self, stage: str) -> None:
        # Perform splits
        replay_buffers = []

        # split scene names

        # only use the scenes of the current stage

        for scene_name in self.scene_names:
            # Create a replay buffer for each scene
            # Load the data in the replay buffer
            pass
        
        # Create a ReplayBufferEnsemble
        pass

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True)