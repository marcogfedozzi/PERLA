import torch
from torch import nn
import lightning.pytorch as pl
from lightning.pytorch.callbacks import LearningRateMonitor

from autoencoder import LitAutoencoder
from datamodule import LitDataModule

import os

def main():

    pl.seed_everything(42)

    scene_params = dict(
        is_rand=False,
        seed=[50, 51],
        weights=[0,1,0,0,0],
        fp='l',
        jp='d',
        np='d',
        tp='e',
        sp=0.25
    )

    

    test_scene_params = scene_params.copy()
    test_scene_params["seed"] = 49

    datapath = os.path.join(os.getcwd(), "data_local")

    datamodule = LitDataModule(
        scene_params, test_scene_params,
        datapath=datapath,
        batch_size=64,
        train_val_split=0.5
    )

    module = LitAutoencoder(
        ch_in=3,
        hidden_size=256,
        enc_ch_h=[32, 64, 128],
        dec_ch_h=[64, 32, 32, 16],
        activation_function=nn.GELU,
        dominant_eye='left'
    )

    ckpt_path = os.path.join(os.getcwd(), "models")
    os.makedirs(ckpt_path, exist_ok=True)

    trainer = pl.Trainer(
        default_root_dir=os.path.join(ckpt_path, "ae_test"),
        accelerator="gpu",
        devices=1,
        max_epochs=500,
        callbacks=[
            LearningRateMonitor("epoch"),
        ],
        fast_dev_run=10
    )

    trainer.fit(module, datamodule=datamodule)

if __name__ == "__main__":
    main()