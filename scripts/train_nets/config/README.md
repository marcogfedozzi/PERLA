# Training Config

Brief explanation of each config group.
Only the most important parameters are documented here, while the function of the others is assumed to be easily deduced from their naming convention or usage.

- `default.yaml`: the base configuration, used to train the VM-CLTT model presented in the Thesis (here `simclr_tt_visppc_cross`);
- `sweep_simclr_tt.yaml`: shows an example of how to use wandb sweeps to test how different parameters impact the validation loss;
- `train_probe.yaml`: the configuration used to train the regression probe on top of pretrained backbones;

## Callbacks

The callbacks that can be associated with a PyTorch Lightning Trainer instance. Some of them represent existing solutions (e.g. `checkpoint.yaml`, `progressbar.yaml`) while others are custom-made to log specific data (e.g. `logpacmap.yaml`).

## Datamodule

The general properties of the Lightning datamodule used to fetch the data to tain a network on.
A Datamodule forms a dataset by sampling a specific number of trajectories from the full list of stored ones.

### Replay Buffer Params

Configs that specify whether each batch should contain samples from all the trajectories in the dataset, or only a subgroup of them, different each time. Used to limit the variability in a batch.

- `datapath`: where the trajectories to load are stored;
- `batch_size`: how many samples to load in each batch;
- `train_val_split`: if present specifies the proportion of the loaded set that should be reserved for training, while the rest is used for validation. Ignored if `train_size` and `val_size` are specified; 
- `train_size`: how many trajectories to load in the training set;
- `val_size`: "" validation set
- `test_size`: "" test set

### Scene Params

Used to filter the desired training trajectories from the full list of those stored. The match is done based on the name of the trajectory, so all and only those parameters used in the naming convention can be selected. All the conditions posed by the parameters are in AND with each other.

- `seed`: either an int, a list of valid seeds (`[<seed_1>, ..., <seed_N>]`), or a tuple (`${tuple:<first>,<last>}`). Only trajectories with this/ these seed/seeds will be selected;
- `weights`: Defines the type of babbling as weights in the mixed target_scheduler, used to filter desired trajectories. Named groups for the main configs are provided (`saliency`, `agnostic`, `oracle`);

### Val Scene Params

As [Scene Params](#scene-params) but for the validation set.

### Test Scene Params

As [Scene Params](#scene-params) but for the test set.

## Logger

Defines the logger used to log the training, `wandb` is the default one.

## Module

Collects all the parameters for the trained Neural Network module.

- `loss`: modules implementing different loss functions: `simclr_loss.yaml` and `moco_loss.yaml` for contrastive learning, `l1` or `l2` losses for supervised learning;
- `lr_scheduler`: different learning rate schedulers;
- `optimizer`: few weights update optimizers
- `ppc_encoder`: networks encoding proprioceptive (one-dimensional) information, currently only fully connected implementations;
- `projector`: fully connected networks used to project hidden embeddings;
- `vis_encoder`: networks encoding vision (three-dimensional being RGB colored) information, can use either standard convolution blocks or ResNet-like blocks;

The config file for the default VM-CLTT [simclr_tt_visppc_cross.yaml](module/simclr_tt_visppc_cross.yaml) contains further documentation on its parameters.


## Trainer

...

## Transforms

...

## Variants