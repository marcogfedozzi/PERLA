# PERLA: Primitive Eye-hand Representation Learning Architecture

This repository helps

> three phases

# Installation

This repository contrains within itself a git submodule, a fork of the [MIMo](https://github.com/trieschlab/MIMo) repository with few added functionalities used in this process and a different project file.
Use the following line to clone this repo and the submodule:

```bash
git clone --recurse-submodules https://gitlab.iit.it/cognitiveInteraction/perla.git
```

**PERLA** is built using the [uv](https://docs.astral.sh/uv/) project manager. This means that installation is quick, the environment is lightweight and localized within this folder, and has a plethora of other nice functionalities (see `uv` installation process [here](https://docs.astral.sh/uv/getting-started/installation/)).


There is no need to manually create a virtual environment or install any dependency, as `uv` will take care to install the necessary requirements the first time it is used to run a script in this project.

There are a few dependencies that are used only for the statistical evaluation procedure, and these are not installed by `uv` by default. To add them run:

```bash
.../perla$ uv sync --all-extras
```

# Configuration files and Modularity

One of the defining features of **PERLA** is its modularity: every parameter and component can be modified easily from command-line by using `yaml` configuration files and the [Hydra](https://hydra.cc/docs/intro/) configuration resolver (already specified as a dependency of this project, no extra install required).
At the same time, the main library is oblivious to the presence of Hydra, meaning that any class can be insantiated -- and every function called -- simply by providing the required parameters.
What Hydra enables is to use configuration files to define entire modules, potentially nested, so that the scripts calling them do not need to know the particular instantiation.

As an example, consider the training process described below in [Self-Supervised Pretraining](#self-supervised-pretraining): if we give a look at the source code of the example in [train_network.py](/examples/train_nets/train_network.py) we see the following lines

```python
...
@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):

	...
	
	module: _LightningModule = hydra.utils.instantiate(cfg.module)
```

Hydra requires to decorate the `main` function pointing at the default configuration file to use when running the script. Note that another configuration file can be instead using at runtime by specifying it in the command line

```bash
.../perla$ uv run examples/train_nets/train_network.py --config-name another_config
```

The only thing this code knows about the `module` is that it should be an instance of a subclass of `_LightningModule` (defined in [perla/training/utils.py](/src/perla/training/utils.py)).
In the [default](/examples/train_nets/config/default.yaml) config file used the architecture of the network to train is defined by referring to another config file in the line

```yaml
defaults:
	...
  - variants/net: simclr_tt_visppc_cross
```

We could change the entire structure of the network by simply pointing to another one in the configuration file

```yaml
defaults:
	...
  - variants/net: simclr_tt_visppc
```

Or even from the command line, without ever touching a file

```bash
.../perla$ uv run examples/train_nets/train_network.py variants/net=simclr_tt_visppc
```

More information about how to do parameter override from the command line can be found on the [Hydra tutorial](https://hydra.cc/docs/tutorials/intro/) page, and the definition of the config tree structure for each example directory can be found in the README files provided there.

# Running

Using `uv` means that scripts have to be run using the following command:

```bash
.../perla$ uv run <scriptname>
```

The functionalities of **PERLA** library are shown with a few example scripts located under the [examples](/examples/) directory. These can be used for all three phases of the representation formation and evaluation:
- collecting newborn-like multimodal data from simulation, see [Data Collection](#data-collection);
- training Self-Supervised Learning models on that data, see [Self-Supervised Pretraining](#self-supervised-pretraining);
- training and evaluating probes on those pretrained models, see [Probing Representations](#probing-representations);


## Data Collection

The [collect_data](/examples/collect_data/) scripts are used to run policies on randomized environments to gather the multimodal observations of a trajectory.
The collection process follows the same one used for running Reinforcement Learning (RL) training, as a policy uses observations coming from and environment to generate an action, which is then itself used to step the environment to the following time instant.
In RL the observations would be used to fill a Replay Buffer and train the policy itself. Here we assume the policy is fixed, having only an exploratory purpose. The Replay Buffer is filled with the entire trajectory, and then its content is stored into memory (or, if using a memmapped storage for the replay buffer, the content is stored immediately after its collection).

The default collection process can be run with

```bash
.../perla$ uv run examples/collect_dataset.py
``` 

and this will proceed to generate one trajectory in which MIMo is controlled with the prereaching-inspired policy.
The details of the trajectory and control process are defined in the [config/collect.yaml](/examples/collect_data/config/collect.yaml) configuration file. By default the trajectory will be stored under the `data` directory and it will be saved in memmapped files. These are non-human-readable binary representations (i.e. images collected cannot be viewed as-is), but two utilities are provided for generating medias:
- [record_trajectory](/examples/collect_data/utils/record_trajectory.py): uses the configuration file to generate a new environment and run a policy in it, composing images into a video.
- [replay_trajectory](/examples/collect_data/utils/replay_trajectory.py): instead of generating a new environment, this reloads the buffer stored from a previous run, and generates a video out of it.

Each trajectory stored is given an identifier, composing the random seed used to generate the environment and some of the most important parameters of the run. The name is defined in the `logging.name` property of the configuration file, obtained by automatically composing information from the entire config.

A more in-depth explanation of the collection process and the parameters of the run can be found in that example directory [README](/examples/collect_data/README.md) file.

## Self-Supervised Pretraining

Deep Neural Network are trained on the data collected in the previous step to form encoded representations of each observed state. The code for this can be found in the [train_nets](/examples/train_nets/) subdirectory within the example one.
The main script is [train_network.py](/examples/train_nets/train_network.py) that, thanks to Hydra usage, can be reused to train any type of network (see later section on probing [Training Linear Probes on Pretrained Backbones](#training-linear-probes-on-pretrained-backbones)).
Training uses [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable) as an interface to regular PyTorch, reducing code redundancy. For this reason, only a `datamodule` and a `module` are necessary, while the training process is handled by a `trainer`. The `datamodule` can edit the data with a series of `transforms`, while `callbacks` are used to manage the training process and logging progress.

A training instance can be run with 

```bash
.../perla$ uv run examples/train_nets/train_network.py
```

where, again, Hydra parameters can be modified from the command line

```bash
.../perla$ uv run examples/train_nets/train_network.py trainer.min_epochs=10 embedding_size=128
```

and parameters group are already provided for convenience

```bash
.../perla$ uv run examples/train_nets/train_network.py variants/regime=scarcity module/optimizer=sgd
```

The default training is conducted with a "Visuomotor Contrastive Learning Through Time" model, defined as `LitVisPPC_Cross_SimCLR_TT` in [perla/training/simclr_tt.py](/src/perla/training/simclr_tt.py), where Contrastive Learning is used to bring projected encodings closer both in time and across modality.

![LitVisPPC_Cross_SimCLR_TT](/media/simclr-tt-cross.png)

See the training [README](/examples/train_nets/README.md) for more information on the training parameters and on the network.

### Checkpointing

Each run is by default checkpointed using [wandb](https://forge.coreweave.com/wandb), allowing to visualize the results of each run, and anything logged along with it, from an online dashboard. A free account is requested to use this feature, but know that the weights of the models trained are not uploaded to the platform, and are instead stored locally (by default under the `models` directory). Each run can be retrieved given the `entity_name` (your username/team on `wandb`), its `project_name` (e.g. "simclr_tt_visppc_cross") and `run_id` (e.g. "014eb55f").
The usage of a [wandb logger](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.loggers.wandb) means that each checkpoint is stored locally at `models/<project_name>/<run_id>`.
This will be used to resume pretrained runs for probing later on.

## Probing Representations

The previous pretraining process used the pretext task of Contrastive Learning to learn to efficiently compress information, thus forming a representation of each observed state. We are interested into what these representations contain, and we will use a simple method to extract information from them, *probing*. This consists into taking a pretrained network, such as an instance of **LitVisPPC_Cross_SimCLR_TT**, extracting only the encoding part (that depends on what intermediate representation we care for), freezing its weight and connecting a new small network on top of that. This network, called a *probe* will be trained with a supervision signal to classify or regress to some quantity we might be interested in, by looking at the encoding that the frozen backbone generates for a given observation.

### Collecting new Trajectories

As we might want to compare backbones trained on different versions of the dataset (e.g. one with visually-elicited vs. one with randomly-elicited reaching) we need to train the probes on a novel instance of the dataset, to avoid favoring any representation. The approach chosen here is to use the same environment presented in [Data Collection](#data-collection) but placing only **1** toy in the around MIMo, and having it move randomly in front of it for the entire duration of the trajectory. The **Oracle** policy is used, thus making MIMo's eyes look directly at the floating toy, and moving the hands towards it.

The collection reuses the same code that collected the original dataset, with the differences in the environment and policy described in the [collect_oracle.yaml](/examples/collect_data/config/collect_oracle.yaml) configuration file.

```bash
.../perla$ uv run examples/collect_dataset.py --config-name collect_oracle
``` 

### Training Linear Probes on Pretrained Backbones

The probes themselves can be either nonlinear or linear. The defaul value used here is linear, although a nonlinear implementation is also provided. The simpler the probe, the more the data extracted can be understood to be encoded in the frozen representations, instead of being manipulated by the probe itself.

As happened in the data collection, the training procedure reuses existing code, in this case the one for training presented in the [Self-Supervised Pretraining](#self-supervised-pretraining) section. While the structure of the network itself is quite different from the one used in pretraining, as here we have a Supervised Learning approach, the high modularity of the implmentatation allows for the different configuration to be expressed entirely through the configuration file, while the script is unmodified. For details on the actual probing implementation and operation check the dedicated [README](/examples/train_nets/README.md) file.

The command for training a probe becomes:

```bash
.../perla$ uv run examples/train_nets/train_network.py --config-name train_probe
```

Note that the parameter ``

### Evaluating the Probes


# Useful links while developing

python -m mujoco.viewer --mjcf=/path/to/some/mjcf.xml

