# Investigating the Representations Emerging from Coordinated Eye-Hand Movements

The scripts contained in this directory can be used as-is to replicate the results presented in the doctoral thesis "The Role of Primitive Visuomotor Coordination in the Formation of Neonatal Representations", available on [IRIS](https://hdl.handle.net/11567/1322540)".
They have been split into different subdirectories for added clarity and order.

The main objective of these scripts is to evaluate the impacts of a prereaching exploratory policy on the formation of "good" visuomotor representations in Self-Supervised Learning systems, trained on offline dataset collected with said policy. The rationale is to model the learning process of newborns, where coordinated eye-hand movements are present early post-partum and are in the companion Thesis hypothesized to scaffold the learning of robust internal representations for later reaching and manipulation.
To test this, the dataset coming from the newborn-inspired policy (*Canalizing Babbling*) is compared to those coming from an uncoordinated one (*Agnostic Babbling*) and one using non-biologically plausible information (*Oracle Babbling*).

These are the steps to replicate the procedure followed in the thesis:  
1. Collect D trajectories with different seeds and parameters for each exploratory policy, leading to $3 \times D$ trajectories
2. Train N SSL models using Visuo-motor Contrastive Learning Through Time on a partial view of each dataset
3. Collect another dataset composed of object-directed reaching in a simplified environment
4. Train M linear probes, connected to the frozen backbone of each SSL model, on this new dataset to regress to the distance between the agent hand and moving toy
5. Run the $M \times N \times D$ probes on the full test set of this dataset, finding the non-aggregated regression error
6. Use a Linear Mixed-effect Model to correlate the regression error to the exploratory policy used to collect the data

Here are instead the commands that replicate this process, more information on each script and parameters is contained in the README files within each directory.

## 1. Collect trajectories

Assume we want to collect 200 trajectories with different random parameters each:

Canalizing
```bash
uv run scripts/collect_data/collect_trajectory.py -m hydra.sweeper.num_samples=200 babbling=canalizing --config-name multiple_trajectories
```

specifying `babbling=agnostic` or `babbling=oracle` is enough to collect observations of the other babbling type.
Each trajectory will be saved as a memmapped tensordict on the disk, by default under the `data` directory.

## 2. Pretraining

Pretrain the default VM-CLTT network with a given seed on the Canalizing dataset
```bash
uv run scripts/train_nets/train_network.py seed=0 datamodule/scene_params=canalizing
```

or train multiple runs sequentially with 5 seeds for each dataset

```bash
uv run scripts/train_nets/train_network.py -m seed=range(0,5) datamodule/scene_params=canalizing,agnostic,oracle
```

Store somewhere (or know where to find) the `run_id` that `wandb` will generate for each training run.
These details are provided by wandb logger at the start of a run:
```bash
...
wandb: Run data is saved locally in models/wandb/run-<timestamp>-<run_id>
wandb: Run `wandb offline` to turn off syncing.
wandb: Syncing run run_<run_id>
wandb: 🚀 View run at https://wandb.ai/<entityt_name>/<project_name>/runs/<run_id>
...
```
The `project_name` of the default config is "simclr_tt_visppc_cross", and is defined for each network type in the [variants/net/](train_nets/config/variants/net/) directory of the configs.

## 3. Collect probing dataset

This dataset is similar to the Oracole one, but differs in some of the possible parameters, as well as in the number of toys spawned in the environment.

```bash
uv run scripts/collect_data/collect_trajectory.py -m hydra.sweeper.num_samples=200 --config-name multiple_probe_trajectories
```

These trajectories will be stored by default under the `data_probe` directory.

## 4. Train the probes

To reload the trained weights for the backbone both the `project_name` and the `run_id` of the pretrained backbone are needed.
Assuming your `entity_name` is "user-name" (it should match your wandb username/organization) the `project_name` is the default one, and the `run_id` is "a0000000", training one probe becomes: 

```bash
uv run scripts/train_nets/train_network.py -m seed=0 module.entity_name=user-name module.project_name=simclr_tt_visppc_cross module.run_id=a0000000 --config-name train_probe
```

This will generate a run whose project name will automatically set to "regress-" + the pretrained project name (e.g. "regress-simclr_tt_visppc_cross"), and return a *different* `run_id`, specific for the training of the probe.
Multiple training runs can be executed changing both the probe seed and the run_id from command line, but if the number of run_ids is large it might be best to directly modify the final lines of the [config file](train_nets/config/train_probe.yaml)

```yaml
...
hydra:
  sweeper:
    params:
      seed: range(0,5)
      module.run_id: <run_id0>, <run_id1>, ...
      module.project_name: simclr_tt_visppc_cross
      module.entity_name: user-name
```

running the full sweep with

```bash
uv run scripts/train_nets/train_network.py -m --config-name train_probe
```

## 5. Collect regression errors

Similarly to the probe training, here the `entity_name`, `project_name`, and `run_id` **of the probes** are needed.
Each run will collect the regression error per each observation in the test set for a single probe, and store this in a dataframe on the disk (by default in `parquet` format), in the `results/toydist` directory.
Assuming a probe run was given a `run_id` of "b1111111", and that the `project_name` is the default one for the probe training we have:

```bash
uv run scripts/evaluate_representations/regression_collection.py module.entity_name=user-name module.project_name=regress-simclr_tt_visppc_cross module.run_id=b1111111
```

Once again the [config file](evaluate_representations/config/collection/distance_regression_collection.yaml) can be edited to provide these information and to run on all the `run_id` sequentially

```yaml
...
hydra:
  sweeper:
    params:
      module.run_id: <probe_run_id0>, <probe_run_id1>, ...
      module.project_name: regress-simclr_tt_visppc_cross
      module.entity_name: user-name
```

## 6. Regression Evaluation

This will read all the dataframes stored on disk at the specified location, forming a single dataframe that will then analyze, returning the statistical differences between the distribution of the regression error for each babbling type.
To do this it is however necessary to have a mapping between `run_id` of a probe and the dataset used to train the backbone, e.g. probe "b1111111" was trained upon backbone "a0000000", that was itself trained upon a *Canalizing* dataset.
Right now there is no way to automatically detect this, and it must be specified in the [config file](evaluate_representations/config/evaluation/dist_multi_regression_evaluation.yaml).

The `pretraining_type` group should be filled with the `run_id`s of the **backbones**, associating each one with the type of babbling that generated the dataset it was trained on.

```bash
uv run scripts/evaluate_representations/regression_evaluation.py
```
