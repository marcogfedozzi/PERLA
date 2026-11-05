# Scripts/Utils

These scripts carry out some helpful processing of an existing dataset for debugging or visualization purposes.

`dataset_reading.py`: given the path to an existing trajectory (specified in the `config/dataset_read.yaml` Hydra config file) this script generates an animation of the images collected with each camera eye, potentially unwrapping those expressed in logpolar coordinates.

`dataset_sanity_check.py`: as per the name, computes a series of simple sanity check on existing trajectories. See also `perla/utils/rm_incomplete_trajectories.sh` that does a similar job in a less granular (but more efficient) way.

`print_trajectory.py`: very simple, self-explanatory. It just prints to the command line the content of an *offline* trajectory, after a series of transformations is applied to it. Useful for a quick check of what is fed to a training module.