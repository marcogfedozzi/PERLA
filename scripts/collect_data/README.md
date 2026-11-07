
# Collect Data

The collection of multiple visually distinct scenes happens with a single script: `collect_trajectory.py`.
The [main README](/README.md) has already explained the role of Hydra configuration files in setting the parameters for the generated environment and collection procedure, and has shown how to override these parameters from command line.

A minimal implementation of the collection loop is presented in `collect_trajectory_minimal.py`: this has educational value in that it allows to focus on the most important pieces, but lacks some of corollary features that are instead present in the complete script `collect_trajectory.py`.


## Environment

...

### Environment Generation

The scene generation process is described in MIMo's [README](/MIMo/README.md), as the **Random Scene Generator** module was developed within the MIMo repository itself.

### Toy Control

...

### Naming Convention

As an example, take: `scenelpc_s0_w1_0_0_0_0_fpw_jpd_npd_tpme_sp01_fs10_mpsit_hr`

## Policies

...