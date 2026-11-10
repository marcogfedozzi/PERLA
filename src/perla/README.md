# PERLA

Here is provided a very brief description of the contents of each package of the **PERLA** library, while a more in-depth understanding of each module can be obtained by reading its documented source file.

## Actors

The implementations of the Reinforcement Learning-like actors executing a policy to produce a control signal given an observation from an environment.

## Behaviors

The policies proper, implementing [prereaching](behaviors/prereaching.py) or [grasping](behaviors/grasp.py) in response to environmental stimuli.

## Control

This contains the modules that define the control pipeline for the movement of the agent, solving an Inverse Dynamics problem, with a Task Priority approach to coordinate the motion of multiple End Effectors.  
Targets are sampled by a [target scheduler](control/target_scheduler.py) periodically, either by detecting visually salient features, randomly, or returning the position of a mocap body.
Target [frames](control/frames.py) in space generate a potential [force field](control/forcefield.py) that results in a desired force being requested to each [EEF](control/eef_point.py) under the effect of a field.
Multiple fields can act on the same EEF, and they are collected under a [Task](control/id_control.py)
The [ID controller](control/id_control.py) generates the torque requested by each actuator to express the desired force at each EEF.

Here is also present the module for the [autonomous control](control/mocap_traj_ctrl.py) of a mocap in space, used to pick up toys in the environment and move them around to capture the agent's attention.

## Envs

Here is presented the environment extending the ones presented in MIMo by generating a random scene at startup and controlling the toy with the mocap.

## Training

This package contains the definition of the custom [SSL training](training/simclr_tt.py) architectures, currently implementing only Contrastive Learning Through Time (and potentially modality) and the networks used for [probing](training/regressor.py) are also.
The data collected from running an exploratory policy on multiple environments is parsed by a [Datamodule](training/datamodule.py), and potentially modified by a series of [Transforms](training/transforms.py) before being processed by a Neural Network.
The progress and intermediate results generated during training can be logged with the presented custom [Callbacks](training/callbacks.py). Few different [Losses](training/losses.py) are also present.

## Vision

The module written in this package are used to detect the visually salient points in an image. The main module is the [V1SH](vision/v1sh.py) that uses biologically-inspired [filters](vision/filters.py) to process the image, before returning the (x,y) coordinates of the most salient point.

## Visualizers

This utility package provides some modules ot help debug and visualize information.
An [Env Renderer](visualizers/env_renderer.py) context manager is designed to extend MuJoCo's base rendering options, giving the possibility to process the RGB images generated or to store them in a video (or as a sequence of frames), to simplify the collection of visual trajectories in headless environments.

The visual attention process is made visible by the [Attention Visualizer](visualizers/attention_vis.py), that returns multiple views of the images collected by the agent's cameras as filtered by the V1SH module.

The time trajectory of joint values (position, velocity, acceleration, or torque) is instead offered by the [Joint Plot](visualizers/joint_plot.py) module

Finally, a simple plot of the activity of touch sensors is provided in [Touch Plot](visualizers/touch_plot.py).

## Others

The [Analysis](analysis.py) module contains context managers used to collect data and store it into dataframes on disk, a feature used during the collection of the regression output of linear probes on the full test set.

Various utility functions are provided in [Utils](utils.py), dealing with Hydra config files or naming conventions.