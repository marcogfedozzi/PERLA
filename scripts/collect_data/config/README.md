# The Configs

This directory contains the list of config files used to collect trajetories by running the simulator.
While some parameters might be commented in some of the "comprehensive" files present in the root of this directory, many are instead defined in the lower level in which they appear or, symmetrically, in the code they are presented. 
Most of the lower level configs are description of particular instantiations of a class. In this case the class they refer to is indicated as the `_target_` entry in their config, and all other entries are the values of the parameters of the object. 

# Root Files

These are the files used to collect one (or more) trajectory. These all present premade combination of parameters for convenience, but their default values can be modified entirely, either directly on the file (recommended for long-lasting change) or on the command line (recommended for one-off variations).

- `default.yaml`: defines all the parameters of a single collection run, concerning both the **Environment** and the **Policy**, as well as those used to store data **Buffer** and **Collector**
- `logpolar_cartesian.yaml`: specifies that the images should be represented in both **Cartesian** and **Logpolar** space
- `random_policy.yaml`: uses a random actor instead of the coordinated one
- `oracle.yaml`: used to collect trajectories in which the target scheduler is not sampling points but simply returns the position of the moving toy. Used for the **Oracle** movement policy.
- `multiple_trajectories.yaml`: uses a custom Hydra sweeper plugin to run multiple successive instances of randomized environments, sampled from the full parameter space defined in the config. 
- `multiple_probe_trajectories.yaml`: as `multi_collect.yaml` but using the `collect_oracle` as a base, and with a different toy path. Used to collect the dataset on which to train the linear probes.


## Config Instances

These files, in the lower layer of the config tree, represent classes to instantiate (see `hydra.utils.instantiate` in the python scripts).
We will here "expand" the config of one such case to understand how it works.
Almost in every case, these will have both a `_target_: ...` entry specifying which class they instantiate, and a `_partial_: true` entry indicating that they are not fully instantiated yet, and will need more parameters to be passed in the code in order to complete their init.

Let's choose the config for the eye-hand behavior [coordinated](policy/module/coordinated.yaml). We will skip some of the definitions, discussing just enough to get the idea.

```yaml
defaults:
  - _self_
  - prereaching: default
  - grasping: default

_target_: perla.actors.coordinated_actor.CoordinatedPolicy

env: null # add at init time
prereaching:  null
grasping:     null
reference_body: mimo_location

grasping:
  left_hand: 
    close_pose:
      robot_left_fingers: ${deg2rad:-160}
  ...

prereaching:
  target_scheduler:
    _target_: perla.control.target_scheduler.ComplexTargetScheduler # this is itself describing another object, in this case a `ComplexTargetScheduler`
    weights: [0.8, 0.05, 0.1, 0.05, 0] # sample from saliency with 80% chance, from rand with 5% chance, from agnostic with 10% chance, from visattn_randhands with 5%, from fixed with 0%
    period: 0.1 # the mean interval between two samples will be of 0.1 seconds
    dist_args: # the paramerers of the Beta distribution centered in `period` and with support `2*period`
      a: 3
      b: 3
    reference_body: upper_body # which of the bodies making up MIMo to use as a reference for relative localization of points in space

    saliency:
      _target_: perla.control.target_scheduler.SalientTargetScheduler # the `ComplexTargetScheduler` contains also an `SalientTargetScheduler` within itself
      
      dominant_eye: eye_${simulation.dominant_eye}${vision.eye_ver} # which eye is the dominant one ("left", "right") and is it logpolar or cartesian ("_lp", ""). Here this value depend in part on the `dominant_eye` defined in the `simulation` top-level group, and in part frmo the `eye_ver` defined in the `vision` top-level group
      min_distance: 0.1 # minimum distance from the eye to clip the depth of the detected point
      max_distance: 1.0 # maximum ""
      window_persist: true # whether to empty the queue of past sampled points when a sampled is returned
      window_len: 7	# the length of the queue of sampled points
      default_target: [0.2, 0.0, 0.1] # fixed target relative to `reference_body` if no visual target is recorded
      update_v1sh_every_n_steps: 1 # how many control steps should pass before updating the previous image in the V1SH (see later)
      v1sh:
        _target_: perla.vision.V1SH # once again, this defines an instance of the `V1SH` class
        padding_mode: null # no padding defined here
        downsample_iterations: 4	# how many times to downsample the image, each time halving its size before applying the filters
        device: cuda # use cuda acceleration
        dtype: ${type:torch.float32} # the data type of the filters and image

        periphery_mask: ${vision.periphery_mask} # the shape of the mask covering the periphery of the image, based on the `vision` top-level group.

        # Below are the definition for the various filters used by V1SH
        chroma:
          _target_: perla.vision.filters.ChromaFilter # class `ChromaFilter`
          _partial_: true # will need to be fully instantiated in the code

          weight: 1.0 # relative weight
          params: 
            _target_: perla.vision.types.DoGParams # a Difference of Gaussian filter
            kernel_size: 15	# overall size of 15 pixels
            inner_sigma: 1 # the inner Gaussians has a sima of 1 pixel
            outer_sigma: 5 # "" outer "" of 5 pixels
        ...
```

The chain of definition and dependencies runs quite deep, but since it follows exactly the source code, knowing that it is easy to understand what to modify and how.

## Modifying the Configuration at Runtime

It was already discussed how the Hydra configuration files describe parameters that can be overridden at runtime from the commandline. However the large size of this configuration tree means that some parameters are interconnected and should be changed in unison. To facilitate this, top-level configuration files are provided and should be preferred to accessing low-level paremeters whenever possible.

Let's take vision as an example. Images can be encoded in either *Logpolar* or *Cartesian* mapping. This impacts many parameters, from the vision class used by the environment (defined in the top-level [env/default.yaml](env/default.yaml)), to the `periphery_map` used by the saliency detector module (defined in the low-level [v1sh/default.yaml](policy/module/prereaching/target_scheduler/saliency/v1sh/default.yaml)). Instead of setting each one every time one wants to change the vision encoding, the "aggregated" configurations provided in the [vision](vision) branch should be used. For example, to collect high-resolution images in logpolar mapping use  
```bash
uv run scripts/collect_trajectory.py vision=logpolar
```

while low-resolution Cartesian-mapped images can be collected with

```bash
uv run scripts/collect_trajectory.py vision=cartesian_lowres
```

A similar role is taken by the [collection](collection) configuration files, that group the definition of parameters like the frame_skip and simulation time_step in a single file.

# Env

The environment configs are described in the [env](env) branch, but note that the [Gymnasium](https://gymnasium.farama.org/index.html) environment is nested within a [TorchRL](https://docs.pytorch.org/rl/stable/index.html) environment, used to rename some keys and to wrap it in a container that is able to operate on tensordicts and in general with TorchRL handling of environment stepping.

The environment defines the classes used for processing MIMo's sensory stimuli. While most use the default class, vision can instead be changed to one of the various implementations defined in the [vision](vision) branch. Since the type of vision impacts many parameters beyond the class itself, its suggested to change the type of vision (*Logpolar* or *Cartesian*, *high-* or *low-res*) acting directly on the top-level vision branch.

## Scene Composer: The Environment Definition

As already mentioned, the environment XML is generated at runtime from MIMo's [scene_composer.py](/MIMo/mimoEnv/scene_composition/scene_composer.py). The many parameters defining the boundaries of the generative process are presented in the [scene_composer](env/env/scene_composer/default.yaml) branch of the config tree, where only one configuration file is present.  
This defines the location of template files  
```yaml
template_scene_file: template_scene.xml
```
the minimum and maximum values that random uniform distributions sampled by the scene generator can take  
```yaml
toy_distance_range: [0.5, 1.5]
...

wallparams:
  floor:
    material:
      specular:
        min: 0.0
        max: 0.6
```

as well as setting the location and orientation of MIMo, taking those values from the definition of the init pose taken by MIMo (defined in the [init_pose](env/env/init_pose/) branch).  
```yaml
init_mimo_pos: ${env.env.init_pose.init_xpos}
init_mimo_quat: ${env.env.init_pose.init_xquat}
locked_position: ${env.env.init_pose.locked}
```

## Toy Controller: Moving Toys around MIMo

One toy is periodically selected among those lying on the floor and moved toward MIMo using a mocap body. The controller is defined in [perla/control/mocap_traj_ctrl](/src/perla/control/mocap_traj_ctrl).

The configurations inside [toy_controller/toy_path/](env/toy_controller/toy_path/) express where the waypoints defining a toy trajectory should be sampled.  
Each point is defined by the following structure
```yaml
point:
  ...
  time: ... # the [min,max] time in seconds needed to move to this point from the previous one
  wait: ... # the [min,max] time in seconds to wait after reaching this point
  offset: # where the point is located w.r.t. the `offset_body`
    min: ... # min 3D vector distance from the `offset_body`
    max: ... # max 3D vector distance from the `offset_body`
  check_collision: ... # whether to stop the movement when collision with MIMo is detected
```

The specific path used can be changes from the command line with

```bash
uv run scripts/collect_trajectory.py env/toy_controller/toy_path=eye
```

# Policy

All the parameters of the explorative policy are contained under the [policy](policy) config branch.
Within the outer layer of the actor is the definition of the policy [module](policy/module) proper, composed of a [grasping](policy/module/grasping/default.yaml) and [prereaching](policy/module/prereaching/default.yaml) behavior. 
The former simply contains the joint angles that define a closed or open hand, depending on the MIMo version.
The latter is instead more involved: the full definition for the prereaching behavior was provided in the [collect_data/README](/scripts/collect_data/README.md), while here we will discuss where the parameters are located and what they impact in the control.

Under `policy/module` we find the following parameter groups:
- `controller`: simply refers to which whole body controller to use
- `field_params`: these parameters define the "force field" that each target will generate, and that will result in


## Field Params

One or more "fields" can be expressed for each EEF, where the name of the field defines its type (see the relative section in the [collect_data/README](/scripts/collect_data/README.md#whole-body-controller)).
Each field is proportional to a distance metric $d$ between the target (the center of the field) and the EEF itself.
The group of fields for an EEF in a config file follows this structure  
```yaml
EEF_name:
  field_type:
    k: ... # the term proportional to the type of metric $d$ used
    s: ... # a scaling value that will divide $d$
    pow: ... # an exponent to which (d/s) will be raised
    is_repulsive: ... # whether the field should repel instead of attracting (e.g. obstacle avoidance)
```