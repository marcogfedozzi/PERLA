# Probing Representations

This directory contains the scripts necessary to evaluate the regression performances of the probes connected to pretrained backbones, and by proxy the content of the representations learned with the pretrained backbones on either of the collected datasets.

The output of a probe is first collected on the entire test set, and then a dataset with the output of all probes on every test samples is statistically analyzed.

## Regression Collection

A trained backbone+probe network is instantiated from the run_id of the latter, and its output for each sample of the test set is stored together with auxiliary data for the later evaluation.
Two forward hooks are potentially deployed to silence-out individual modalities, to assess how the regression is impacted by missing either vision or proprioception.
Each test sample will then give rise to a row in a dataframe for one specific trained probe, containing:

```yaml
Run_ID: the `run_id` of the linear probe training
Backbone_Run_ID: the `run_id` of the backbone training
Traj_ID: the number of the trajectory this sample was taken from, among those in the test set
Ablation: the type of ablation this result was obtained under ("Full" -> no ablation, "No-Vis" -> vision embeddings zeroed out, "No-PPC" -> proprioception embedding silenced out)

s: trajectory seed
w: the weights of the probe trajectory (empty as Oracle is used)
fp: the controller force field parameters 
jp: the controller joint parameters
np: the controller noise parameters
tp: the id of the toy path
sp: the target sample period
fs: the control frame_skip
mp: MIMo's pose
h: the handedness

real_dist_x: the real distance between hand and toy along x axis
real_dist_y: "" y
real_dist_z: "" z

regr_dist_x: the regressed distance between hand and toy along x axis
regr_dist_y: "" y
regr_dist_z: "" z

real_toy3d_x: the real toy x location
real_toy3d_y: "" y
real_toy3d_z: "" z

real_hand3d_x: the real hand x location
real_hand3d_y: "" y
real_hand3d_z: "" z

regr_toy3d_x: the toy x location obtained by combining real hand location and regressed distance
regr_toy3d_y: "" y
regr_toy3d_z: "" z

regr_hand3d_x: the hand x location obtained by combining real toy location and regressed distance
regr_hand3d_y: "" y
regr_hand3d_z: "" z

real_toy2d_x: the real toy x location in image space
real_toy2d_y: "" y

real_hand2d_x: the real hand x location in image space
real_hand2d_y: "" y

regr_toy2d_x: the toy x location in image space obtained by combining real hand location and regressed distance
regr_toy2d_y: "" y

regr_hand2d_x: the hand x location in image space obtained by combining real toy location and regressed distance
regr_hand2d_y: "" y
```

The **regression error** is obtained by combining the `real_dist_...` and `regr_dist_...` entries.

## Regression evaluation 

This script loads all dataframes for each probe and forms a single large dataframe where one row is uniquely defined by the combination of:

- Trajectory ID (depending on the probe test set size)
- Ablation type (3 values)
- Probe Run ID ($M \times N \times D$ values)
- Step (depending on the number of step of probe test trajectories)

The first analysis simpy relates the regression error to the eccetricity of the toy, i.e. its distance in the image from the center (fovea region), creating a plot analogous to the following one:

![Regression Error by Toy Eccentricity](/media/regression_error_eccentricity.png)

A more complete analysis is then conducted by using a Hirerachical Bayesian Linear Mixed Model on the full dataframe, correlating the *logarithm* of the regression error (as the error itself is not normally-distributed) with the babbling policy and ablation.
By evaluting the effect of the ablation is possible to see if information for the distance regression is carried equally by both modalities.
This first model is plotted leading to something like the following:

![LMM: Regression Error ~ Babbling * Ablation](/media/glmm_full.png)

A separate model is then fitted, evaluating also the effect of toy eccentricity. This added component can reveal whether the differnt modalities carry more or less information on the regression error depending on the location of the toy in the visual field.
This generates an image like the following:

![LMM: Regression Error ~ Babbling * Ablation * Eccentricity](/media/glmm_foveation.png)