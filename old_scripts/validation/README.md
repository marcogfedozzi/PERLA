# Scripts/Validation

These are all scripts that either collect or evaluate data from trained or scripted policied applied to existing datasets.

`arm_reach.yaml`: runs multiples sequential instances of the simulation, and computes various metrics related to the ability of the policy to follow the given target.

`compute_cam.py`: computes the Class Activation Mapping for multiple pretrained network regressing to the 2D Toy position. Stores the result in CSV file for later evaluation.

`evaluate_cam.py`: evaluates the distribution of attention obtained with `compute_cam.py`.

`count_toys.py`: given a pretrained net instance, this script computes the fraction of images in its training or test dataset that have a hand and/or the moving toy visible, comparing the Canalized and Agnostic dataset.

`eef_tgt_scatter.py`: generates 3D scatterplots for the Toy, End Effector, and attention targets, centered around the agent, to empirically visualize their distribution.

`trained_policy_action_collection.py`: loads multiple trained policies, computes the hand-toy distance for both hands, stores the result in a dataframe. **Likely Legacy code**

TODO: what's the difference between `trained_policy_action_collection.py` and `open_loop_policy_collection.py`?
