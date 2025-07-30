# BabyBot Reprise

Repository to implement a Developmental Agent based on a humanoid robot.
The agent should learn to grasp an object autonomously, whitout a direct reward for doing so (aka, it should discover "why" grasping objects might be positive).

# MIMo installation

```bash
pip install -e MIMo --no-dependencies
```

to avoid re-installing what is already specified in the conda env(and avoid issues with gymnasium versioning and stable baselines 3).

# Useful links while developing

[Colab MuJoCo point from World to Camera space](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/tutorial.ipynb#scrollTo=wo72mo0mGIXr)

python -m mujoco.viewer --mjcf=/path/to/some/mjcf.xml

# Singularity

## Build

