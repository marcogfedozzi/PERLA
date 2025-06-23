# Simple script to run a collection of simulations with a subset of parameters
# randomly sampled from a larger set of combinations.

import itertools
import random
import subprocess

params = {
    "simulation.seed": list(range(100,200)),
    "policy.module.prereaching.target_scheduler.period": [1,5,10],
    "env/env/init_pose": ["supine","sitting","prone","prone_tucked"],
    "policy/module/prereaching/target_scheduler/weights": ["mixed","attn","rand_multi"],
    "policy/module/prereaching/noise_params": ["consistent","default"],
    "policy/module/prereaching/field_params": ["weak","strong"],
    "policy/module/prereaching/joint_ctrl_params": ["default","weak","strong"]
}

# Create all combinations
all_combinations = list(itertools.product(*params.values()))
print(f"Total combinations: {len(all_combinations)}")

random.seed(42)  # For reproducibility

# Randomly sample N
n = 100
sampled = random.sample(all_combinations, n)

# Launch Hydra runs
for i, _prms in enumerate(sampled):

    print(f"Running sample {i+1}/{n}")

    cmd = [
        "python", "./scripts/phase0_dataset_creation.py",
    ]
    cmd += [f"{k}={v}" for k, v in zip(params.keys(), _prms)]
    cmd += [
        f"hydra.run.dir=outputs/sample_run_{i}",
        "+ds_variants/collection=frame_skip",
        "+ds_variants/move=move_to_remote",
        "--config-name","dataset_cnlzd_lpc"
    ]

    print(" ".join(cmd))
    print("-"*20)

    subprocess.run(cmd)