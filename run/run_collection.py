# Simple script to run a collection of simulations with a subset of parameters
# randomly sampled from a larger set of combinations.

import itertools
import random
import subprocess
import sys

params = {
    "simulation.seed": list(range(100,200)),
    "policy.module.prereaching.target_scheduler.period": [1,5,10],
    "env/env/init_pose": ["supine","sitting"], #"prone","prone_tucked"],
    "policy/module/prereaching/target_scheduler/weights": ["attn"], #,"rand_multi"],
    #"policy/module/prereaching/target_scheduler/weights": ["mixed","attn","rand_multi"],
    "policy/module/prereaching/noise_params": ["consistent","default"],
    "policy/module/prereaching/field_params": ["weak","strong"],
    "policy/module/prereaching/joint_ctrl_params": ["default","weak","strong"]
}

# Collect additional command-line arguments (excluding the script name)
raw_args = sys.argv[1:]

# Extract N=... if present
extra_args = []
n = 100

for arg in raw_args:
    if arg.upper().startswith("N="):
        try:
            n = int(arg.split("=", 1)[1])
        except ValueError:
            print(f"Ignoring invalid N value: {arg}")
    elif arg.startswith("runseed="):
        try:
            runseed = int(arg.split("=", 1)[1])
            random.seed(runseed)  # Set the random seed for reproducibility
        except ValueError:
            print(f"Ignoring invalid runseed value: {arg}")
            random.seed(42)  # Default seed if invalid
    else:
        extra_args.append(arg)

# Create all combinations
all_combinations = list(itertools.product(*params.values()))
print(f"Total combinations: {len(all_combinations)}")

# Randomly sample N
sampled = random.sample(all_combinations, n)

# Launch Hydra runs
for i, _prms in enumerate(sampled):

    print(f"Running sample {i+1}/{n}")

    cmd = [
        "python3", "./scripts/phase0_dataset_creation.py",
    ]
    cmd += [f"{k}={v}" for k, v in zip(params.keys(), _prms)]
    cmd += extra_args
    cmd += [
        f"hydra.run.dir=outputs/sample_run_{i}",
        #"+ds_variants/collection=frame_skip", # frame_skip_long
        #"+ds_variants/move=move_to_train",
        "overwrite=true",
        "--config-name","dataset_cnlzd_lpc",
    ]

    print(f"=== {i} ===")
    print(cmd)

    # Add any extra command-line arguments passed to this script

    print(" ".join(cmd))
    print("-"*20)

    subprocess.run(cmd)
