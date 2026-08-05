#!/usr/bin/env python3
"""
Script to run a collection of simulations with a subset of parameters
randomly sampled from a larger set of combinations.

Configuration is loaded from Hydra config files in run/config/.
Parameters can be overridden from the command line using Hydra syntax.

Example usage:
    uv run run_collection.py
    uv run run_collection.py collection.n_samples=50 collection.runseed=123
    uv run run_collection.py collection.runseed=42 collection.seed_start=200
"""

import itertools
import random
import subprocess
import logging

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf


def _seed_range(start: int, stop: int, step: int = 1) -> list[int]:
    return list(range(int(start), int(stop), int(step)))


if not OmegaConf.has_resolver("seed_range"):
    OmegaConf.register_new_resolver("seed_range", _seed_range)


def _override_key(override: str) -> str:
    return override.lstrip("+~").split("=", 1)[0]


def _collect_forward_overrides(param_names: list[str]) -> list[str]:
    task_overrides = list(HydraConfig.get().overrides.task)

    ignored_prefixes = (
        "collection.",
        "+collection.",
        "~collection.",
        "hydra.",
        "+hydra.",
        "~hydra.",
    )
    ignored_exact = {"config_name", "config_path"}
    sampled_param_names = set(param_names)

    forward_overrides: list[str] = []
    for override in task_overrides:
        if override.startswith(ignored_prefixes):
            continue
        key = _override_key(override)
        if key in ignored_exact or key in sampled_param_names:
            continue
        forward_overrides.append(override)

    return forward_overrides


@hydra.main(version_base=None, config_path="./config", config_name="run_collection")
def main(cfg: DictConfig) -> None:
    """
    Run a collection of simulations with randomly sampled parameter combinations.
    
    Args:
        cfg: Hydra configuration containing:
            - collection.n_samples: number of combinations to sample
            - collection.runseed: random seed for reproducibility
            - collection.params: dict of parameter names to lists of values
    """
    original_cwd = get_original_cwd()
    
    # Extract collection parameters
    collection_cfg = OmegaConf.to_container(cfg.collection, resolve=True)
    n_samples = int(collection_cfg["n_samples"])
    runseed = collection_cfg["runseed"]
    params = collection_cfg["params"]
    cfg_name = collection_cfg["cfg_name"]

    static_overrides = OmegaConf.to_container(cfg.static_override, resolve=True)
    
    # Set random seed if specified
    if runseed is not None:
        random.seed(runseed)
        logging.info(f"Random seed set to: {runseed}")
    
    # Create all combinations of parameters
    param_names = list(params.keys())
    param_values = [params[name] for name in param_names]
    forward_overrides = _collect_forward_overrides(param_names)
    all_combinations = list(itertools.product(*param_values))
    
    logging.info(f"Total possible combinations: {len(all_combinations)}")
    logging.info(f"Sampling: {n_samples} combinations")
    
    # Randomly sample N combinations
    n_to_sample = min(n_samples, len(all_combinations))
    if n_to_sample < n_samples:
        logging.info(f"Warning: Requested {n_samples} samples but only {len(all_combinations)} "
              f"combinations exist. Using all {len(all_combinations)} combinations.")
    sampled = random.sample(all_combinations, n_to_sample)
    
    # Launch Hydra runs for each sampled combination
    for i, param_combo in enumerate(sampled):
        logging.info(f"\n{'='*60}")
        logging.info(f"Running sample {i+1}/{n_to_sample}")
        logging.info(f"{'='*60}")
        
        # Build command-line arguments for this run
        cmd = [
            "python3",
            "./scripts/phase0_dataset_creation.py",
        ]
        
        # Add parameter overrides for this combination
        for param_name, param_value in zip(param_names, param_combo):
            cmd.append(f"{param_name}={param_value}")

        # Forward user-provided Hydra overrides that should apply to the child run config.
        cmd.extend(forward_overrides)
        print(forward_overrides)
        print(static_overrides)
        
        # Add additional options
        cmd.extend([
            f"hydra.run.dir=outputs/sample_run_{i}",
            "overwrite=true",
            "--config-name", cfg_name,
            "--cfg", "job" # TEST
        ])
        
        logging.info(f"Command: {' '.join(cmd)}")
        logging.info("-" * 60)
        
        # Run the simulation
        subprocess.run(cmd, cwd=original_cwd, check=False)


if __name__ == "__main__":
    main()
