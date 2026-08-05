import itertools
import random
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Dict

from omegaconf import DictConfig
from hydra.core.override_parser.overrides_parser import OverrideParser
from hydra.core.plugins import Plugins
from hydra.plugins.launcher import Launcher
from hydra.plugins.sweeper import Sweeper
from hydra.types import TaskFunction
from hydra._internal.core_plugins.basic_sweeper import BasicSweeper

class RandomSweeper(BasicSweeper):
    def __init__(
            self, max_batch_size: Optional[int] = None, params: Optional[Dict[str, str]] = None,
            num_samples: int = 10, seed: Optional[int] = 42
        ):

        super().__init__(max_batch_size=max_batch_size, params=params)

        self.seed = seed
        self.num_samples = num_samples
        self.sampled = 0
        self.rng = random.Random(self.seed)

    def get_job_batch(self) -> Sequence[Sequence[str]]:
        """
        :return: A list of lists of strings, each inner list is the overrides for a single job
        that should be executed.
        """
        assert self.overrides is not None
        self.batch_index += 1
        batch = self.overrides[self.batch_index - 1]
        bs = self.max_batch_size or 1
        to_sample = int(self.num_samples / bs)
        self.sampled += to_sample

        rand_batch = self.rng.sample(batch, to_sample)
        return rand_batch

    def is_done(self) -> bool:
        assert self.overrides is not None
        return self.batch_index >= len(self.overrides) or self.sampled >= self.num_samples

class RandomSweeper_old(Sweeper):
    def __init__(self, num_samples: int = 10, seed: Optional[int] = 42, params: Optional[Dict[str, str]] = None) -> None:
        self.num_samples = num_samples
        self.seed = seed
        self.config: Optional[DictConfig] = None
        self.config_loader: Any = None
        self.task_function: Optional[TaskFunction] = None
        self.launcher: Optional[Launcher] = None
        self.params = params or {}

    def setup(
        self,
        *,
        config: DictConfig,
        config_loader: Any,
        task_function: TaskFunction,
    ) -> None:
        self.config = config
        self.config_loader = config_loader
        self.task_function = task_function
        self.launcher = Plugins.instance().instantiate_launcher(
            config=config,
            config_loader=config_loader,
            task_function=task_function,
        )

    def sweep(self, arguments: List[str]) -> Any:
        parser = OverrideParser.create()
        parsed_overrides = parser.parse_overrides(arguments)

        sweep_choices = []
        fixed_overrides = []

        print(parsed_overrides)

        # Separate sweep parameters (e.g., x=1,2,3) from fixed overrides
        for override in parsed_overrides:
            if override.is_sweep():
                key = override.get_key_element()
                # Extract individual values from sweep syntax
                values = list(override.sweep_string_iterator())
                sweep_choices.append([(key, v) for v in values])
            else:
                fixed_overrides.append(override.input_line)

        # Build full grid of sweep choices
        all_combinations = list(itertools.product(*sweep_choices)) if sweep_choices else [[]]

        # Reproducible random sampling
        rng = random.Random(self.seed)
        if 0 < self.num_samples < len(all_combinations):
            sampled_combinations = rng.sample(all_combinations, self.num_samples)
        else:
            sampled_combinations = all_combinations

        print("*"*10)
        print(f"Sampled Combinations: {sampled_combinations}")
        print("*"*10)

        # Construct override lists for each sampled job
        job_overrides = []
        for combo in sampled_combinations:
            combo_overrides = [f"{k}={v}" for k, v in combo]
            job_overrides.append(tuple(fixed_overrides + combo_overrides))

        # Pass sampled jobs to Hydra's launcher
        return self.launcher.launch(job_overrides, initial_job_idx=0)