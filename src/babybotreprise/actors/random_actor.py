import numpy as np
from tensordict import TensorDict
from typing import Dict, Tuple

import babybotreprise as bbr
from babybotreprise.reflexes.prereaching import PrereachingReflex
from babybotreprise.reflexes.grasp import GraspReflex
from babybotreprise.control.utils import JointGroup

from torch import nn, Tensor

from torchrl.envs.utils import RandomPolicy

class RandomActor(nn.Module):
    def __init__(self, env, *args, **kwargs):
        super().__init__()
        self.action_spec = env.action_spec
    
    def forward(self, *args, **kwargs) -> Tensor:
        return self.action_spec.rand()