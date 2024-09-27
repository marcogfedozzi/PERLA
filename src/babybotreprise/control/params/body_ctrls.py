__all__ = ["get_ctrl", "BodyCtrl"]

import numpy as np
from numpy.typing import NDArray
from typing import Dict, Tuple

class BodyCtrl:

    _DEFAULT_NOISE_PARAMS = {
        "head": {"noise_var": 0.0, "noise_lambda": 1.0},
        "eyes": {"noise_var": 0.0, "noise_lambda": 1.0},
        "arms": {"noise_var": 0.0, "noise_lambda": 1.0},
        "legs": {"noise_var": 0.0, "noise_lambda": 1.0},
    }
    _DEFAULT_FIELD_PARAMS = {
        'head': {'misalignment':    {'k': 200, 's': 0.5, 'pow': 2},
                 'orientation':     {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},
                }, 
        'eyes': {'misalignment':    {'k': 500, 's': 1.0, 'pow': 1},
                 'viscosity':       {'k': [0,50]}
                }, 
        'arms': {'translation':     {'k': 1, 's': 0.1, 'max': 10, 'pow': 2},
                 'misalignment':    {'k': 5, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
                 'repulsive-translation': 
                                    {'k': 1, 's': 0.5, 'pow': -1, 'radii': [0.05, 0.5]},
                 'viscosity':        {'k': 1}
        }
    }
    _DEFAULT_JOINT_CTRL_PARAMS = {'k': 1.0, 'pow': 1.0, 's': 1.0, 'min': None, 'max': None, 'thresh': 1e-3}

    def __init__(self, noise_params: Dict[str, Dict[str, float]], 
                 field_params: Dict[str, Dict[str, Dict[str, float]]],
                 joint_ctrl_params: Dict[str, float],):
        
        self._noise_params = self._update_dict(self._DEFAULT_NOISE_PARAMS, noise_params)
        self._field_params = self._update_dict(self._DEFAULT_FIELD_PARAMS, field_params)
        self._joint_ctrl_params = self._update_dict(self._DEFAULT_JOINT_CTRL_PARAMS, joint_ctrl_params)

    @classmethod
    def _update_dict(cls, default_dict: Dict, new_dict: Dict) -> Dict:
        for key, value in new_dict.items():
            if key in default_dict:
                if isinstance(value, dict):
                    default_dict[key] = cls._update_dict(default_dict[key], value)
                else:
                    default_dict[key] = value
        return default_dict
    
    @property
    def noise_params(self) -> Dict[str, Dict[str, float]]:
        return self._noise_params
    @noise_params.setter
    def noise_params(self, value):
        raise AttributeError("Cannot set noise_params directly.")
    
    @property
    def field_params(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        return self._field_params
    @field_params.setter
    def field_params(self, value):
        raise AttributeError("Cannot set field_params directly.")
    
    @property
    def joint_ctrl_params(self) -> Dict[str, float]:
        return self._joint_ctrl_params
    @joint_ctrl_params.setter
    def joint_ctrl_params(self, value):
        raise AttributeError("Cannot set joint_ctrl_params directly.")
    

def get_ctrl(ctrl_name: str) -> BodyCtrl:
    params = {}
    if ctrl_name in ["default"]:
        params = DEFAULT
    elif ctrl_name in ["strong_muscles", "strong"]:
        params = STRONG_MUSCLES
    elif ctrl_name in ["weak_muscles", "weak"]:
        params = WEAK_MUSCLES
    elif ctrl_name in ["strong_pose", "pose"]:
        params = STRONG_POSE
    elif ctrl_name in ["noisy", "noise"]:
        params = NOISY
    else:
        raise ValueError(f"Unknown ctrl name: {ctrl_name}")
    
    return BodyCtrl(**params)

DEFAULT = dict(
    noise_params={},
    field_params={},
    joint_ctrl_params={}
)

STRONG_MUSCLES = dict(
    noise_params={
                    "legs": {"noise_var": 0.6, "noise_lambda": 0.01 },
                    "eyes": {"noise_var": 0.01, "noise_lambda": 0.1},
                    "head": {"noise_var": 0.3, "noise_lambda": 0.01},
                    "arms": {"noise_var": 0.4, "noise_lambda": 0.01},
    },
    field_params={
        'head': {'misalignment':    {'k': 200, 's': 0.5, 'pow': 2},
                 'orientation':     {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},
                }, 
        'eyes': {'misalignment':    {'k': 500, 's': 1.0, 'pow': 1},
                 'viscosity':       {'k': [0,50]}
                }, 
        'arms': {'translation':     {'k': 3, 's': 0.1, 'max': 10, 'pow': 2},
                 'misalignment':    {'k': 5, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
                 'repulsive-translation': 
                                    {'k': 1, 's': 0.5, 'pow': -1, 'radii': [0.05, 0.5]},
                 'viscosity':       {'k': 0.5}
        }
    },
    joint_ctrl_params={'k': 0.2}
)

NOISY = dict(
    noise_params={
                    "legs": {"noise_var": 2.0, "noise_lambda": 0.1 },
                    "eyes": {"noise_var": 0.01, "noise_lambda": 0.1},
                    "head": {"noise_var": 0.4, "noise_lambda": 0.01},
                    "arms": {"noise_var": 0.3, "noise_lambda": 0.05},
    },
    field_params={
        'head': {'misalignment':    {'k': 100, 's': 0.5, 'pow': 2},
                 'orientation':     {'k': 10, 's': 0.3, 'pow': 2, 'frame': None},
                }, 
        'eyes': {'misalignment':    {'k': 500, 's': 1.0, 'pow': 1},
                 'viscosity':       {'k': [0,40]}
                }, 
        'arms': {'translation':     {'k': 3, 's': 0.1, 'max': 10, 'pow': 2},
                 'misalignment':    {'k': 5, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
                 'viscosity':       {'k': 0.2}
        }
    },
    joint_ctrl_params={'k': 0.2}
)

WEAK_MUSCLES = dict(
    noise_params={
                    "legs": {"noise_var": 0.2, "noise_lambda": 0.1 },
                    "eyes": {"noise_var": 0.01, "noise_lambda": 0.1},
                    "head": {"noise_var": 0.2, "noise_lambda": 0.01},
                    "arms": {"noise_var": 0.2, "noise_lambda": 0.01},
    },
    field_params={
        'head': {'misalignment':    {'k': 100, 's': 0.5, 'pow': 2},
                 'orientation':     {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},
                }, 
        'eyes': {'misalignment':    {'k': 300, 's': 1.0, 'pow': 1},
                 'viscosity':       {'k': [0,30]}
                }, 
        'arms': {'translation':     {'k': 1, 's': 0.1, 'max': 10, 'pow': 2},
                 'misalignment':    {'k': 2, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
                 'repulsive-translation': 
                                    {'k': 0.2, 's': 0.5, 'pow': -1, 'radii': [0.05, 0.5]},
                 'viscosity':       {'k': 1}
        }
    },
    joint_ctrl_params={'k': 0.25}
)


STRONG_POSE = dict(
    noise_params={},
    field_params={},
    joint_ctrl_params={'k': 1000, 'pow': 2}
)

