__all__ = ["get_ctrl", "BodyCtrl"]

import numpy as np
from numpy.typing import NDArray
from typing import Dict, Tuple

from functools import partial
from babybotreprise.control.frames import Frame
from copy import deepcopy

class BodyCtrl:

    _DEFAULT_NOISE_PARAMS = {
        "head": {"noise_var": 0.0, "noise_lambda": 1.0},
        "eyes": {"noise_var": 0.0, "noise_lambda": 1.0},
        "arms": {"noise_var": 0.0, "noise_lambda": 1.0},
        "legs": {"noise_var": 0.0, "noise_lambda": 1.0},
    }
    _DEFAULT_FIELD_PARAMS = {}
    #    'head': {'misalignment':    {'k': 200, 's': 0.5, 'pow': 2},
    #             'orientation':     {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},
    #            }, 
    #    'eyes': {'misalignment':    {'k': 500, 's': 1.0, 'pow': 1},
    #             'viscosity':       {'k': [0,50]}
    #            }, 
    #    'arms': {'translation':     {'k': 1, 's': 0.1, 'max': 10, 'pow': 2},
    #             'misalignment':    {'k': 5, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
    #             'viscosity':        {'k': 1}
    #    }
    #}
    _DEFAULT_JOINT_CTRL_PARAMS = {
        'head': [0.001, 0.01, 0.99, 0.999, 10], # Almost inactive
        'eyes': [0.001, 0.01, 0.99, 0.999, 10],
        'arms': [0.001, 0.01, 0.99, 0.999, 10],
        'legs': [0.001, 0.01, 0.99, 0.999, 10],
    }

    def __init__(self, noise_params: Dict[str, Dict[str, float]], 
                 field_params: Dict[str, Dict[str, Dict[str, float]]],
                 joint_ctrl_params: Dict[str, float],):
        
        self._noise_params = self._update_dict(self._DEFAULT_NOISE_PARAMS, noise_params)
        self._field_params = self._update_dict(self._DEFAULT_FIELD_PARAMS, field_params)
        self._joint_ctrl_params = self._update_dict(self._DEFAULT_JOINT_CTRL_PARAMS, joint_ctrl_params)

    @classmethod
    def _update_dict(cls, default_dict: Dict, new_dict: Dict) -> Dict:
        for key, value in new_dict.items():
            if key in default_dict and isinstance(value, dict):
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
    

def get_ctrl(ctrl_name: str = None, 
             ctrl_field_p: str = None, ctrl_joint_p: str = None, ctrl_noise_p: str = None) -> BodyCtrl:
    _params = {}

    assert (ctrl_name is not None) or ctrl_field_p is not None or ctrl_joint_p is not None or ctrl_noise_p is not None, "Either ctrl_name or all three ctrl params must be provided."

    if ctrl_name is not None:
        if ctrl_name in ["default"]:
            _params = DEFAULT
        elif ctrl_name in ["strong_muscles", "strong"]:
            _params = STRONG_MUSCLES
        elif ctrl_name in ["weak_muscles", "weak"]:
            _params = WEAK_MUSCLES
        elif ctrl_name in ["strong_pose", "pose"]:
            _params = STRONG_POSE
        elif ctrl_name in ["noisy", "noise"]:
            _params = NOISY
        else:
            raise ValueError(f"Unknown ctrl name: {ctrl_name}")
    else:
        if ctrl_field_p in ["strong"]:
            _params['field_params'] = STRONG_FP
        elif ctrl_field_p in ["weak"]:
            _params['field_params'] = WEAK_FP
        elif ctrl_field_p in ["lax"]:
            _params['field_params'] = LAX_FP
        elif ctrl_field_p in ["arm"]:
            _params['field_params'] = ARM_CTRL_FP
        elif ctrl_field_p in ["prone"]:
            _params['field_params'] = PRONE_FP
        elif ctrl_field_p is None:
            _params['field_params'] = {}
        else:
            raise ValueError(f"Unknown ctrl_field_p name: {ctrl_field_p}")

        if ctrl_joint_p in ["strong"]:
            _params['joint_ctrl_params'] = STRONG_JP
        elif ctrl_joint_p in ["weak"]:
            _params['joint_ctrl_params'] = WEAK_JP
        elif ctrl_joint_p in ["legs"]:
            _params['joint_ctrl_params'] = LEGS_JP
        elif ctrl_joint_p is None:
            _params['joint_ctrl_params'] = {}
        else:
            raise ValueError(f"Unknown ctrl_joint_p name: {ctrl_joint_p}")

        if ctrl_noise_p in ["strong"]:
            _params['noise_params'] = STRONG_NP
        elif ctrl_noise_p in ["weak"]:
            _params['noise_params'] = WEAK_NP
        elif ctrl_noise_p in ["consistent"]:
            _params['noise_params'] = CONSISTENT_NP
        elif ctrl_noise_p is None:
            _params['noise_params'] = {}
        else:
            raise ValueError(f"Unknown ctrl_noise_p name: {ctrl_noise_p}")
        
    params = deepcopy(_params)
    
    return BodyCtrl(**params)

DEFAULT = dict(
    noise_params={},
    field_params={},
    joint_ctrl_params={}
)

PRONE_FP = {
    'head': {
        #'orientation': {'k': 20, 's': np.pi/16, 'pow': -1, 'radii': [np.pi/16, np.pi/4], 
        #                'frame': partial(Frame, name='world', ftype='worldbody', heading=[0,0,-1]), 
        #                'is_repulsive': True,
        #                'align_same_k': False},
        'orientation':      {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},
            }, 
    'eyes': {}, 
    'arms': {}
}

#PRONE_FP = {
#    'head': {'misalignment':    {'k': 200, 's': 0.5, 'pow': 2},
#            'orientation':      {'k': 20, 's': 0.3, 'pow': -1, 'radii': [np.pi/16, np.pi/4], 
#                                 'frame': partial(Frame, name='world', ftype='worldbody', heading=[0,0,-1]), 
#                                 'is_repulsive': True,
#                                 'align_same_k': False},}, 
#    'eyes': {'misalignment':    {'k': 100, 's': 1.0, 'pow': 1},
#            'viscosity':        {'k': [0,10]}}, 
#    'arms': {'translation':     {'k': 10, 's': 0.1, 'max': 10, 'pow': 2},
#            'viscosity':        {'k': 1}
#    }
#}

ARM_CTRL_FP = {
    'head': {'misalignment':    {'k': 200, 's': 0.5, 'pow': 2},
            'orientation':      {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},}, 
    'eyes': {'misalignment':    {'k': 500, 's': 1.0, 'pow': 1},
            'viscosity':        {'k': [0,50]}}, 
    'arms': {'translation':     {'k': 100, 's': 0.1, 'max': 10, 'pow': 2},
            'misalignment':     {'k': 100, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
            #'repulsive-translation': 
            #                    {'k': 1, 's': 0.5, 'pow': -1, 'radii': [0.05, 0.5]},
            'viscosity':        {'k': 10}
    }
}

STRONG_FP = {
    'head': {'misalignment':    {'k': 200, 's': 0.5, 'pow': 2},
            'orientation':      {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},}, 
    'eyes': {'misalignment':    {'k': 500, 's': 1.0, 'pow': 1},
            'viscosity':        {'k': [0,50]}}, 
    'arms': {'translation':     {'k': 5, 's': 0.1, 'max': 10, 'pow': 1},
            'misalignment':     {'k': 5, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
            'repulsive-translation': 
                                {'k': 1, 's': 0.5, 'pow': -1, 'radii': [0.1, 0.5]},
            'viscosity':        {'k': 1}}
}

WEAK_FP = {
    'head': {'misalignment':    {'k': 100, 's': 0.5, 'pow': 2},
            'orientation':      {'k': 20, 's': 0.3, 'pow': 2, 'frame': None},}, 
    'eyes': {'misalignment':    {'k': 300, 's': 1.0, 'pow': 1},
            'viscosity':        {'k': [0,30]}}, 
    'arms': {'translation':     {'k': 1, 's': 0.1, 'max': 10, 'pow': 2},
            'misalignment':     {'k': 2, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
            'repulsive-translation': 
                                {'k': 0.2, 's': 0.5, 'pow': -1, 'radii': [0.05, 0.5]},
            'viscosity':        {'k': 1}}
}

LAX_FP = {
    'head': {'misalignment':   {'k': 10, 's': 0.5, 'pow': 2},
            'orientation':     {'k': 10, 's': 0.3, 'pow': 2, 'frame': None}, 
            'viscosity':       {'k': [0, 30]}},
    'eyes': {'misalignment':   {'k': 30, 's': 1.0, 'pow': 1},
            'viscosity':       {'k': [0,30]}}, 
    'arms': {'translation':    {'k': 1, 's': 0.1, 'max': 10, 'pow': 1},
            'misalignment':    {'k': 2, 's': 1, 'pow': 2, 'radii': [0.1, 0.3]},
            'viscosity':       {'k': 5}}
}

# JP values: constraint values from MuJoCo API
# TODO: add parameters explanation
STRONG_JP = {
    'head': [0.01, 0.2, 0.125, 0.7, 4],
    'eyes': [0.01, 0.2, 0.125, 0.7, 4],
    'arms': [0.01, 0.2, 0.125, 0.7, 4],
    'legs': [0.01, 0.2, 0.125, 0.7, 4],
}

WEAK_JP = {
    'head': [0.01, 0.02, 0.5, 0.7, 8],
    'eyes': [0.01, 0.02, 0.5, 0.7, 8],
    'arms': [0.001, 0.1, 0.8, 0.99, 2],
    'legs': [0.001, 0.02, 0.5, 0.4, 8],   
}

LEGS_JP = {
    'legs': [0.01, 0.02, 0.5, 0.7, 8],   
}


STRONG_NP = {
    "legs": {"noise_var": 2.0, "noise_lambda": 0.1 },
    "eyes": {"noise_var": 0.01, "noise_lambda": 0.1},
    "head": {"noise_var": 0.2, "noise_lambda": 0.01},
    "arms": {"noise_var": 0.3, "noise_lambda": 0.05},
}

CONSISTENT_NP = {
    "legs": {"noise_var": 2.0, "noise_lambda": 0.05 },
    "eyes": {"noise_var": 0.01, "noise_lambda": 0.01},
    "head": {"noise_var": 0.1, "noise_lambda": 0.01},
    "arms": {"noise_var": 0.8, "noise_lambda": 0.01},
}

WEAK_NP = {
    "legs": {"noise_var": 0.2, "noise_lambda": 0.1 },
    "eyes": {"noise_var": 0.01, "noise_lambda": 0.01},
    "head": {"noise_var": 0.2, "noise_lambda": 0.01},
    "arms": {"noise_var": 0.2, "noise_lambda": 0.01},
}

################################################################

STRONG_MUSCLES = dict(
    noise_params={
        "legs": {"noise_var": 0.6, "noise_lambda": 0.01 },
        "eyes": {"noise_var": 0.01, "noise_lambda": 0.1},
        "head": {"noise_var": 0.3, "noise_lambda": 0.01},
        "arms": {"noise_var": 0.4, "noise_lambda": 0.01},
    },
    field_params=STRONG_FP,
    joint_ctrl_params={}
)

NOISY = dict(
    noise_params=STRONG_NP,
    field_params=LAX_FP,
    joint_ctrl_params={
        'head': [0.01, 0.02, 0.125, 0.7, 4],
        'eyes': [0.01, 0.02, 0.125, 0.7, 4],
        'arms': [0.01, 0.02, 0.125, 0.7, 4],
        'legs': [0.01, 0.05, 0.125, 0.7, 4],}
)

WEAK_MUSCLES = dict(
    noise_params=WEAK_NP,
    field_params=WEAK_FP,
    joint_ctrl_params=WEAK_JP
)

STRONG_POSE = dict(
    noise_params={},
    field_params={},
    joint_ctrl_params=STRONG_JP
)
