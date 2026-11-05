__all__ = ["BodyPose"]

import numpy as np
from typing import Dict, Tuple


class BodyPose:
    def __init__(self, fixed_joint_posture: Dict[str, float], target_joint_posture: Dict[str, float], 
                 init_xpos: np.ndarray, init_xquat: np.ndarray, locked: bool = False, name: str = "", **kwargs):
        
        self._fixed_joint_posture = fixed_joint_posture
        self._target_joint_posture = target_joint_posture

        self._init_xpos = init_xpos
        self._init_xquat = init_xquat
        self._locked = locked
        self.name = name

    @property
    def fixed_joint_posture(self) -> Dict[str, float]:
        return self._fixed_joint_posture
    @fixed_joint_posture.setter
    def fixed_joint_posture(self, value):
        raise AttributeError("Cannot set fixed_joint_posture directly.")
    
    @property
    def target_joint_posture(self) -> Dict[str, float]:
        return self._target_joint_posture
    @target_joint_posture.setter
    def target_joint_posture(self, value):
        raise AttributeError("Cannot set target_joint_posture directly.")
    
    @property
    def init_xpos(self) -> Tuple[float, float, float]:
        return self._init_xpos
    @init_xpos.setter
    def init_xpos(self, value):
        raise AttributeError("Cannot set init_xpos directly.")
    
    @property
    def init_xquat(self) -> Tuple[float, float, float, float]:
        return self._init_xquat
    @init_xquat.setter
    def init_xquat(self, value):
        raise AttributeError("Cannot set init_xquat directly.")
    
    @property
    def locked(self) -> bool:
        return self._locked
    @locked.setter
    def locked(self, value):
        raise AttributeError("Cannot set locked directly.")
    
"""
def get_pose(pose_name: str) -> BodyPose:
    pose = {}
    if pose_name in ["sitting", "sit"]:
        pose = SITTING_POSITION
    elif pose_name in ["lying_supine", "supine", "lie_supine"]:
        pose = LYING_SUPINE_POSITION
    elif pose_name in ["lying_prone", "prone", "lie_prone"]:
        pose = LYING_PRONE_POSITION
    elif pose_name in ["lying_side", "side", "lie_side"]:
        pose = LYING_SIDE_POSITION
    else:
        raise ValueError(f"Unknown pose name: {pose_name}")
    
    return BodyPose(**pose)
    
# =================================== #


SITTING_POSITION = dict(
    fixed_joint_posture = {
        "robot:hip_bend1": 1.1,
        "robot:hip_lean2": 0.0,
        "robot:hip_rot2": 0.0,
        "robot:hip_bend2": 1.2,
    },
    target_joint_posture={
        "robot:right_elbow": -1.1,
        "robot:left_elbow": -1.1,

        "robot:right_hip1": -1.24,   "robot:right_hip2": -0.487,
        "robot:right_hip3": 0.544,   "robot:right_knee": -1.57,
        "robot:right_foot1": -0.279, "robot:right_foot2": 0.53,
        "robot:right_foot3": 0.0131, 

        "robot:left_hip1": -1.24,  "robot:left_hip2": -0.487,
        "robot:left_hip3": 0.544,  "robot:left_knee": -1.57,
        "robot:left_foot1": -0.279, "robot:left_foot2": 0.53,
        "robot:left_foot3": 0.0131, 

        "robot:right_toes": -0.5,
        "robot:left_toes": -0.5,
    },
    init_xpos = [0.0579584, -0.00157173, 0.0566738],
    init_xquat = [0.892294, -0.0284863, -0.450353, -0.0135029],
    locked=True
)

LYING_SUPINE_POSITION = dict(
    fixed_joint_posture={},
    target_joint_posture={
        # Elbows generally flexed
        "robot:right_shoulder_horizontal": -0.34,
        "robot:right_shoulder_ad_ab": 0.212,
        "robot:right_shoulder_rotation": -0.453,
        "robot:right_elbow": -2.38,
        "robot:right_hand1": -0.723,


        "robot:left_shoulder_horizontal": -0.34,
        "robot:left_shoulder_ad_ab": 0.212,
        "robot:left_shoulder_rotation": -0.453,
        "robot:left_elbow": -2.38,
        "robot:left_hand1": -0.723,

       # Lower extremities generally flexed and rotated outward
        "robot:right_hip1": -1.24,   "robot:right_hip2": -0.487,
        "robot:right_hip3": 0.544,   "robot:right_knee": -1.57,
        "robot:right_foot1": -0.279, "robot:right_foot2": 0.53,
        "robot:right_foot3": 0.0131, 

        "robot:left_hip1": -1.24,  "robot:left_hip2": -0.487,
        "robot:left_hip3": 0.544,  "robot:left_knee": -1.57,
        "robot:left_foot1": -0.279, "robot:left_foot2": 0.53,
        "robot:left_foot3": 0.0131, 

        "robot:right_toes": -0.5,
        "robot:left_toes": -0.5,
    },
    init_xpos = [0.0579584, -0.00157173, 0.07],
    init_xquat = [0.70710678, 0., -0.70710678, 0., ]
)

LYING_PRONE_POSITION = dict(
    fixed_joint_posture={},
    target_joint_posture={
        # Elbows generally flexed
        "robot:right_shoulder_horizontal": 0.63,
        "robot:right_shoulder_ad_ab": 0.0,
        "robot:right_shoulder_rotation": -0.20,
        "robot:right_elbow": -2.46,
        "robot:right_hand1": 1.57,

        "robot:left_shoulder_horizontal": 0.63,
        "robot:left_shoulder_ad_ab": 0.0,
        "robot:left_shoulder_rotation": -0.20,
        "robot:left_elbow": -2.46,
        "robot:left_hand1": 1.57,


       # Lower extremities generally flexed and rotated outward
        "robot:right_hip1": -1.6,   "robot:right_hip2": -0.154,
        "robot:right_hip3": 0.25,   "robot:right_knee": -2.0,
        "robot:right_foot1": -0.558,

        "robot:left_hip1": -1.6,   "robot:left_hip2": -0.154,
        "robot:left_hip3": 0.25,   "robot:left_knee": -2.0,
        "robot:left_foot1": -0.558,

        "robot:right_toes": 0.5,
        "robot:left_toes": 0.5,
    },
    init_xpos = [0.0579584, -0.00157173, 0.2],
    init_xquat = [0, 0.70710678, 0., -0.70710678]
)

LYING_SIDE_POSITION = ..."
"""
