from mimoEnv.envs import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.control.target_scheduler import ComplexTargetScheduler
from babybotreprise.control.frames import Frame, ControllableFrame
import babybotreprise.control.forcefield as ff
from babybotreprise.vision.utils import VisionParams

from typing import Dict, List
import logging

import numpy as np
from numpy.typing import NDArray

from babybotreprise.vision.utils import (
		LOGPOLAR_VISION_PARAMS, CHROMA_PARAMS, ORIENTATION_PARAMS, 
		MOTION_PARAMS, REC_SUPP_PARAMS, SALIENCY_SUPPRESSION_PARAMS,
)
from babybotreprise.control.params.body_ctrls import DEFAULT

from functools import partial
import re

class PrereachingReflex:

    SCHEDULER_TYPES = ['attention', 'random', 'random_separate', 'complex', 'fixed']
    HANDEDNESS      = ['left', 'right', 'both', 'none']
    EYE_DOMINANCE   = ['left', 'right']
    DEFAULT_COMPLEX_SCHEDULER_WEIGHTS = np.array([0.5, 0.2, 0.1, 0.2])

    _default_rand_sched_params = dict(offset=np.array([0.0, 0.0, 0.1]),
			polar_aperture=np.pi/3, azimuth_aperture=np.pi/8, radius=0.5, 
			num_points=-1, seed=42)
    _default_attn_sched_params = dict(dominant_eye=None, min_distance=0.1, max_distance=1.2,
                           default_target=None, update_every_n_steps=1, window_persist=True)

    def __init__(self, env: MIMoCustomEnv, head_target_name: str,
                vision_params: VisionParams,
                left_hand_target_name: str | None = None, right_hand_target_name: str | None = None,
                period = None, dist_args = None,
                handedness: str = 'left', dominant_eye: str = 'left',
                scheduler_type: str = 'attention', complex_sched_weights: NDArray = DEFAULT_COMPLEX_SCHEDULER_WEIGHTS,
                hand_obstacle_names: List[str] = [],
                head_obstacle_names: List[str] = [],
                fixed_target_pos: NDArray | None = None,
                attn_default_target: NDArray = np.array([0.2, 0.0, 0.1]),
                reference_qpos: Dict[str, float] = None,
                noise_params: Dict[str, Dict[str, float]] = None,
                field_params = None, joint_ctrl_params = None,
                vis_device: str = 'cpu'
                ):
        
        assert scheduler_type in self.SCHEDULER_TYPES, f"Invalid scheduler type: {scheduler_type}; expected one of {self.SCHEDULER_TYPES}"
        assert handedness in self.HANDEDNESS, f"Invalid handedness: {handedness}; expected one of {self.HANDEDNESS}"
        assert dominant_eye in self.EYE_DOMINANCE, f"Invalid dominant eye: {dominant_eye}; expected one of {self.EYE_DOMINANCE}"
        
        self.env = env

        default_ctrl = bbr.control.body_ctrls.get_ctrl("default")

        _field_params = field_params if field_params is not None else default_ctrl.field_params
        self.noise_params = noise_params if noise_params is not None else default_ctrl.noise_params
        self.jnt_ctrl_params = joint_ctrl_params if joint_ctrl_params is not None else default_ctrl.joint_ctrl_params
        
        self.HEAD_SUBSET = ['head', 'left_eye', 'right_eye']
        #self.HEAD_SUBSET = ['left_eye', 'right_eye']
        #self.HEAD_SUBSET = ['head']
        
        self.HAND_SUBSET = []


        if handedness == 'right' or handedness == 'both':
            self.HAND_SUBSET.append('right_hand')
        if handedness == 'left' or handedness == 'both':
            self.HAND_SUBSET.append('left_hand')

        # ---- Targets ----- #        
        self.head_target_name = head_target_name
        self.num_controllers = 1


        if scheduler_type in ['attention', 'random']:
            self.left_hand_target_name = head_target_name   if handedness != 'right' else None
            self.right_hand_target_name = head_target_name  if handedness != 'left'  else None
            logging.debug(f"Using the same target for {handedness} hand{'s' if handedness == 'both' else ''} and head")
        elif handedness in ['left', 'right', 'both']:
            assert handedness != 'left' or left_hand_target_name is not None, "Left hand target name must be provided"
            assert handedness != 'right' or right_hand_target_name is not None, "Right hand target name must be provided"

            self.left_hand_target_name = left_hand_target_name
            self.right_hand_target_name = right_hand_target_name

            self.num_controllers = 2

            if handedness == 'both':
                if left_hand_target_name is None and right_hand_target_name is None:
                    assert False, "At least one hand target names must be provided if handedness is 'both'"

                elif left_hand_target_name is None:
                    self.left_hand_target_name = right_hand_target_name

                elif right_hand_target_name is None:
                    self.right_hand_target_name = left_hand_target_name

                else:
                    self.num_controllers = 3

        self.ref_qpos = reference_qpos

        self.targets: Dict[str, ControllableFrame] = {}

        self.targets['head'] = ControllableFrame(env, head_target_name, "body")
        if handedness == 'right' or handedness == 'both':
            self.targets['right_hand'] = ControllableFrame(env, self.right_hand_target_name, "body")
        if handedness == 'left' or handedness == 'both':
            self.targets['left_hand'] = ControllableFrame(env, self.left_hand_target_name, "body")

        # ----- Obstacles ----- #
        self.obstacles = {}
        self.obstacles['hand'] = [Frame(env, name, "body") for name in hand_obstacle_names]
        self.obstacles['head'] = [Frame(env, name, "body") for name in head_obstacle_names]

        # ----- Scheduler ----- #
   
        attn_params = self._default_attn_sched_params
        attn_params['dominant_eye'] = dominant_eye+'_eye'
        attn_params['default_target'] = attn_default_target
        attn_params['device'] = vis_device
        motion_params = MOTION_PARAMS
        motion_params['weight'] = 10.0
        attn_params['motion_params'] = motion_params
        attn_params.update(vision_params.kernels_params)

        chroma_params = CHROMA_PARAMS
        #chroma_params['weight'] = 10.0
        attn_params['chroma_params'] = chroma_params

        self.complex_sched_weights = complex_sched_weights

        if scheduler_type == 'attention':
            self.complex_sched_weights = [1, 0, 0, 0, 0]
        elif scheduler_type == 'random':
            self.complex_sched_weights = [0, 1, 0, 0, 0]
        elif scheduler_type == 'random_separate':
            self.complex_sched_weights = [0, 0, 1, 0, 0]
        elif scheduler_type == 'fixed':
            self.complex_sched_weights = [0, 0, 0, 0, 1]

        self._scheduler = ComplexTargetScheduler(env=env, period=period, dist_args=dist_args,
                                                weights=self.complex_sched_weights, 
                                                fixed_tgt=fixed_target_pos,
                                                num_controllers=self.num_controllers,
                                                rand_params=self._default_rand_sched_params,
                                                attn_params=attn_params,  trigger_on_start=True)

        # ----- EEFs ----- #
        self.eefs = {h: Frame(env, f"eef:{h}", "site", heading=np.asarray([1, 0, 0])) for h in self.HEAD_SUBSET}
        self.eefs.update({h: Frame(env, f"eef:{h}", "site", heading=np.asarray([0, (-1)**('right' in h), 0])) for h in self.HAND_SUBSET})

        # ----- Fields ----- #
        self.fields = {}

        def preprocess_field_params(params: Dict[str, Dict]) -> Dict[str, Dict]:
            proc_params = params.copy()

            for func_name in params.keys():
                func_params = proc_params.pop(func_name)

                if 'repulsive' in func_name:
                    is_repulsive = True
                    func_name = re.sub(r'repulsive[^a-zA-Z]*', '', func_name)
                else:
                    is_repulsive = func_params.pop("is_repulsive", False) # in case it's already expressed

                
                func_params['is_repulsive'] = is_repulsive

                if 'frame' in func_params:
                    if isinstance(func_params['frame'], partial):
                        func_params['frame'] = func_params['frame'](env)
                    elif func_params['frame'] is None:
                        func_params['frame'] = Frame(env, "world", "worldbody", np.array([0,0,1]))

                proc_params[func_name] = func_params

            return proc_params

        # Eyes + Head

        def get_fields(name: str, params: Dict, tgt_name: str) -> List[ff.XField]:
            
            if 'viscosity' in name: 
                return [ff.get_field(name, params)(),]
            
            _frame = params.pop('frame', None)

            if 'repulsive' in name and _frame is None:
                _obs_name = 'hand' if 'hand' in tgt_name else 'head'
                return [ff.get_field(name, params)(o) for o in self.obstacles[_obs_name]]
            
            _frame = self.targets[tgt_name] if _frame is None else _frame

            return [ff.get_field(name, params)(_frame),]


        # HEAD + EYEs Fields
        self.field_params = {}
        for k, v in _field_params.items():
            self.field_params[k] = preprocess_field_params(v)

        # EYEs Fields
        if 'orientation' in self.field_params['head']:
            if self.field_params['head']['orientation']['frame'] is None:
                self.field_params['head']['orientation']['frame'] = Frame(env, "world", "worldbody", np.array([0,0,1]))
            elif isinstance(self.field_params['head']['orientation']['frame'], partial):
                self.field_params['head']['orientation']['frame'] = self.field_params['head']['orientation']['frame'](env)

        for h in self.HEAD_SUBSET:
            self.fields[h] = []
            fp = 'head' if h == 'head' else 'eyes'
            for fname, fparams in self.field_params[fp].items():
                self.fields[h].extend(get_fields(fname, fparams, 'head'))
        
        # ARMs Fields

        for h in self.HAND_SUBSET:
            self.fields[h] = []
            for fname, fparams in self.field_params['arms'].items():
                self.fields[h].extend(get_fields(fname, fparams, h))
                
        # ----- Controller ----- #
        self.controller = bbr.control.ik_control.MultiController(env)
        
        for h in self.HAND_SUBSET:
            self.controller.add_controller(frame=self.eefs[h], subtree_type=h.replace('hand', 'arm'), fields=self.fields[h], **self.noise_params['arms'])
        
        for h in self.HEAD_SUBSET:
            k = 'head' if h == 'head' else 'eyes'
            self.controller.add_controller(frame=self.eefs[h], subtree_type=h, fields=self.fields[h], **self.noise_params[k])
        
        if self.ref_qpos:
            self.controller.add_joint_controller(target_posture=self.ref_qpos, control_params=self.jnt_ctrl_params)
        
        if self.noise_params["legs"]["noise_var"] > 0:
            self.controller.add_controller(subtree_type='legs', **self.noise_params["legs"])
        

    def step(self, img_left: NDArray, img_right: NDArray) -> NDArray:
        sampled_tgt = self._scheduler(img_left, img_right)
        if sampled_tgt is not None:
            for (target, s_tgt) in zip(self.targets.values(), sampled_tgt):
                target.xpos = s_tgt

        return self.controller.step()
    
    @property
    def targets_xpos(self) -> Dict[str, NDArray]:
        return {k: v.xpos for k, v in self.targets.items()}
    
    @property
    def targets_xquat(self) -> Dict[str, NDArray]:
        return {k: v.xquat for k, v in self.targets.items()}
    
    @property
    def targets_pose(self) -> Dict[str, Dict[str, NDArray]]:
        return {k: {"xpos": v.xpos, "xquat": v.xquat} for k, v in self.targets.items()} 
    
    @property
    def eef_pose(self) -> Dict[str, Dict[str, NDArray]]:
        return {k: {"xpos": v.xpos, "xquat": v.xquat} for k, v in self.eefs.items()}