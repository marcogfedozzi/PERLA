from mimoEnv.envs import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.control.target_scheduler import ComplexTargetScheduler
from babybotreprise.control.frames import Frame, ControllableFrame
import babybotreprise.control.forcefield as ff

from typing import Dict, List
import logging

import numpy as np
from numpy.typing import NDArray

from babybotreprise.vision.utils import (
		LOGPOLAR_VISION_PARAMS, CHROMA_PARAMS, ORIENTATION_PARAMS, 
		MOTION_PARAMS, REC_SUPP_PARAMS, SALIENCY_SUPPRESSION_PARAMS,
)


class PrereachingReflex:

    SCHEDULER_TYPES = ['attention', 'random', 'random_separate', 'complex', 'fixed']
    HANDEDNESS      = ['left', 'right', 'both', 'none']
    EYE_DOMINANCE   = ['left', 'right']
    DEFAULT_COMPLEX_SCHEDULER_WEIGHTS = np.array([0.5, 0.2, 0.1, 0.2])
    DEFAULT_FIELDS_PARAMS = {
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

    _default_rand_sched_params = dict(offset=np.array([0.0, 0.0, 0.1]),
			polar_aperture=np.pi/3, azimuth_aperture=np.pi/8, radius=0.5, 
			num_points=-1, seed=42)
    _default_attn_sched_params = dict(dominant_eye=None, min_distance=0.1, max_distance=1.2,
                           default_target=None, update_every_n_steps=1, window_persist=True)
    
    DEFAULT_NOISE_PARAMS = {
        "head": {"noise_var": 0.0, "noise_lambda": 1.0},
        "eyes": {"noise_var": 0.0, "noise_lambda": 1.0},
        "arms": {"noise_var": 0.0, "noise_lambda": 1.0},
        "legs": {"noise_var": 0.0, "noise_lambda": 1.0},
    }

    def __init__(self, env: MIMoCustomEnv, head_target_name: str,
                left_hand_target_name: str | None = None, right_hand_target_name: str | None = None,
                period = None, dist_args = None,
                handedness: str = 'left', dominant_eye: str = 'left',
                scheduler_type: str = 'attention', complex_sched_weights: NDArray = DEFAULT_COMPLEX_SCHEDULER_WEIGHTS,
                hand_obstacle_names: List[str] = [],
                fixed_target_pos: NDArray | None = None,
                attn_default_target: NDArray = np.array([0.2, 0.0, 0.1]),
                reference_qpos: Dict[str, float] = None,
                noise_params: Dict[str, Dict[str, float]] = {},
                field_params = {}):
        
        assert scheduler_type in self.SCHEDULER_TYPES, f"Invalid scheduler type: {scheduler_type}; expected one of {self.SCHEDULER_TYPES}"
        assert handedness in self.HANDEDNESS, f"Invalid handedness: {handedness}; expected one of {self.HANDEDNESS}"
        assert dominant_eye in self.EYE_DOMINANCE, f"Invalid dominant eye: {dominant_eye}; expected one of {self.EYE_DOMINANCE}"
        
        self.env = env

        self.field_params = self.DEFAULT_FIELDS_PARAMS
        self.field_params.update(field_params)
        
        self.HEAD_SUBSET = ['head', 'left_eye', 'right_eye']
        #self.HEAD_SUBSET = ['left_eye', 'right_eye']
        #self.HEAD_SUBSET = ['head']
        
        self.HAND_SUBSET = []

        self.noise_params = self.DEFAULT_NOISE_PARAMS
        self.noise_params.update(noise_params)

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
        self.hand_obstacles = [Frame(env, name, "body") for name in hand_obstacle_names]

        # ----- Scheduler ----- #
   
        attn_params = self._default_attn_sched_params
        attn_params['dominant_eye'] = dominant_eye+'_eye'
        attn_params['default_target'] = attn_default_target
        motion_params = MOTION_PARAMS
        motion_params['weight'] = 10.0
        attn_params['motion_params'] = motion_params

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
        # Eyes + Head

        def get_fields(name: str, params: Dict, tgt_name: str) -> List[ff.XField]:
            
            if 'viscosity' in name: 
                return [ff.get_field(name, params)(),]
            
            if 'repulsive' in name:
                return [ff.get_field(fname, fparams)(o) for o in self.hand_obstacles]

            _frame = params.pop('frame', self.targets[tgt_name])
            return [ff.get_field(name, params)(_frame),]


        # HEAD + EYEs Fields

        # EYEs Fields

        if 'orientation' in self.field_params['head'] and self.field_params['head']['orientation']['frame'] is None:
            self.field_params['head']['orientation']['frame'] = Frame(env, "world", "worldbody", np.array([0,0,1]))
 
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
        
        for h in self.HEAD_SUBSET:
            k = 'head' if h == 'head' else 'eyes'
            self.controller.add_controller(frame=self.eefs[h], subtree_type=h, fields=self.fields[h], **self.noise_params[k])
        
        for h in self.HAND_SUBSET:
            self.controller.add_controller(frame=self.eefs[h], subtree_type=h.replace('hand', 'arm'), fields=self.fields[h], **self.noise_params['arms'])

        if self.ref_qpos:
            joint_ctrl_params = dict(k=100.0, pow=2.0, s=1.0, min=None, max=None, thresh=1e-3)
            self.controller.add_joint_controller(target_posture=self.ref_qpos, controller_kwargs=joint_ctrl_params)
        
        if self.noise_params["legs"]["noise_var"] > 0:
            self.controller.add_controller(subtree_type='legs', **self.noise_params["legs"])

    def step(self, obs: NDArray) -> NDArray:
        sampled_tgt = self._scheduler(obs)
        if sampled_tgt is not None:
            for (target, s_tgt) in zip(self.targets.values(), sampled_tgt):
                target.xpos = s_tgt

        return self.controller.step()