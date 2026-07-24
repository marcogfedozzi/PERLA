from mimoEnv.envs import MIMoCustomEnv

import babybotreprise as bbr
from babybotreprise.control.target_scheduler import TargetScheduler
from babybotreprise.control.frames import Frame, ControllableFrame
from babybotreprise.control.id_control import MultiController
import babybotreprise.control.forcefield as ff
from babybotreprise.control.eef_point import EEFPoint

from typing import Dict, List
import logging

import numpy as np
from numpy.typing import NDArray

from functools import partial, cached_property

class PrereachingReflex:

    HANDEDNESS      = ['left', 'right', 'both', 'none']
    EYE_DOMINANCE   = ['left', 'right']
    DEFAULT_COMPLEX_SCHEDULER_WEIGHTS = np.array([0.5, 0.2, 0.1, 0.2])
    DEFAULT_BETA = 1e-6

    def __init__(self, env: MIMoCustomEnv, 
                target_scheduler: TargetScheduler,
                controller: MultiController,
                head_target_name: str,
                eyes_target_name: str,
                left_hand_target_name: str,
                right_hand_target_name: str,
                handedness: str,
                dominant_eye: str,
                head_obstacle_names: List[str],
                hand_obstacle_names: List[str],
                reference_qpos: Dict[str, float],
                field_params: Dict[str, Dict] = None,
                noise_params: Dict[str, Dict] = None,
                joint_ctrl_params: Dict[str, Dict] = None,
                low_pass_target_beta: Dict[str, float] | float = None,
                isolate_actuator_groups: bool = True
                ):
        
        assert handedness in self.HANDEDNESS, f"Invalid handedness: {handedness}; expected one of {self.HANDEDNESS}"
        assert dominant_eye in self.EYE_DOMINANCE, f"Invalid dominant eye: {dominant_eye}; expected one of {self.EYE_DOMINANCE}"
        
        self.env = env

        _field_params = field_params
        self.noise_params = noise_params
        self.jnt_ctrl_params = joint_ctrl_params
        
        self.HEAD_SUBSET = ['head', 'left_eye', 'right_eye']
        #self.HEAD_SUBSET = ['left_eye', 'right_eye', 'head']
        #self.HEAD_SUBSET = ['head', 'right_eye', 'left_eye']
        
        self.HAND_SUBSET = []


        if handedness == 'right' or handedness == 'both':
            self.HAND_SUBSET.append('right_hand')
        if handedness == 'left' or handedness == 'both':
            self.HAND_SUBSET.append('left_hand')


        # ----- Scheduler ----- #

        self._scheduler: TargetScheduler = target_scheduler(env=env) # WARN: not initialized yet

        # ---- Targets ----- #        

        self.head_target_name = head_target_name
        self.eyes_target_name = eyes_target_name
        self.num_controllers = 2


        #if self._scheduler.is_attn() or self._scheduler.is_rand():
        #    self.left_hand_target_name = head_target_name   if handedness != 'right' else None
        #    self.right_hand_target_name = head_target_name  if handedness != 'left'  else None
        #    logging.debug(f"Using the same target for {handedness} hand{'s' if handedness == 'both' else ''} and head")
        
        #el
        if handedness in ['left', 'right', 'both']:
            assert handedness != 'left' or left_hand_target_name is not None, "Left hand target name must be provided"
            assert handedness != 'right' or right_hand_target_name is not None, "Right hand target name must be provided"

            self.left_hand_target_name = left_hand_target_name
            self.right_hand_target_name = right_hand_target_name

            self.num_controllers += 1

            if handedness == 'both':
                if left_hand_target_name is None and right_hand_target_name is None:
                    assert False, "At least one hand target names must be provided if handedness is 'both'"

                elif left_hand_target_name is None:
                    self.left_hand_target_name = right_hand_target_name

                elif right_hand_target_name is None:
                    self.right_hand_target_name = left_hand_target_name

                else:
                    self.num_controllers += 1

        self._scheduler.init(num_controllers=self.num_controllers)
        
        self.ref_qpos = reference_qpos

        # ----- Targets ----- #

        self.targets: Dict[str, ControllableFrame] = {} # will contain the smoothed (low-pass) target position
        self.real_target_xpos: Dict[str, NDArray] = {} # Contains the sampled xpos of the targets
        self.betas: Dict[str, float] = {}

        self.targets['head'] = ControllableFrame(env, head_target_name, "body")
        self.targets['eyes'] = ControllableFrame(env, eyes_target_name, "body")
        if handedness == 'right' or handedness == 'both':
            self.targets['right_hand'] = ControllableFrame(env, self.right_hand_target_name, "body")
        if handedness == 'left' or handedness == 'both':
            self.targets['left_hand'] = ControllableFrame(env, self.left_hand_target_name, "body")

        for tgt_name, tgt in self.targets.items():
            self.real_target_xpos[tgt_name] = tgt.xpos

        # Time constants for low pass filtering of targets
        if isinstance(low_pass_target_beta, (float, int)):
            self.betas = {tgt_name: low_pass_target_beta for tgt_name in self.targets}
        elif low_pass_target_beta is None:
            self.betas = {tgt_name: self.DEFAULT_BETA for tgt_name in self.targets}
        else:
            self.betas = {tgt_name: low_pass_target_beta.get(tgt_name, self.DEFAULT_BETA) for tgt_name in self.targets}
    
        # ----- Obstacles ----- #
        self.obstacles = {}
        self.obstacles['hand'] = [Frame(env, name, "body") for name in hand_obstacle_names]
        self.obstacles['head'] = [Frame(env, name, "body") for name in head_obstacle_names]

        # ----- EEFs ----- #
        self.eefs = {h: EEFPoint(Frame(env, f"eef:{h}", "site", heading=np.asarray([1, 0, 0])), name=h) for h in self.HEAD_SUBSET}
        self.eefs.update({h: EEFPoint(Frame(env, f"eef:{h}", "site", heading=np.asarray([0, (-1)**('right' in h), 0])), name=h) for h in self.HAND_SUBSET})

        # ----- Fields ----- #
        self.fields = {}

        def preprocess_field_params(params: Dict[str, Dict]) -> Dict[str, Dict]:
            proc_params = params.copy()

            for func_name in params.keys():
                func_params = proc_params.pop(func_name)

                if 'repulsive' in func_name:
                    is_repulsive = True
                    #func_name = re.sub(r'repulsive[^a-zA-Z]*', '', func_name)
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
            proc_params = params.copy()
            if 'viscosity' in name: 
                return [ff.get_field(name, proc_params)(),]
            
            _frame = proc_params.pop('frame', None)

            if 'repulsive' in name and _frame is None:
                _obs_name = 'hand' if 'hand' in tgt_name else 'head'
                return [ff.get_field(name, proc_params)(o) for o in self.obstacles[_obs_name]]
            
            _frame = self.targets[tgt_name] if _frame is None else _frame

            return [ff.get_field(name, proc_params)(_frame),]


        # HEAD + EYEs Fields
        self.field_params = {}
        for k, v in _field_params.items():
            if not isinstance(v, dict):
                continue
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
        self.controller: MultiController = controller(env=env)

        """
        self.controller.add_controller(eef=self.eefs["head"], subtree_type="head", fields=self.fields["head"], **self.noise_params["head"]) # DEBUG
        """

        controller_kwargs = dict(use_underactuation=isolate_actuator_groups)

        for h in self.HEAD_SUBSET:
            k = 'head' if h == 'head' else 'eyes'
            kwargs = controller_kwargs.copy()
            kwargs.update(self.noise_params[k])
            self.controller.add_controller(eef=self.eefs[h], subtree_type=h, fields=self.fields[h], controller_kwargs=kwargs)

        for h in self.HAND_SUBSET:
            kwargs = controller_kwargs.copy()
            kwargs.update(self.noise_params['arms'])
            self.controller.add_controller(eef=self.eefs[h], subtree_type=h.replace('hand', 'arm'), fields=self.fields[h], controller_kwargs=kwargs)
        
        if self.ref_qpos:
            self.controller.add_joint_controller(target_posture=self.ref_qpos, control_params=self.jnt_ctrl_params)
        
        try:
            self.controller.add_controller(subtree_type='legs', controller_kwargs=self.noise_params["legs"])
        except ValueError as e:
            logging.info(f"Unable to add 'legs' controller because of error: {e}. Skipping it.")
        

    def step(self, img_left: NDArray, img_right: NDArray) -> NDArray:
        sampled_tgt = self._scheduler(img_left, img_right)
        if sampled_tgt is not None:
            #for (target, s_tgt) in zip(self.targets.values(), sampled_tgt):
            #
            #    target.xpos = s_tgt
            #print('*'*50)
            for (tgt_name, s_tgt) in zip(self.targets, sampled_tgt):
                self.real_target_xpos[tgt_name] = s_tgt

        # target smoothing, to avod sudden jumps between successive targets and achieve a smoother control
        for tgt_name, target in self.targets.items():
            #print(f"{tgt_name}: {self.real_target_xpos[tgt_name]} - {target.xpos} = {self.real_target_xpos[tgt_name] - target.xpos}")
            target.xpos += (1 - np.exp( -self.dt / self.betas[tgt_name])) * (self.real_target_xpos[tgt_name] - target.xpos)
            #print(f"{tgt_name}: {self.targets[tgt_name].xpos} [{self.real_target_xpos[tgt_name]}] (({1 - np.exp( -self.dt / self.betas[tgt_name])}))")
            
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

    @cached_property
    def dt(self):
        return self.env.model.opt.timestep
    