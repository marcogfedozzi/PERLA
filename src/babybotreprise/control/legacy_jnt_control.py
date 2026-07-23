import numpy as np

import mimoEnv.envs.mimo_env as me
from babybotreprise.control.utils import IndexGetter

from typing import Dict

from numpy.typing import NDArray



class ConstraintJointController(JointController):
	DEFAULT_CTRL_PARAMS = [1e-5, 1e-4, 1, 0.5, 6] # Almost inactive

	def __init__(self, env: me.MIMoEnv, target_posture: Dict[str, float], control_params: Dict[str, Dict[str, float]], *args, **kwargs):
		super().__init__(env, target_posture, control_params, *args, **kwargs)

		self.step_foo = self._switch_on

	def set_control_params(self, params: Dict):
		# params keys are supposed to be entries for IndexGetter
		self.ctrl_params = np.zeros((self.tgt_pose.shape[0], 5), dtype=np.float64)
		self.ctrl_params[:] = self.DEFAULT_CTRL_PARAMS

		for key in params.keys():
			_idxs = IndexGetter(self.model)(subtree_type=key)
			if _idxs is None: # deal with potentially extra parameters
				continue

			for jnt_name in _idxs['joint_names']:
				_i = self.inv_map.get(jnt_name, None)
				if _i is None: continue

				assert len(params[key]) == 5, f"Expected 5 SOLIMP control parameters, got {len(params[key])} for {key=}."

				self.ctrl_params[_i] = params[key]
				r = self.model.joint(jnt_name).range
				self.ctrl_params[_i, 2] *= r[1] - r[0]

	def set_pose(self, target_posture: Dict[str, float]):
		super().set_pose(target_posture)

		self.eq_ids = np.zeros_like(self.tgt_pose, dtype=np.int32)
		# get all equality ids
		for i, jnt_name in enumerate(self._indexes['joint_names']):
			self.eq_ids[i] = self.model.eq(jnt_name).id
		
	def _get_polycoef(self, eq_ids: NDArray):
		return self.model.eq_data[eq_ids, :5]
	
	def _update_ctrl(self):
		self.model.eq_data[self.eq_ids, 0] 	= self.tgt_pose
		self.model.eq_data[self.eq_ids, 1:5] = 0
		self.model.eq_solimp[self.eq_ids] = self.ctrl_params
		self.model.eq_solref[self.eq_ids] = np.array([0.05, 0.6]) # np.array([0.05, 0.6])
	
	def step(self, *args, **kwargs):
		"""Take a step in the control loop."""
		
		self.step_foo()
		return np.zeros((self.model.nu), dtype=np.float64)
	
	def _step(self, qact, Q):
		return self.step(qact), Q

	def _activate_constraints(self):
		"""Activate the equality constraints."""
		
		self.model.eq_active[self.eq_ids] = 1


	def _deactivate_constraints(self):
		"""Activate the equality constraints."""
		
		self.model.eq_active[self.eq_ids] = 0

	def _switch_on(self):
		self._activate_constraints()
		self.step_foo = lambda : None
	
	def _switch_off(self):
		self._deactivate_constraints()
		self.step_foo = lambda : None

	def __repr__(self):
		return f"{self.target_posture}\n{self.eq_ids=}\n Polycoef: {self.model.eq_data[self.eq_ids]}\nSolimp: {self.model.eq_solimp[self.eq_ids]}\nSolref: {self.model.eq_solref[self.eq_ids]}"