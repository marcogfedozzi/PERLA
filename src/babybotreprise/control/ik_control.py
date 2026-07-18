import numpy as np

import mujoco
import mimoEnv.envs.mimo_env as me
from babybotreprise.control.eef_point import EEFPoint
from babybotreprise.control.utils import IndexGetter
from babybotreprise.control.jnt_control import ConstraintJointController
from babybotreprise.control.utils import JointGroup

from typing import Dict, List, Optional
from numpy.typing import NDArray
from functools import cached_property

def safe_invert(A, rcond=1e-6):
	if abs(np.linalg.det(A)) >= rcond:
		return np.linalg.inv(A)
	else:
		return np.linalg.pinv(A, rcond=rcond)
	
Inv = safe_invert

def operational_inertiaMatrix_from_configurational(Omega, A):
	"""
	Returns the pseudo-inertia matrix of the robot in task space, 
	given the **inverse** inertia matrix in configuration space and the task jacobian.
	"""
	return Inv(A @ Omega @ A.T )

Lambd = operational_inertiaMatrix_from_configurational

def crux(A, Omega):
	r"""
	Q_0 = I
	Q__i = Q_{i-1} * (I - (J_i^T Q_{i-1})*(J_i^T Q_{i-1})^(T+))


	See: https://www.roboticsproceedings.org/rss07/p31.pdf, 
		[1] Khatib, Oussama. "A unified approach for motion and force control of robot manipulators: 
		The operational space formulation." IEEE Journal on Robotics and Automation 3.1 (1987): 43-53.
		[2] Mistry, Michael, and Ludovic Righetti. "Operational space control of constrained and 
		underactuated systems." (2012).

	Return $J^{+} := M^{-1} \times J \times (J \times M^{-1} \times J^{t})^{-1}$ , "dynamically consistent generalized inverse"
	- J is the Jacobian of the end-effector (or, generally, task jacobian)

	- M is the inertia matrix of the robot in the configuration space
	"""
	return Omega @ A.T @ Lambd(Omega, A)

def cruxT(J, M_inv):
	"""Avoid unnecessary computation when the Transpose of the inverse is needed."""
	return  Lambd(M_inv, J) @ J @ M_inv

dynamically_consistent_generalized_inverse = crux
Khatib = crux

class Controller:
	
	def __init__(self, env: me.MIMoEnv, subtree_type: str, check_constraints: bool = True, *args, **kwargs):

		self.data = env.data
		self.model = env.model

		self.actuators = env.mimo_actuators

		self.subtree_type = subtree_type
		self._indexes = IndexGetter(self.model)(subtree_type=self.subtree_type, check_constraints=check_constraints)
		
		self.ranges = self.model.actuator_ctrlrange[self._indexes['actuator_ids']]

	def _step(self, qact = None):
		raise NotImplementedError
	
	def _clip_ctrl(self, ctrl):
		ctrl[self._indexes['actuator_ids']] = np.clip(ctrl[self._indexes['actuator_ids']], self.ranges[:,0], self.ranges[:,1])
		return ctrl

	def step(self, qact = None):
		ctrl = self._step(qact)
		ctrl = self._clip_ctrl(ctrl)
		return ctrl


class IKController(Controller):

	def __init__(self, env: me.MIMoEnv, eef: EEFPoint, subtree_type: str, *args, **kwargs):

		super().__init__(env, subtree_type)
		
		self.eef = eef

		self.err = np.empty((0))
		self.task_jac = np.empty((0))
		

		self.UA = np.eye(self.model.nv)
		self.UA[self._indexes['dof_ids'],self._indexes['dof_ids']] = 0


		self.gears = np.ones(self.model.nv) # NOTE: consider the gear of unactuated joints as 1
		self.gears[self._indexes['dof_ids']] = self.model.actuator_gear[self._indexes["actuator_ids"], 0]

		# (Dynamic) Mass Matrices

		self.M_inv = np.zeros((self._indexes['dof_ids'].shape[0], self._indexes['dof_ids'].shape[0]))
		self.M = np.zeros((self.model.nv, self.model.nv))
		self.M_inv_tmp = np.zeros((self.model.nv, self.model.nv))


	def _step(self, qact = None):	
		# 1. compute underactuation
		# 2. compute jacobian of total fields
		# 3. exhaust dofs

		y = np.zeros((self.model.nv), dtype=np.float64) # control signal

		Q = np.eye(self.model.nv)

		## ---- Dynamic Inertia Matrices ---- ##
		mujoco.mj_fullM(self.model, self.M, self.data.qM)
		
		self.M_inv = Inv(self.M)
		#self._set_M_inv()
		#self._set_Mx(self.eef.point.jac)

		## ---- Underactuation ---- ##
		qact = self.data.qfrc_bias / self.gears if qact is None else qact

		y, Q = self.underactuation(qact)

		## ---- Field effects ---- ##
		y, Q = self.field_effects(y, Q)

		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		return ctrl

		
	def underactuation(self, qfrc):
		"""Add uncontrolled forces to output forces vector."""

		y = self.UA @ qfrc

		Q = np.eye(self.model.nv) - self.UA

		return y, Q
	
	def field_effects(self, y, Q):
		F = self.eef.compute_effect(self.data.qvel)  # get force in SE(3) space
		J = self.eef.point.jac

		J_invT 	= cruxT(J, self.M_inv) 	# J^{T#}_k
		J_s_inv = J_invT @ Q 			# J^{T#}_k Q_{k-1}
		# IMPORTANT: note the use of M and not M^{-1} here, as this is the dual
		# problem of the one solved by the original Khatib formulation
		J_s 	= crux(J_s_inv, self.M) 	# (J^{T#}_k Q_{k-1})^{#} 

		#F = Inv(Lambd(self.M, J_s_inv)) @ F # desired force, unneeded, fields are already expressing a force

		# rho_k = rho_{k-1} + Q_{k-1}(J^{T#}_k Q)^{#} (F_k - J^{T#}rho_{k-1})
		y = y + Q @ J_s @ (F - J_invT @ y)
		Q = Q @ (np.eye(self.model.nv) - J_s @ J_s_inv)

		return y, Q

	
	def _set_Mx(self, J):
		Mx_inv = J @ self.M_inv @ J.T 
		
		if abs(np.linalg.det(Mx_inv)) >= 1e-6:
			self.Mx = np.linalg.inv(Mx_inv)
		else:
			self.Mx = np.linalg.pinv(Mx_inv, rcond=1e-6)

	def _set_M_inv(self):

		if abs(np.linalg.det(self.M)) >= 1e-6:
			self.M_inv = np.linalg.inv(self.M)
		else:
			self.M_inv = np.linalg.pinv(self.M, rcond=1e-6)
	
	def __repr__(self):
		return f"IKController({self.eef}) || subtree: {self.subtree_type}"

class NoiseGenerator:
	def __init__(self, ranges: NDArray,  noise_var: float, noise_lambda: float = 1.0) -> None:
		self.nv = noise_var

		self.stds = (ranges[:,1] - ranges[:,0]) / 6 # assume gaussian with limits = 3*std
		self.mus = (ranges[:,1] + ranges[:,0]) / 2
		self.prev_noise = np.zeros_like(self.mus)
		self._lambda = noise_lambda
	def __call__(self):
		noise = self._lambda * (self.nv * self.stds * np.random.randn(len(self.mus)) + self.mus) + (1-self._lambda)*self.prev_noise
		self.prev_noise = noise
		return noise

class NoisyIKController(IKController):

	def __init__(self, env: me.MIMoEnv, eef: EEFPoint, subtree_type: str, noise_var: float, noise_lambda: float = 1.0, *args, **kwargs):
		super().__init__(env, eef, subtree_type)
		self.noise_gen = NoiseGenerator(self.model.actuator_ctrlrange[self._indexes['actuator_ids']], noise_var, noise_lambda)

	def _step(self, qact = None):
		ctrl = super()._step(qact)
		ctrl[self._indexes['actuator_ids']] += self.noise_gen()
		return ctrl

class NoiseController(Controller):

	def __init__(self, env: me.MIMoEnv, subtree_type: str, noise_var: float, noise_lambda: float = 1.0, *args, **kwargs):

		super().__init__(env, subtree_type)
		self.noise_gen = NoiseGenerator(self.model.actuator_ctrlrange[self._indexes['actuator_ids']], noise_var, noise_lambda)

	def _step(self, qact = None):
		ctrl = np.zeros((self.model.nu), dtype=np.float64)
		ctrl[self._indexes['actuator_ids']] += self.noise_gen()
		return ctrl
	
class MultiController(Controller):
	
	def __init__(self, env: me.MIMoEnv):
		super().__init__(env, 'anything', False)
		self.controllers: List[Controller] = []
		self.env = env
		#self._indexes = IndexGetter(self.env.model)(subtree_type='anything', check_constraints=False) # get all the actuable dofs, even if constrained

		self.gears = np.ones(self.env.model.nv) # NOTE: consider the gear of unactuated joints as 1
		self.gears[self._indexes['dof_ids']] = self.env.model.actuator_gear[self.env.mimo_actuators, 0]

		#self.ranges = self.env.model.actuator_ctrlrange[self._indexes['actuator_ids']]

	def add_controller(self, subtree_type, eef: Optional[EEFPoint]=None, fields=None, noise_var:float=0, noise_lambda=1.0, controller_kwargs: Dict = {}):

		assert (eef is not None and fields is not None) or noise_var > 0, "Expected either a frame and fields or a positive noise variance."

		if eef is None or fields is None:
			CType = NoiseController
			eef = None
		else:
			eef.add_fields(fields)
			
			CType = NoisyIKController if noise_var > 0 else IKController

		controller = CType(env=self.env, subtree_type=subtree_type, eef=eef, noise_var=noise_var, noise_lambda=noise_lambda)
		self.controllers.append(controller)

	def add_joint_controller(self, target_posture: Dict[str, float], control_params: Dict = {}):
		controller = ConstraintJointController(self.env, target_posture=target_posture, control_params=control_params)
		self.controllers.append(controller)

	def _step(self, qact = None):
		"""
		Step all the controllers and sum their outputs.

		NOTE: by passing the desired torque generated by the previous controller to the next one, 
		we take into consideration the previous contributions for the generation of the current one,
		resulting in better coordination (otherwise each controller would be blind to what the others
		did in the meantime, effectively lagging behind). 
		"""
		
		#qact = self.env.data.qfrc_bias / self.gears
		qact = qact if qact else np.zeros_like(self.env.data.qfrc_bias)

		ctrl = np.zeros((self.env.model.nu), dtype=np.float64)

		for i, cntrlr in enumerate(self.controllers):
			newctrl = cntrlr.step(qact) # NOTE: already clipped. Good?

			ctrl += newctrl

			qact[self._indexes['dof_ids']] = self._clip_ctrl(ctrl)

		return ctrl

	@cached_property
	def active_joints(self):
		"""Return the DoFs controlled by the individual controllers"""

		tot_jgroup: JointGroup = {
			'joint_names': np.array([], dtype=np.int32),
			'joint_ids': np.array([], dtype=np.int32),
			'actuator_names': np.array([], dtype=np.int32),
			'actuator_ids': np.array([], dtype=np.int32),
			'dof_ids': np.array([], dtype=np.int32),
			'q_ids': np.array([], dtype=np.int32),
		}

		for cntrlr in self.controllers:
			jgroup = cntrlr._indexes


			tot_jgroup['joint_names'], idxs = np.unique(np.concatenate((tot_jgroup['joint_names'], jgroup['joint_names'])), return_index=True)

			for key, value in jgroup.items():

				if key == "joint_names": continue
				
				unique_values, indices = np.unique(np.concatenate((tot_jgroup[key], value)), return_index=True)
				tot_jgroup[key] = np.concatenate((tot_jgroup[key], value))[idxs]

		return tot_jgroup
	
class SmoothMultiController(MultiController):
	"""Smooth the control signal with a low-pass filter."""

	def __init__(self, env: me.MIMoEnv, alpha: float = 0.5):
		super().__init__(env)
		self.alpha = alpha
		self.prev_ctrl = np.zeros((self.env.model.nu), dtype=np.float64)

	def _step(self, qact = None):
		ctrl = super()._step(qact)
		ctrl = self.alpha * ctrl + (1 - self.alpha) * self.prev_ctrl
		self.prev_ctrl = ctrl
		return ctrl