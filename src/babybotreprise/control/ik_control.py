import numpy as np

import mujoco
import mimoEnv.envs.mimo_env as me
from babybotreprise.control.eef_point import EEFPoint
from babybotreprise.control.utils import IndexGetter

from typing import Dict


def crux(J, M_x, M_inv):
	"""
	Q_0 = I
	Q__i = Q_{i-1} * (I - (J_i^T Q_{i-1})*(J_i^T Q_{i-1})^(T+))


	See: https://www.roboticsproceedings.org/rss07/p31.pdf, 
		[1] Khatib, Oussama. "A unified approach for motion and force control of robot manipulators: 
		The operational space formulation." IEEE Journal on Robotics and Automation 3.1 (1987): 43-53.
		[2] Mistry, Michael, and Ludovic Righetti. "Operational space control of constrained and 
		underactuated systems." (2012).

	Return J^(T+) := M_x @ J @ M^(-1), "dynamically consistent generalized inverse"
	- J is the Jacobian of the end-effector (or, generally, task jacobian)
	- M_x is the mass matrix of the end-effector (or, generally, mass matrix in task space)
	- M is the mass matrix of the robot in the configuration space
	"""
	return M_x @ J @ M_inv

dynamically_consistent_generalized_inverse = crux


class IKController:

	def __init__(self, env: me.MIMoEnv, eef: EEFPoint, subtree_type: str, *args, **kwargs):
		
		self.data = env.data
		self.model = env.model
		self.eef = eef

		self.actuators = env.mimo_actuators


		self.subtree_type = subtree_type
		self._indexes = IndexGetter(self.model)(subtree_type=self.subtree_type)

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


	def step(self, qact = None):	
		# 1. compute underactuation
		# 2. compute jacobian of total fields
		# 3. exhaust dofs

		y = np.zeros((self.model.nv), dtype=np.float64) # control signal

		Q = np.eye(self.model.nv)

		## ---- Dynamic Inertia Matrices ---- ##
		mujoco.mj_fullM(self.model, self.M, self.data.qM)
		
		self._set_M_inv()
		self._set_Mx(self.eef.point.jac)

		## ---- Underactuation ---- ##
		qact = self.data.qfrc_bias / self.gears if qact is None else qact

		y, Q = self.underactuation(qact)
		#print(f"DEBUG: Applied forces {qact}")
		#print(f"DEBUG: Underactuation {self.UA.diagonal()}")
		#print(f"DEBUG: Underactuation {y=} {Q.diagonal()=}")

		## ---- Field effects ---- ##
		y, Q = self.field_effects(y, Q)
		#print(f"DEBUG: Field Effect {y=} {Q.diagonal()=}")

		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		return ctrl

		
	def underactuation(self, qfrc):
		"""Add uncontrolled velocities to output velocity vector."""

		y = self.UA @ qfrc

		Q = np.eye(self.model.nv) - self.UA

		return y, Q
	
	def field_effects(self, y, Q):
		xdot = self.eef.compute_effect(self.data.qvel)  # get velocity in SE(3) space
		J = self.eef.point.jac
		#print(f"DEBUG: {xdot=}")
		#print(f"DEBUG: {(J @ y)=}")

		J_s = J @ Q.T

		#y = y + Q @ (J @ Q).T @ (xdot - J @ y)
		y = y + Q @ J_s.T @ self.Mx @ (xdot - J @ self.M_inv @ y)
		Q = Q @ (np.eye(self.model.nv) - J_s.T @ crux(J_s, self.Mx, self.M_inv))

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



class NoisyIKController(IKController):

	def __init__(self, env: me.MIMoEnv, eef: EEFPoint, subtree_type: str, noise_var: float, *args, **kwargs):
		super().__init__(env, eef, subtree_type)
		self.nv = noise_var

		#ranges = self.model.jnt_range[self._indexes['joint_ids']]
		ranges = self.model.actuator_ctrlrange[self._indexes['actuator_ids']]
		self.stds = (ranges[:,1] - ranges[:,0]) / 6 # assume gaussian with limits = 3*std
		self.mus = (ranges[:,1] + ranges[:,0]) / 2

	def step(self, qact = None):
		ctrl = super().step(qact)
		#print("C ", ctrl)
		noise = self.nv * self.stds * np.random.randn(len(self._indexes['actuator_ids'])) + self.mus
		#print("N ", noise)
		ctrl[self._indexes['actuator_ids']] += noise
		return ctrl
	
class MultiController:
	
	def __init__(self, env: me.MIMoEnv):
		self.controllers = []
		self.env = env
		self._indexes = IndexGetter(self.env.model)(subtree_type='anything', check_constraints=False) # get all the actuable dofs, even if constrained

		self.gears = np.ones(self.env.model.nv) # NOTE: consider the gear of unactuated joints as 1
		self.gears[self._indexes['dof_ids']] = self.env.model.actuator_gear[self.env.mimo_actuators, 0]

		self.ranges = self.env.model.actuator_ctrlrange[self._indexes['actuator_ids']]

	def add_controller(self, frame, subtree_type, fields, controller_kwargs: Dict = {}):
		eef = EEFPoint(frame)
		eef.add_fields(fields)
		
		CType = NoisyIKController if controller_kwargs.get('noise_var', 0) > 0 else IKController

		controller = CType(self.env, eef, subtree_type, **controller_kwargs)
		self.controllers.append(controller)

	def step(self):
		"""
		Step all the controllers and sum their outputs.

		NOTE: by passing the desired qvel generated by the previous controller to the next one, 
		we take into consideration the previous contributions for the generation of the current one,
		resulting in better coordination (otherwise each controller would be blind to what the others
		did in the meantime, effectively lagging behind). 
		"""
		
		#qact = self.env.data.qfrc_bias / self.gears
		qact = np.zeros_like(self.env.data.qfrc_bias)

		ctrl = np.zeros((self.env.model.nu), dtype=np.float64)

		for i, cntrlr in enumerate(self.controllers):
			newctrl = cntrlr.step(qact)

			ctrl += newctrl

			qact[self._indexes['dof_ids']] = np.clip(ctrl[self._indexes['actuator_ids']], self.ranges[:,0], self.ranges[:,1])

		return ctrl