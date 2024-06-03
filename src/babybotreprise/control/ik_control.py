import numpy as np

import mimoEnv.envs.mimo_env as me
from babybotreprise.control.eef_point import EEFPoint
from babybotreprise.control.utils import IndexGetter


class IKController:

	def __init__(self, env: me.MIMoEnv, eef: EEFPoint, subtree_type: str):
		
		self.data = env.data
		self.model = env.model
		self.eef = eef

		self.actuators = env.mimo_actuators


		self.subtree_type = subtree_type
		self._indexes = IndexGetter(self.model)(self.subtree_type)

		self.err = np.empty((0))
		self.task_jac = np.empty((0))
		

		self.UA = np.eye(self.model.nv)
		self.UA[self._indexes['dof_ids'],self._indexes['dof_ids']] = 0


	def step(self):	
		# 1. compute underactuation
		# 2. compute jacobian of total fields
		# 3. exhaust dofs

		y = np.zeros((self.model.nv), dtype=np.float64) # control signal

		Q = np.eye(self.model.nv)

		## ---- Underactuation ---- ##
		y, Q = self.underactuation()

		## ---- Field effects ---- ##
		y, Q = self.field_effects(y, Q)

		## ---- Exhaust dofs ---- ##
		# skip


		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		return ctrl

		
	def underactuation(self):

		xdot = self.data.qvel

		y = self.UA @ self.UA @ xdot

		Q = np.eye(self.model.nv) - self.UA

		return y, Q
	
	def field_effects(self, y, Q):
		xdot = self.eef.compute_effect()  # get velocity in SE(3) space
		J = self.eef.point.jac

		y = y + Q @ np.linalg.pinv(J @ Q) @ (xdot - J @ y)
		Q = Q @ (np.eye(self.model.nv) - np.linalg.pinv(J @ Q) @ (J @ Q))

		return y, Q

	def exhaust_dofs(self, y,  Q):
		J = np.eye(self.model.nv)

		y = y - Q @ np.linalg.pinv(Q) @ y

		return y, Q
