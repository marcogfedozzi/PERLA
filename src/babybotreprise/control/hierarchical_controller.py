""" Hierarchical controller for the babybot.

Coordinates multiple hierarchical operational-space goals using nullspace control.
See https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/

"""

import numpy as np
import mujoco

import mimoEnv.envs.mimo_env as me

from babybotreprise.control.controller import PoseController, PostureController

class HierarchicalController:
	"""Hierarchical controller for the babybot.

	Controls multiple operational-space goals using nullspace control.
	"""

	def __init__(self, env: me.MIMoEnv, controllers=[], weights=None, **kwargs):
		"""
		NOTE: the order of the controllers is important, as the first one has the highest priority.
		"""

		self.model = env.model
		self.data = env.data

		self.M = np.zeros((self.model.nv, self.model.nv))

		self.controllers = []
		self.weights = []

		if weights is None:
			weights = np.ones(len(controllers))
		else:
			assert len(controllers) == len(weights), "Invalid number of weights"
		
		self._indexes = None

		for c, w in zip(controllers, weights):
			self.add_controller(c, w)

		self._update_indexes()
	
	def _update_indexes(self):
		self._indexes = {
			'joints_names': np.array([]),
			'joint_ids': np.array([]),
			'actuator_names': np.array([]),
			'actuator_ids': np.array([]),
			'dof_ids': np.array([]),
			'q_ids': np.array([]),
		}

		for c in self.controllers:
			indexes = c._indexes
			for key in indexes:
				self._indexes[key] = np.concatenate((self._indexes[key], indexes[key]))
		
		return

	def add_controller(self, controller: PoseController | PostureController, weight=1.0):
		"""Add a controller to the hierarchy."""
		assert isinstance(controller, PoseController) or isinstance(controller, PostureController), f"Invalid controller type: {type(controller)}"

		self.controllers.append(controller)
		self.weights.append(weight)

		self._update_indexes()

	def update_priority(self, old_index, new_index):
		"""Update the priority of a controller."""
		self.controllers.insert(new_index, self.controllers.pop(old_index))
		self.weights.insert(new_index, self.weights.pop(old_index))
	
	def swap_priority(self, index1, index2):
		"""Swap the priority of two controllers."""
		self.controllers[index1], self.controllers[index2] = self.controllers[index2], self.controllers[index1]
		self.weights[index1], self.weights[index2] = self.weights[index2], self.weights[index1]
	
	def remove_controller(self, index):
		"""Remove a controller from the hierarchy."""
		self.controllers.pop(index)
		self.weights.pop(index)

		self._update_indexes()

	def get_nullspaces(self):
		"""
		Compute the nullspace of the controller.
		
		Q_0 = I
		Q__i = Q_{i-1} * (I - (J_i^T Q_{i-1})*(J_i^T Q_{i-1})^(T+))


		See: https://www.roboticsproceedings.org/rss07/p31.pdf, 
			[1] Khatib, Oussama. "A unified approach for motion and force control of robot manipulators: 
			The operational space formulation." IEEE Journal on Robotics and Automation 3.1 (1987): 43-53.
			[2] Mistry, Michael, and Ludovic Righetti. "Operational space control of constrained and 
			underactuated systems." (2012).
		"""

		Q = [np.eye(self.model.nu),]

		# update mass matrix in configurational space
		mujoco.mj_fullM(self.model, self.M, self.data.qM)
		
		if abs(np.linalg.det(self.M)) >= 1e-6:
			M_inv = np.linalg.inv(self.M)
		else:
			M_inv = np.linalg.pinv(self.M, rcond=1e-6)

		for i, controller in enumerate(self.controllers[1:], start=1):
			J = controller.get_task_jacobian()

			controller.set_mass_matrix(self.M)
			M_x = controller.get_task_mass_matrix()

			J_space = J.T @ Q[i-1]

			Q_i = Q[i-1] @ (np.eye(self.model.nu) - J_space @ self._crux(J_space, M_x, M_inv))
			Q.append(Q_i)

		return Q
	
	@classmethod
	def _crux(cls, J, M_x, M_inv):
		"""
		Return J^(T+) := M_x @ J @ M^(-1), "dynamically consistent generalized inverse"
		- J is the Jacobian of the end-effector (or, generally, task jacobian)
		- M_x is the mass matrix of the end-effector (or, generally, mass matrix in task space)
		- M is the mass matrix of the robot in the configuration space
		"""

		print(f"{M_x.shape=}")
		print(f"{J.shape=}")
		print(f"{M_inv.shape=}")

		return M_x @ J @ M_inv

	def step(self):
		"""Step all controllers."""
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal
		Q = self.get_nullspaces()

		for controller, Q_i in zip(self.controllers, Q):
			controller.update()
			ctrl += Q_i @ controller.step(external_call=True)

		return ctrl