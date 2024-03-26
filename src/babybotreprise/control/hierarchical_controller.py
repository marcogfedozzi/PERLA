""" Hierarchical controller for the babybot.

Coordinates multiple hierarchical operational-space goals using nullspace control.
See https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/

"""

import numpy as np
import mujoco

import mimoEnv.envs.mimo_env as me

from babybotreprise.control.controller import PoseController, PostureController, MetaController

class HierarchicalController(MetaController):
	"""Hierarchical controller for the babybot.

	Controls multiple operational-space goals using nullspace control.
	"""

	def __init__(self, env: me.MIMoEnv, controllers=[], weights=None, gravity_compensation=False, **kwargs):
		"""
		NOTE: the order of the controllers is important, as the first one has the highest priority.
		"""

		super().__init__(env, gravity_compensation, **kwargs)

		self.M = np.zeros((self.model.nv, self.model.nv))

		self.controllers = []
		self.weights = []

		if weights is None:
			weights = np.ones(len(controllers))
		else:
			assert len(controllers) == len(weights), "Invalid number of weights"

		self._indexes = None
		self.ctrl_gates = []

		for c, w in zip(controllers, weights):
			self.add_controller(c, w)

		self._update_indexes()
		self._update_gates()
	
	def _update_indexes(self):
		self._indexes = {
			'joints_names': np.array([], dtype=np.int64),
			'joint_ids': np.array([], dtype=np.int64),
			'actuator_names': np.array([], dtype=np.int64),
			'actuator_ids': np.array([], dtype=np.int64),
			'dof_ids': np.array([], dtype=np.int64),
			'q_ids': np.array([], dtype=np.int64),
		}

		for c in self.controllers:
			indexes = c._indexes
			for key in indexes:
				self._indexes[key] = np.concatenate((self._indexes[key], indexes[key]))

	def _update_gates(self):
		"""Update the control gates.

		G will be used to 'gate' the control signal for each controller, so that only the joints specified
		in its constructor are controlled by the it."""

		self.ctrl_gates = []

		for c in self.controllers:
			indexes = c._indexes
			G = np.zeros((self.model.nv, self.model.nv))

			G[indexes['dof_ids'], indexes['dof_ids']] = np.ones(len(indexes['dof_ids']))
			self.ctrl_gates.append(G)

	def add_controller(self, controller: PoseController | PostureController, weight=1.0):
		"""Add a controller to the hierarchy."""
		assert isinstance(controller, PoseController) or isinstance(controller, PostureController), f"Invalid controller type: {type(controller)}"

		controller.gravity_compensation = False # disable gravity compensation for all controllers to avoid multiple compensations
		self.controllers.append(controller)
		self.weights.append(weight)

		self._update_indexes()
		self._update_gates()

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
		self._update_gates()
	
	@classmethod
	def _crux(cls, J, M_x, M_inv):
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

	def step(self):
		"""Step all controllers."""
		full_ctrl = np.zeros((self.model.nv), dtype=np.float64) # control signal

		Q_prev = np.eye(self.model.nv)
		Q_curr = None

		mujoco.mj_fullM(self.model, self.M, self.data.qM)
		
		if abs(np.linalg.det(self.M)) >= 1e-6:
			M_inv = np.linalg.inv(self.M)
		else:
			M_inv = np.linalg.pinv(self.M, rcond=1e-6)

		for i, controller in enumerate(self.controllers):
			#print(f"--- Controller ---")
			#print(controller)

			controller.update()

			J = controller.get_task_jacobian()

			controller.set_mass_matrix(self.M)
			M_x = controller.get_task_mass_matrix()

			J_space = (J @ Q_prev)

			Q_curr = Q_prev @ (np.eye(self.model.nv) - J_space.T @ self._crux(J_space, M_x, M_inv))

			xdd = controller.get_error()
			#print(f"{full_ctrl.shape=}")
			#print(f"{J_space.shape=}")
			#print(f"{M_x.shape=}")
			#print(f"{xdd.shape=}")
			#print(f"{J.shape=}")
			#print(f"{Q_prev.shape=}")

			# full_ctrl = full_ctrl + Q_prev @ J_space.T @ M_x @ (xdd - J @ full_ctrl) @ self.ctrl_gates[i] * self.weights[i] # this contains uncontrolled joints too
			
			print(f"{controller}: {J @ full_ctrl}")
			full_ctrl = full_ctrl + Q_prev @ J_space.T @ M_x @ (xdd - J @ full_ctrl) * self.weights[i] # this contains uncontrolled joints too

			# ERROR: have to conder independently each DOFs, being them the end effector ones or the joints
			# HOWTO: [matrix version] -> xdd has dimension equal to total number of DOFs to be controlled by each controller
			# 		 aka, n_actuated_joints + n_end_effector_dofs if Hand + Postur controllers
			# 		 J now has the same dimension, stacking everything together
			# 		 this is for sure elegant, but probably will get very heavy very soon, as we are dealing with large matrices
			# 		 the good news is that we are NOT inverting J, so we are avoiding the heaviest computation of them all!
			# 		 [vector verion] -> we keep track of the DOFs that are controlled by each controller, and only compute
			# 		 Q_prev for the controllers that share the DOFs (note that they might not be contiguous
			# 		 in the controllers list)


			#print(f"######+######")
			#for j in range(self.model.nu):
			#	jnt_id = self.model.actuator(j).trnid[0]
			#	dof = self.model.joint(jnt_id).dofadr
			#	print(f"{self.model.joint(jnt_id).name}: {xdd[dof]} | {full_ctrl[dof]}")
			#print(f"######-######")
			
			Q_prev = Q_curr
		# NOTE: to properly deal with underactuation I should create a higher priority task that forces those joints'
		# values to their feedback value, so that it's kept into account by lower priority tasks
			
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = full_ctrl[self._indexes['dof_ids']] # control signal

		# print("===============")
		# print(ctrl)
		ctrl = self._compensate_gravity(ctrl)
		#@ print("---------------")
		#@ print(ctrl)
		#@ print(f"{self.data.qfrc_bias[self.actuators]=}")
		#@ print("===============")
		
		return ctrl