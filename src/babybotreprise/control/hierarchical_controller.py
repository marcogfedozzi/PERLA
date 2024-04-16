""" Hierarchical controller for the babybot.

Coordinates multiple hierarchical operational-space goals using nullspace control.
See https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/

"""

import numpy as np
import scipy as sp
import mujoco

import mimoEnv.envs.mimo_env as me

from babybotreprise.control.controller import Controller, PoseController, PostureController, MetaController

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

		self.Q_init = np.eye(self.model.nv)

		for c, w in zip(controllers, weights):
			self.add_controller(c, w)

		# self._update_indexes()
		# self._update_gates()
	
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
		
		for key in self._indexes:
			# NOTE: workaround to remove duplicates and keep the order
			idx, idxidx = np.unique(self._indexes[key], return_index=True)
			self._indexes[key] = idx[np.argsort(idxidx)]
		
		# Reset Q_init so that only the controlled joints are considered in the initial space
		self.Q_init = np.zeros((self.model.nv, self.model.nv))
		self.Q_init[self._indexes['dof_ids'], self._indexes['dof_ids']] = 1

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

	def add_controller(self, controller: Controller, weight=1.0):
		"""Add a controller to the hierarchy."""
		assert isinstance(controller, Controller), f"Invalid controller type: {type(controller)}"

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
		return (M_x @ J @ M_inv).T
	
	def _manual_gravity_computation(self):
		"""Compute manually the torque on each joint due to gravity."""

		# TODO: cache these

		grav = self.model.opt.gravity # [3,]
		total_mass = mujoco.mj_getTotalmass(self.model)
		Jac = np.empty((3, self.model.nv), dtype=np.float64)
		mujoco.mj_jacSubtreeCom(self.model, self.data, Jac, 0) #  body id = 0: root body

		return total_mass * grav @ Jac
	
	def _get_gravity_compensator(self, gravity_compensation):
		
		def _compensate_gravity(ctrl, Js_cruxT, Ms_x, Js):

			g = self._manual_gravity_computation() # see https://github.com/google-deepmind/mujoco/issues/1290 and https://github.com/google-deepmind/mujoco/issues/1393
			b = self.data.qfrc_bias - g # maually remove the gravity bias


			### Time Skip ###
   			# To compute the time derivative of the Jacobian we take a small step forward in time, 
	  		# compute the finite differences of the Jacobian, divide by the time step, and then revert the step. 
			h = 1e-8
			# integrate the posture over time step h
			# update the pose, then retrieve the updated jacobians
	
			qpos_old = self.data.qpos.copy()

			mujoco.mj_integratePos(self.model, self.data.qpos, self.data.qvel, h) # integrate qpos in place
			mujoco.mj_kinematics(self.model, self.data) # update kinematics
			mujoco.mj_comPos(self.model, self.data) # update kinematics

			# since now the model has been updated, we can retrieve the updated jacobians

			for i, controller in enumerate(self.controllers):
				controller.update()
				J = controller.get_task_jacobian()
				Js_next.append(J)

			Js_next = np.concatenate(Js_next, axis=0)
			

			Js_dot = (Js_next - Js) / h 

			self.data.qpos = qpos_old # restore the original qpos

			mu = (Js_cruxT @ b - Ms_x @ Js_dot @ self.data.qvel).squeeze()
			p = Js_cruxT @ g

			return ctrl + (mu + p)/ self.model.actuator_gear[self._indexes['dof_ids'], 0] 
		
		def _no_compensate_gravity(ctrl, *args, **kwargs):
			return ctrl
		
		return _compensate_gravity if gravity_compensation else _no_compensate_gravity

	def step(self):
		"""Step all controllers."""
		Tau = np.zeros((self.model.nv), dtype=np.float64) # control signal

		N_prev = np.eye(self.model.nv)

		mujoco.mj_fullM(self.model, self.M, self.data.qM)
		
		if abs(np.linalg.det(self.M)) >= 1e-6:
			M_inv = np.linalg.inv(self.M)
		else:
			M_inv = np.linalg.pinv(self.M, rcond=1e-6)

		#print("===============")
  
		# g = self._manual_gravity_computation() # see https://github.com/google-deepmind/mujoco/issues/1290 and https://github.com/google-deepmind/mujoco/issues/1393
		# b = self.data.qfrc_bias - g # maually remove the gravity bias
		

		# Pre- small timeskip update
  
		Js = []
		Js_next = []
		Js_cruxT = []
		Js_space = []
		Us = []
		Ns = []
		Ms_x = []
		thetas_dot = []

		mujoco.mj_kinematics(self.model, self.data) # update kinematics
		mujoco.mj_comPos(self.model, self.data) # update kinematics

		for i, controller in enumerate(self.controllers):

			controller.update()
			J = controller.get_task_jacobian()
			Js.append(J)

			controller.set_mass_matrix(self.M)
			M_x = controller.get_task_mass_matrix()
			Ms_x.append(M_x)

			theta_dot = controller.get_error()
			thetas_dot.append(theta_dot)


			J_crux = self._crux(J, M_x, M_inv)
			Js_cruxT.append(J_crux.T)

			if i == 0:
				U = np.eye(J.shape[0])
			else:
				U, S, V = np.linalg.svd(J @ N_prev, full_matrices=True)
			Us.append(U)
			Ns.append(N_prev)


			#print(f"Controller {i}")
			#print(f'{Q_prev=}')
			#print(f'{xdd=}')
			#print(f'{full_ctrl=}')
   
			J_space = U.T @ J @ N_prev
			Js_space.append(J_space)

			N_prev = N_prev * (np.eye(self.model.nv) - self._crux(J_space, M_x, M_inv) @ J_space)

		Js = np.concatenate(Js, axis=0)
		Js_cruxT = np.concatenate(Js_cruxT, axis=0)
		Js_space = np.concatenate(Js_space, axis=0)

		
		#Ms_x = np.concatenate(Ms_x, axis=0)
		Ms_x = sp.linalg.block_diag(*Ms_x)

		thetas_dot = np.concatenate(thetas_dot, axis=0)
		#Us = np.concatenate(Us, axis=0)
		Us = sp.linalg.block_diag(*Us)
		Ns = np.concatenate(Ns, axis=0)


		# NOTE: from here onward I only have vector operations
		
		"""
		print(f"Js_crux shape: {Js_cruxT.shape}")
		print(f"b shape: {b.shape}")
		print(f"Ms_x shape: {Ms_x.shape}")
		print(f"Js_dot shape: {Js_dot.shape}")
		print(f"self.data.qvel shape: {self.data.qvel.shape}")
		"""
		
		# mu = (Js_cruxT @ b - Ms_x @ Js_dot @ self.data.qvel).squeeze()
		# p = Js_cruxT @ g

		# F_des = I @ thetas_dot, I = np.eye()
		F_des = thetas_dot # desired force in operational space
		F = Ms_x @ F_des # + mu + p

		F = self._compensate_gravity(F, Js_cruxT, Ms_x, Js)

		#F = mu + p

		F_space = Us.T @ F
		
		"""
		print("#################")
		print(f"{F_space.shape=}")
		print(f"{F_des.shape=}")
		print(f"{Js_space.shape=}")
		print(f"{Js_dot.shape=}")
		print(f"{Ms_x.shape=}")
		print(f"{b.shape=}")
		print(f"{g.shape=}")
		print(f"{mu.shape=}")
		print(f"{p.shape=}")

		#print(f"{F_space=} ")
		#print(f"{Js_space=} ")
		#print(f"{Ms_x=} ")
		print(f"{mu=}")
		print(f"{p=}")
		print(f"{g=}")
		"""
		"""
		print(f"{Us=} ")
		print(f"{F_des=} ")
		print(f"{Js_dot=} ")
		print(f"{F=} ")
		print(f"{b=} ")
		print(f"{g=} ")
		print(f"{mu=} ")
		print(f"{p=} ")
		print("#################")
		"""
		

		Tau = Js_space.T @ F_space 



		#print("===============")

		# print(f"GEARS: ", self.model.actuator_gear[self._indexes['actuator_ids'], 0])
		# NOTE: to properly deal with underactuation I should create a higher priority task that forces those joints'
		# values to their feedback value, so that it's kept into account by lower priority tasks
			
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = Tau[self._indexes['dof_ids']] # control signal

		# print("===============")
		# print(ctrl)
  
		# NOTE: gravity compensation is included in he dynamic system computation above
		#ctrl = self._compensate_gravity(ctrl)
		

		#ctrl[self._indexes['actuator_ids']] = (b+g)[self._indexes['dof_ids']]
		
		"""
		print("###############")
		for idx, name in zip(self._indexes['actuator_ids'],self._indexes['actuator_names']):
			print(f"[{idx}]({name}): {ctrl[idx]}")
		print("###############")
		"""

		#ctrl[13] = 0.0
		#ctrl[21] = 0.0


		#@ print("---------------")
		#@ print(ctrl)
		#@ print(f"{self.data.qfrc_bias[self.actuators]=}")
		#@ print("===============")
		
		return ctrl