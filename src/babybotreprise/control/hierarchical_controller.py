""" Hierarchical controller for the babybot.

Coordinates multiple hierarchical operational-space goals using nullspace control.
See https://studywolf.wordpress.com/2013/09/17/robot-control-5-controlling-in-the-null-space/

"""

import numpy as np
import scipy as sp
import mujoco

from numpy.typing import NDArray

import mimoEnv.envs.mimo_env as me

from babybotreprise.control.controller import Controller, PoseController, PostureController, MetaController

class TaskPriorityController(MetaController):
	"""Hierarchical controller for the babybot.

	Controls multiple operational-space goals using nullspace control.
	"""

	def __init__(self, env: me.MIMoEnv, controllers=[], weights=None, **kwargs):
		"""
		NOTE: the order of the controllers is important, as the first one has the highest priority.
		"""

		super().__init__(env, **kwargs)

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
	
	
	def step(self):
		"""Step all controllers."""
		y = np.zeros((self.model.nv), dtype=np.float64) # control signal

		Q_prev = np.eye(self.model.nv)


		# Pre- small timeskip update

		#print("################")

		for i, controller in enumerate(self.controllers):

			controller: Controller # DEF

			controller.update()
			xdot = controller.err # xdot, target velocity in task space
			J = controller.task_jac

			
			#print(f"Controller {i}")
			#print(f'{Q_prev=}')
			#print(f'{xdd=}')
			#print(f'{full_ctrl=}')

			y = y + Q_prev @ np.linalg.pinv(J @ Q_prev) @ (xdot- J @ y)
		
			Q_prev = Q_prev @ (np.eye(self.model.nv) - np.linalg.pinv(J @ Q_prev) @ (J @ Q_prev)) # nullspace projection matrix

		#print("################")

		# NOTE: to properly deal with underactuation I should create a higher priority task that forces those joints'
		# values to their feedback value, so that it's kept into account by lower priority tasks
			
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		
		return ctrl
	
class ActivationTaskPriorityController(TaskPriorityController):

	def __init__(self, env: me.MIMoEnv, controllers=[], weights=None, minimum_activation=1e-6, **kwargs):
		super().__init__(env, controllers, weights, **kwargs)
		self.minimum_activation = minimum_activation

	
	def step(self):
		"""Step all controllers."""
		y = np.zeros((self.model.nv), dtype=np.float64) # control signal

		Q_prev = np.eye(self.model.nv)

		# Pre- small timeskip update

		#print("################")

		for i, controller in enumerate(self.controllers):

			controller: Controller # DEF

			controller.update()
			xdot 	= controller.err # xdot, target velocity in task space
			J 		= controller.task_jac
			A 		= controller.A

			
			if np.trace(A) < self.minimum_activation:
				continue

			"""
			print(f"========================= Controller {i} =========================")
			print(f'{xdot=}')

			print(f"{J.T @ J=}")
			
			"""
			# print("///////////////////// JQpinv1 /////////////////////")
			JQpinv1 = self._priority_pseudo_inverse(J @ Q_prev, A, Q_prev)

			# print("///////////////////// JQpinv2 /////////////////////")
			JQpinv2 = self._priority_pseudo_inverse(J @ Q_prev, A, np.eye(self.model.nv))

			#print(f"Controller {i}")
			#print(f'{Q_prev=}')
			#print(f'{xdd=}')
			#print(f'{full_ctrl=}')


			W = J @ Q_prev @ JQpinv1

			T = np.eye(self.model.nv) - Q_prev @ JQpinv2 @ W @ J

			y = T @ y + Q_prev @ JQpinv2 @ W @ xdot
			

			if False: #i == 1 or i == 0: 
				"""_
				qtmp = Q_prev.copy()

				_qtmp[_qtmp<1e-8] = 0.0
				print(_qtmp)
				"""
				_y = y.copy()

				_y[_y<1e-4] = 0.0
				print(f"{_y=}")
				#print(f"{(Q_prev @ JQpinv2 @ W @ J)=}")
				print("-------------------------------------------------------------")
				#print(f"{Q_prev @ JQpinv2 @ W @ xdot=}")
				#print(f"{JQpinv1=}")

				# WARN: JQPinv2 is TOO small (1e-28 rouhgly) and it's causing the control signal to be too small. Why?
				# JQpinv1 is also very small... there might be an issue with the pseudo-inverse computation


			Q_prev = Q_prev @ (np.eye(self.model.nv) - JQpinv2 @ J @ Q_prev) # nullspace projection matrix
			


		# NOTE: to properly deal with underactuation I should create a higher priority task that forces those joints'
		# values to their feedback value, so that it's kept into account by lower priority tasks
		
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		# print("################")
	
		return ctrl

	
	@classmethod
	def _priority_pseudo_inverse(cls, X:NDArray, A: NDArray, Q: NDArray, eta=10, lamb=1e-4, threshold=1e-2):
		"""Taken from 
		Simetti, Enrico, and Giuseppe Casalino. "A novel practical technique to integrate inequality control 
		objectives and task transitions in priority based control." Journal of Intelligent & Robotic Systems 
		84 (2016): 877-902.
		"""

		m, n = X.shape

		# Task oriented regularization
		Rtor = X.T @ (np.eye(m) - A) @ A @ X

		# control directions regularization
		Rctrl = eta * (np.eye(n) - Q).T @ (np.eye(n) - Q)

		XXpinv, p = cls._reg_pseudo_inverse(X.T @ A.T @ A @ X + Rtor + Rctrl, lamb, threshold)
		# XXpinv has some values that are very small, but others that instead seem reasonable

		Xpinv = XXpinv @ X.T @ A.T @ A

		"""
		print(f"{XXpinv=}")
		print(f"{Xpinv=}")
		"""

		return Xpinv
	
	@classmethod
	def _reg_pseudo_inverse(cls, X: NDArray, lamb, threshold, clamp=1e-8):
		U, S, Vh = np.linalg.svd(X)

		V = Vh.T
		Sinv = np.zeros((V.shape[-1], U.shape[-2]))

		p = cls._decreasing_cosine_func(0, threshold, 0, lamb, S)

		diag = S / (S**2 + p)
		diag[diag < clamp] = 0
		Sinv[np.diag_indices(S.shape[0])] = diag

		Xinv = V @ Sinv @ U.T

		"""
		print("------ Reg Pinv ------")

		print(f"{V=}")
		print(f"{Sinv.diagonal()=}")
		print(f"{U=}")
		print("----- /Reg Pinv/ -----")
		"""

		return Xinv, p
	
	@classmethod
	def _decreasing_cosine_func(cls, xmin, xmax, ymin, ymax, x: NDArray):
		"""
		Function to generate the regularizing terms to be used to copute the Singular Value Oriented
		regularization.

		From Simetti notes:
		https://unigeit-my.sharepoint.com/:u:/r/personal/s5083365_studenti_unige_it/Documents/CooperativeRobotics/Assignment/cooperative_robotics/simulation_scripts/DecreasingBellShapedFunction.m?csf=1&web=1&e=HBweKl
		
		https://unigeit-my.sharepoint.com/personal/s5083365_studenti_unige_it/_layouts/15/onedrive.aspx?sw=auth&id=%2Fpersonal%2Fs5083365%5Fstudenti%5Funige%5Fit%2FDocuments%2FCooperativeRobotics%2FAssignment%2Fcooperative%5Frobotics%2Fsimulation%5Fscripts%2FDecreasingBellShapedFunction%2Em&parent=%2Fpersonal%2Fs5083365%5Fstudenti%5Funige%5Fit%2FDocuments%2FCooperativeRobotics%2FAssignment%2Fcooperative%5Frobotics%2Fsimulation%5Fscripts
		
		the function is clamped between ymin and ymax, with a cosing transition 
		"""

		gamma = np.zeros_like(x)

		_th = (x-xmin) / (xmax-xmin) * np.pi
		gamma = ymin + (ymax - ymin) * (1 + np.cos(_th)) / 2
		
		gamma[x < xmin] = ymax
		gamma[x > xmax] = ymin

		return gamma

	"""
	@classmethod
	def  _SVO(cls, X: NDArray, threshold, lamb):
		
		U, S, Vh = np.linalg.svd(X)
		V = Vh.T

		gamma = cls._decreasing_cosine_func(0, threshold, 0, lamb, S)

		# P the diagonal elements of P are (sig[i] / (sig[i]^2 + gamma[i]))
		# where sig[i] is the i-th diagonal value of S (eigenvalue of X)
  
		P = S / (np.power(S, 2) + gamma)

		#print(f"{S=}\n{gamma=}\n{P=}")

		return V, P, U
	"""

		
#	@classmethod
#	def _VPV(cls, A: NDArray, lamb: float, threshold: float):
#		"""See
#		Nakamura, Yoshihiko, and Hideo Hanafusa. "Inverse kinematic solutions with singularity robustness 
#		for robot manipulator control." (1986): 163-171.
#		"""
#
#		U, S, V = np.linalg.svd(A, full_matrices=True)
#		#S_shape = [U.shape[0], V.shape[0]]
#
#		S_inv = np.zeros_like(V)
#
#		# TODO: improve efficiency of this loop
#		for i, s in enumerate(S):
#			p = cls._decreasing_bellshaped_func(0, threshold, 0, lamb, s)
#			S_inv[i, i] = s / (s**2 + p)
#
#		return V.T @ S_inv @ V