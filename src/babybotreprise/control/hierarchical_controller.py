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

		print("################")

		for i, controller in enumerate(self.controllers):

			controller: Controller # DEF

			controller.update()
			xdot = controller.err # xdot, target velocity in task space
			J = controller.task_jac

			
			print(f"Controller {i}")
			print(f'{Q_prev=}')
			#print(f'{xdd=}')
			#print(f'{full_ctrl=}')

			y = y + Q_prev @ np.linalg.pinv(J @ Q_prev) @ (controller._lamb*xdot) # - J @ y)
		
			Q_prev = Q_prev @ (np.eye(self.model.nv) - np.linalg.pinv(J @ Q_prev) @ (J @ Q_prev)) # nullspace projection matrix

		print("################")

		# NOTE: to properly deal with underactuation I should create a higher priority task that forces those joints'
		# values to their feedback value, so that it's kept into account by lower priority tasks
			
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal without uncontrolled joints
		ctrl[self._indexes['actuator_ids']] = y[self._indexes['dof_ids']] # control signal

		
		return ctrl
	
class ActivationTaskPriorityController(TaskPriorityController):

	@classmethod
	def _decreasing_bellshaped_func(cls, a, threshold, b, lamb, s):

		"""
		From Simetti notes:
		https://unigeit-my.sharepoint.com/:u:/r/personal/s5083365_studenti_unige_it/Documents/CooperativeRobotics/Assignment/cooperative_robotics/simulation_scripts/DecreasingBellShapedFunction.m?csf=1&web=1&e=HBweKl
		
		% A sigmoid function with decreasing behavior
		%
		% This function is defined as follows
		% ymax, if x < xmin
		% ymin, if x > xmax
		% a smooth behavior inbetween
		function y = DecreasingBellShapedFunction(xmin, xmax, ymin, ymax, x)
			if (x <= xmin)
				y = ymax;
			elseif (x >= xmax)
				y = ymin;
			else
				cosarg = (x - xmin) * pi / (xmax - xmin);
				y = (ymax - ymin) * (0.5 * cos(cosarg) + 0.5) + ymin;
			end
		end
				"""

		return ...

	@classmethod
	def _VPV(cls, A: NDArray, lamb: float, threshold: float):
		"""See
		Nakamura, Yoshihiko, and Hideo Hanafusa. "Inverse kinematic solutions with singularity robustness 
		for robot manipulator control." (1986): 163-171.
		"""

		U, S, V = np.linalg.svd(A, full_matrices=True)
		#S_shape = [U.shape[0], V.shape[0]]

		S_inv = np.zeros_like(V)

		# TODO: improve efficiency of this loop
		for i, s in enumerate(S):
			p = cls._decreasing_bellshaped_func(0, threshold, 0, lamb, s)
			S_inv[i, i] = s / (s**2 + p)


	@classmethod
	def _priority_pseudo_inverse(cls, X:NDArray, A: NDArray, Q: NDArray, eta=1e-6):
		"""Taken from 
		Simetti, Enrico, and Giuseppe Casalino. "A novel practical technique to integrate inequality control 
		objectives and task transitions in priority based control." Journal of Intelligent & Robotic Systems 
		84 (2016): 877-902.
		"""

		I = np.eye(Q.shape[0])
		_Tmp = X.T @ A @ X + eta * (I - Q).T @ (I-Q)

		V = np.linalg.svd(_Tmp)[2]
		P = ...
		return np.linalg.pinv(_Tmp  + V.T @ P @ V) @ X.T @ A @ A