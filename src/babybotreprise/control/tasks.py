__all__ = ["Task", "ReachTask", "DistanceAlignmentTask", "ReachAlignedTask"]

import numpy as np
import mujoco

from numpy.typing import NDArray

from functools import lru_cache
from abc import ABC, abstractmethod


class Task(ABC):
	def __init__(self, **kwargs):
		self.err = np.zeros(6)

	@abstractmethod
	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray) -> NDArray:
		pass


class ReachTask(Task):
	""" Velocity controller for the operational space.
	
	The velocity signal is proportioanl to the current position and orientation error
	between the End Effector and the target. 
	"""

	def __init__(self, position_coef = 1.0, orientation_coef = 1.0, **kwargs):

		super().__init__()

		self._pc = position_coef
		self._oc = orientation_coef
		
		if self._oc == 0:
			self._goe = lambda x, y: np.zeros(3)
		else:
			self._goe = self._get_orientation_error

		self.eef_quat 	= np.zeros(4)
		self.goal_quat 	= np.zeros(4)
	
	def _get_orientation_error(self, eef_xmat, goal_xmat):

		mujoco.mju_mat2Quat(self.eef_quat, eef_xmat)
		mujoco.mju_mat2Quat(self.goal_quat, goal_xmat)

		mujoco.mju_negQuat(self.eef_quat_conj, self.eef_quat)
		mujoco.mju_mulQuat(self.error_quat, self.goal_quat, self.eef_quat_conj)
		mujoco.mju_quat2Vel(self.twist[3:], self.error_quat, 1.0)
		return self.twist[3:]


	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray):

		self.err[:3] = goal_xpos - eef_xpos
		self.err[3:] = self._goe(eef_xmat, goal_xmat)

		jac[:3] *= self._pc
		jac[3:] *= self._oc

		return self.err, jac


class DistanceAlignmentTask(Task):
	"""Velocity controller in operational space.

	The velocity signal is proportional to the current misalignment between the
	End Effector directional vector (k_eef) and its distance with the target.
	"""

	def __init__(self,
				k_eef: NDArray = np.array([0.0, 0.0, 1.0]), # versor pointing outwards
				**kwargs):
		
		super().__init__()

		self.err = np.zeros(3)


		self.k_eef = k_eef

	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray) -> NDArray:

		# 0th order signal (rho): vector misalignment
		# - compute cross product of 'K_eef' and 'd' versor
		# - theta: arcsin(norm(cross product))
		# - n: outer product / norm(cross product)
		# - rho: theta * n
		# 1st order signal (v): vector misalignment rate
		# - (n*n.T + theta*N(theta))*(-d ^ v_eef / ||d||**2 - w_eef)

		eef_xmat = eef_xmat.reshape((3,3))
		goal_xmat = goal_xmat.reshape((3,3))

		w_k_eef = eef_xmat @ self.k_eef # world coordinates of the versor


		d = goal_xpos - eef_xpos
		d_norm = np.linalg.norm(d)
		d_versor = d / d_norm


		cross_product = np.cross(w_k_eef, d_versor)
		cp_norm = np.linalg.norm(cross_product)

		theta = np.arcsin(cp_norm)
		n = cross_product / cp_norm
		rho = theta * n

		# 0th order signal (rho): vector misalignment
		
		self.err = rho

		task_jac = np.empty((3, jac.shape[1]))
		task_jac = (-self.vec2skew(d_versor) / d_norm**2) @ jac[:3] - jac[3:]

		task_jac = (np.outer(n, n) + theta * self._N(theta, n)) @ task_jac

		return self.err, task_jac


		# 1st order signal (v): vector misalignment rate


	@classmethod
	def vec2skew(cls, v: NDArray) -> NDArray:
		"""Skew symmetric matrix"""
		return np.cross(v, np.identity(v.shape[0]) * -1)


	@classmethod
	def _N(cls, theta: float, n: NDArray) -> NDArray:
		"""
		Matrix projecting rotation velocity onto components 
		perpendicular to the rotation axis.
		
		n: [3,]
		"""
		
		return theta / 2 * (np.identity(3)/np.tan(theta/2) - cls.vec2skew(n)) @ (np.eye(3) - np.outer(n, n))

class ReachAlignedTask(Task):
	def __init__(self, k_eef: NDArray = np.array([0.0, 0.0, 1.0]), # versor pointing outwards
				**kwargs):
		
		super().__init__()
		
		self._reach_task = ReachTask(orientation_coef=0.0)
		self._distalign_task = DistanceAlignmentTask(k_eef)
	
	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray) -> NDArray:

		# NOTE: the first 3 rows of the task jacobian represent the linear velocity
  		# and depend solely on the point-to-point distance to the target
		# the remaining 3 rows instead represent the angular velocity
		# and depend solely on the vector alignment error between the end effector
		# and the target.
  
		self.err, task_jac = self._reach_task.get_error_and_task_jacobian(
			eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac)
		
		self.err[3:], task_jac[3:] = self._distalign_task.get_error_and_task_jacobian(
			eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac)
	
		return self.err, task_jac

# class PostureTask(Task):
# 	"""Control the robot directly in joint space."""
# 
# 	def __init__(self, 
# 				env: me.MIMoEnv, subtree_type: str, eta: float = 0.4,
# 				**kwargs):
# 		pass
# 
# 	def x_dot
# 
# NOTE: the eyes only need the vector alignment error, while the hand needs both the distance error
# AS WELL as the vector alignment error.