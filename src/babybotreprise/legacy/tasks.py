__all__ = ["Task", "ReachTask", "DistanceAlignmentTask", "ReachAlignedTask"]

import numpy as np
import mujoco

from numpy.typing import NDArray

from functools import lru_cache
from abc import ABC, abstractmethod


class Task(ABC):
	def __init__(self, **kwargs):
		self.err = np.zeros(6)
		self.ndim = 0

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

	def __init__(self, **kwargs):

		super().__init__()

		self.ndim = 3

		self.err = np.zeros(self.ndim)

		self.eef_quat 	= np.zeros(4)
		self.goal_quat 	= np.zeros(4)
	
	"""
	def _get_orientation_error(self, eef_xmat, goal_xmat):

		mujoco.mju_mat2Quat(self.eef_quat, eef_xmat)
		mujoco.mju_mat2Quat(self.goal_quat, goal_xmat)

		mujoco.mju_negQuat(self.eef_quat_conj, self.eef_quat)
		mujoco.mju_mulQuat(self.error_quat, self.goal_quat, self.eef_quat_conj)
		mujoco.mju_quat2Vel(self.twist[3:], self.error_quat, 1.0)
		return self.twist[3:]
	"""


	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray):

		self.err = goal_xpos - eef_xpos

		return self.err, jac[:self.ndim]


class DistanceAlignmentTask(Task):
	"""Velocity controller in operational space.

	The velocity signal is proportional to the current misalignment between the
	End Effector directional vector (k_eef) and its distance with the target.
	"""

	def __init__(self,
				k_eef: NDArray = np.array([0.0, 0.0, 1.0]), # versor pointing outwards
				**kwargs):
		
		super().__init__()
		
		self.ndim = 3

		self.err = np.zeros(self.ndim)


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

		eef_xmat = eef_xmat.reshape((self.ndim, self.ndim))
		goal_xmat = goal_xmat.reshape((self.ndim, self.ndim))

		#w_k_eef = eef_xmat @ self.k_eef # world coordinates of the versor
		w_k_eef = self.k_eef # coordinates of the versor in the end effector frame


		d = eef_xmat.T @ (goal_xpos - eef_xpos)
		d_norm = np.linalg.norm(d)
		d_versor = d / d_norm


		cross_product = np.cross(w_k_eef, d_versor)
		sin_theta = np.linalg.norm(cross_product)
		cos_theta = np.dot(w_k_eef, d_versor)

		theta = np.arctan2(sin_theta, cos_theta)
		n = cross_product / sin_theta
		rho = theta * n
		
		# 0th order signal (rho): vector misalignment
		
		self.err = -rho

		task_jac = np.empty((self.ndim, jac.shape[1]))
		
		task_jac = -self.vec2skew(d_versor) @ jac[:3] / d_norm**2 - jac[3:]

		task_jac = (np.outer(n,n) + theta * self._N(theta, n, d_versor, w_k_eef)) @ task_jac

		return self.err, task_jac


		# 1st order signal (v): vector misalignment rate


	@classmethod
	def vec2skew(cls, v: NDArray) -> NDArray:
		"""Skew symmetric matrix"""
		return np.cross(v, np.eye(v.shape[0]) * -1)


	@classmethod
	def _N(cls, theta: float, n: NDArray, a: NDArray, b: NDArray) -> NDArray:
		"""
		Matrix projecting rotation velocity onto components 
		perpendicular to the rotation axis.

		N(theta, a, b) @ w(a,b) = - 1/sin(theta) * a ^ [ b ^ [ eye(3) - n @ n.T]] @ w(a,b)
		
		n: [3,]
		"""

		return -1 /  np.sin(theta) * cls.vec2skew(a) @ cls.vec2skew(b) @ (np.eye(3) - np.outer(n,n))
		
		#return theta / 2 * (np.eye(3)/np.tan(theta/2) - cls.vec2skew(n)) @ (np.eye(3) - np.outer(n, n))

class ReachAlignedTask(Task):
	def __init__(self, k_eef: NDArray = np.array([0.0, 0.0, 1.0]), # versor pointing outwards
				**kwargs):
		
		super().__init__()

		self.ndim = 6
		
		self._reach_task = ReachTask(orientation_coef=0.0)
		self._distalign_task = DistanceAlignmentTask(k_eef)


		self.err = np.zeros(self.ndim)
	
	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray) -> NDArray:

		# NOTE: the first 3 rows of the task jacobian represent the linear velocity
  		# and depend solely on the point-to-point distance to the target
		# the remaining 3 rows instead represent the angular velocity
		# and depend solely on the vector alignment error between the end effector
		# and the target.
  
		task_jac = np.zeros((self.ndim, jac.shape[1])) 
  
  
		self.err[:3], task_jac[:3] = self._reach_task.get_error_and_task_jacobian(
			eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac)
		
		self.err[3:], task_jac[3:] = self._distalign_task.get_error_and_task_jacobian(
			eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac)
		
		return self.err, task_jac
	
class ObjectAvoidanceTask(ReachTask):

	def __init__(self, lamb, **kwargs):
		super().__init__(**kwargs)
		self.lamb = lamb
	
	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray) -> NDArray:

		dist = eef_xpos - goal_xpos

		d = np.linalg.norm(dist)

		n = dist/d
		self.err = self.lamb*self._inv_quad_distance(n, d) # [3,]

		return self.err, jac[:self.ndim]
	
	@classmethod
	def _inv_quad_distance(cls, n, d):
		return n / d**2
	
	# equiv to 1/(norm**2) * (x-y)/norm

class DexterityTask(Task):
	def __init__(self, **kwargs):
		pass

	def get_error_and_task_jacobian(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray) -> NDArray:


		err = np.sqrt(np.linalg.det(jac @ jac.T))

		task_jac = None # TODO
		# see (maybe?): https://github.com/jhavl/dkt/blob/aef11b61881f15d20604572982ab88405b62d9e9/Part%201/2%20The%20Manipulator%20Jacobian.ipynbv 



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