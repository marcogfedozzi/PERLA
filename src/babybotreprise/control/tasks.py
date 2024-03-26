__all__ = ["Task", "PDReachTask"]

import numpy as np
import mujoco

from numpy.typing import NDArray

from functools import lru_cache

class Task:
	def __init__(self, **kwargs):
		pass

	def x_dot_dot(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray) -> NDArray:
		pass

class PDTask(Task):
	def __init__(self,
				integration_dt: float = 1.0, 
				Kpos: float = 0.95, Kori: float = 0.95,
				damping_ratio: float = 1.0, 
				impedance_pos_coef: NDArray = 70.0,
				impedance_ori_coef: NDArray = 70.0,
				**kwargs):
		
		self.integration_dt = integration_dt
		self.Kpos = Kpos/integration_dt
		self.Kori = Kori/integration_dt
		self.damping_ratio = damping_ratio
		impedance_pos = np.ones((3)) * impedance_pos_coef
		self.twist = np.zeros(6)

		damping_pos = damping_ratio * 2 * np.sqrt(impedance_pos)

		impedance_ori = np.ones((3)) * impedance_ori_coef

		self.eef_quat_conj = np.zeros(4)
		self.error_quat = np.zeros(4)

		damping_ori = damping_ratio * 2 * np.sqrt(impedance_ori)

		self.Kp = np.concatenate([impedance_pos, impedance_ori], axis=0)
		self.Kd = np.concatenate([damping_pos, damping_ori], axis=0)
	
	def _get_error(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray):

		return None
	

	def x_dot_dot(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray) -> NDArray:
		""" """

		self.twist[:3], self.twist[3:] = self._get_error(eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac, qvel, qacc)

		self.twist[:3] = self.twist[:3] * self.Kpos
		self.twist[3:] = self.twist[3:] * self.Kori

		# print(f"{self.twist=}")

		return self.Kp * self.twist - self.Kd * (jac @ qvel)

class PDReachTask(PDTask):
	""" PD controller for the operational space.
	
	The acceleration is proportional to the distance and orientation 
	between the current and the goal position, dampened by the joint velocities. 
	"""

	def __init__(self,
				integration_dt: float = 1.0, 
				Kpos: float = 0.95, Kori: float = 0.95,
				damping_ratio: float = 1.0, 
				impedance_pos_coef: NDArray = 70.0,
				impedance_ori_coef: NDArray = 70.0,
				**kwargs):
		
		super().__init__(integration_dt, Kpos, Kori, damping_ratio, impedance_pos_coef, impedance_ori_coef)

		if impedance_ori_coef is None or impedance_ori_coef == 0:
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


	def _get_error(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray):

		dx = goal_xpos - eef_xpos

		return dx, self._goe(eef_xmat, goal_xmat)


class PDDistanceAlignmentTask(PDTask):
	"""PD controller in operational space.

	The acceleration is proportional to the disalignment of
	the End Effector with its vector distance to the goal position.
	"""

	def __init__(self,
				integration_dt: float = 1.0, 
				Kpos: float = 0.95, Kori: float = 0.95,
				damping_ratio: float = 1.0, 
				impedance_pos_coef: NDArray = 70.0,
				impedance_ori_coef: NDArray = 70.0,
				k_eef: NDArray = np.array([0.0, 0.0, 1.0]), # versor pointing outwards
				**kwargs):
		
		super().__init__(integration_dt, Kpos, Kori, damping_ratio, impedance_pos_coef, impedance_ori_coef)

		self.k_eef = k_eef
		pass

	def _get_error(self,
		eef_xpos: NDArray, eef_xmat: NDArray, 
		goal_xpos: NDArray, goal_xmat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray) -> NDArray:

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


		# print("#########")
		# print(f"{w_k_eef=}")
		# print(f"{d_versor=}")
		# print(f"{rho=}")
		# print("#########")

		# 0th order signal (rho): vector misalignment
		
		return np.zeros(3), rho

		#xvel = (jac @ qvel).reshape(6,1) # 6 dimensional velocity vector

		# 1st order signal (v): vector misalignment rate

		#rho_dot = - (np.outer(n,n) + theta * self._N(theta, n)) @ (np.concatenate((self.vec2skew(d) / d_norm**2 , np.eye(3)), axis=1) @ xvel)
		#first_error = np.zeros(6)
		#first_error[3:] = rho_dot.squeeze()

		#print(rho, rho_dot)

		#return self.Kp * zeroth_error + self.Kd * (first_error - (jac @ qvel))

	@classmethod
	#@lru_cache
	def vec2skew(cls, v: NDArray) -> NDArray:
		"""Skew symmetric matrix"""
		return np.cross(v, np.identity(v.shape[0]) * -1)


	@classmethod
	#@lru_cache
	def _N(cls, theta: float, n: NDArray) -> NDArray:
		"""
		Matrix projecting rotation velocity onto components 
		perpendicular to the rotation axis.
		
		n: [3,]
		"""
		
		return theta / 2 * (np.identity(3)/np.tan(theta/2) - cls.vec2skew(n)) @ (np.eye(3) - np.outer(n, n))

class PDReachAlignedTask(PDTask):

	def __init__(self,
				integration_dt: float = 1.0, 
				Kpos: float = 0.95, Kori: float = 0.95,
				damping_ratio: float = 1.0, 
				impedance_pos_coef: NDArray = 70.0,
				impedance_ori_coef: NDArray = 70.0,
				k_eef: NDArray = np.array([0.0, 0.0, 1.0]), # versor pointing outwards
				**kwargs):
	
		super().__init__(integration_dt, Kpos, Kori, damping_ratio, impedance_pos_coef, impedance_ori_coef)

		self._reach_task = PDReachTask(integration_dt, Kpos, 0, damping_ratio, impedance_pos_coef, 0)
		self._align_task = PDDistanceAlignmentTask(integration_dt, 0, Kori, damping_ratio, 0, impedance_ori_coef, k_eef)

	def _get_error(self, eef_xpos: NDArray, eef_xmat: NDArray, goal_xpos: NDArray, goal_xmat: NDArray, jac: NDArray, qvel: NDArray, qacc: NDArray):
		"""Call both tasks selecting the only the position error from the reach task and the alignment error from the alignment task."""

		return 	self._reach_task._get_error(eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac, qvel, qacc)[0], \
				self._align_task._get_error(eef_xpos, eef_xmat, goal_xpos, goal_xmat, jac, qvel, qacc)[1]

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
	
# TODO: read here https://studywolf.wordpress.com/2018/12/03/force-control-of-task-space-orientation/ for orientation controlalignment