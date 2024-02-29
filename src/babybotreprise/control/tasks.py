__all__ = ["Task", "PDDistanceTask"]

import numpy as np
import mujoco

from numpy.typing import NDArray

class Task:
	def __init__(self, **kwargs):
		pass

	def x_dot_dot(self,
		eef_xpos: NDArray, eef_quat: NDArray, 
		goal_xpos: NDArray, goal_quat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray) -> NDArray:
		pass

class PDDistanceTask(Task):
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
		
		self.integration_dt = integration_dt
		self.Kpos = Kpos
		self.Kori = Kori
		self.damping_ratio = damping_ratio
		impedance_pos = np.ones((3)) * impedance_pos_coef
		self.twist = np.zeros(6)

		damping_pos = damping_ratio * 2 * np.sqrt(impedance_pos)

		if impedance_ori_coef is None or impedance_ori_coef == 0:
			self.Kd = 0
			self._goe = lambda x, y: np.zeros(3)
			impedance_ori = np.zeros((3))
			damping_ori = np.zeros((3))
		else:
			self._goe = self._get_orientation_error
			impedance_ori = np.ones((3)) * impedance_ori_coef

			self.eef_quat_conj = np.zeros(4)
			self.error_quat = np.zeros(4)

			damping_ori = damping_ratio * 2 * np.sqrt(impedance_ori)

		self.Kp = np.concatenate([impedance_pos, impedance_ori], axis=0)
		self.Kd = np.concatenate([damping_pos, damping_ori], axis=0)
	
	def _get_orientation_error(self, eef_quat, goal_quat):

		mujoco.mju_negQuat(self.eef_quat_conj, eef_quat)
		mujoco.mju_mulQuat(self.error_quat, goal_quat, self.eef_quat_conj)
		mujoco.mju_quat2Vel(self.twist[3:], self.error_quat, 1.0)
		return self.twist[3:]
	
	def x_dot_dot(self,
		eef_xpos: NDArray, eef_quat: NDArray, 
		goal_xpos: NDArray, goal_quat: NDArray, 
		jac: NDArray, qvel: NDArray, qacc: NDArray) -> NDArray:
		""" """

		dx = goal_xpos - eef_xpos

		self.twist[:3] = self.Kpos * dx / self.integration_dt

		self.twist[3:] = self._goe(eef_quat, goal_quat) * self.Kori / self.integration_dt
		
		return self.Kp * self.twist - self.Kd * (jac @ qvel)