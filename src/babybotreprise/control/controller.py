"""Controller for a sub-tree of the robot's joints"""

__all__ = ['PoseController']

import numpy as np
import mujoco

from typing import List, Tuple, Dict
from numpy.typing import NDArray

import mimoEnv.envs.mimo_env as me
from babybotreprise.control.tasks import Task

from functools import partial

class MetaController:
	def __init__(self,
				env: me.MIMoEnv, gravity_compensation: bool = True, **kwargs):

		self.model = env.model
		self.data = env.data

		self.actuators = env.mimo_actuators
		self._gravity_compensation = gravity_compensation
		self._compensate_gravity = self._get_gravity_compensator(gravity_compensation)

	@property
	def gravity_compensation(self) -> bool:
		return self._gravity_compensation
	
	@gravity_compensation.setter
	def gravity_compensation(self, gravity_compensation: bool):
		self._gravity_compensation = gravity_compensation
		self._compensate_gravity = self._get_gravity_compensator(gravity_compensation)

	def _get_gravity_compensator(self, gravity_compensation):
		"""Return the function that compensates for gravity if gravity_compensation is True, otherwise noop."""
		
		def _compensate_gravity(ctrl):
			return ctrl + self.data.qfrc_bias[self.actuators]
		
		def _no_compensate_gravity(ctrl):
			return ctrl
		
		return _compensate_gravity if gravity_compensation else _no_compensate_gravity


class Controller(MetaController):
	SUBTREE_TYPES = ["arm", "arm_left", "arm_right", "eye", "eye_left", "eye_right", "head", "anything"] # TODO: add others

	def __init__(self,
				env: me.MIMoEnv, subtree_type: str, gravity_compensation: bool = True, **kwargs):

		super().__init__(env, gravity_compensation)

		assert subtree_type in self.SUBTREE_TYPES, f"Invalid subtree type: {subtree_type}, expected one of {self.SUBTREE_TYPES}"

		self.subtree_type = subtree_type
		self._indexes = self._get_indexes(self.subtree_type)

	def _get_indexes(self, subtree_type) -> Dict[str, NDArray]:
		_filter = self._get_joint_filter(subtree_type)

		joint_names = []
		joint_ids = []
		actuator_names = []
		actuator_ids = []
		dof_ids = []
		q_ids = []

		for i in range(self.model.nu):
			actuator_name = self.model.actuator(i).name
			actuator_id = self.model.actuator(i).id
			actuator_name = actuator_name.split('act:')[1]
			joint_id = self.model.actuator(i).trnid[0]
			joint_name = self.model.joint(joint_id).name


			if _filter(joint_name):
				joint_names.append(joint_name)
				joint_ids.append(joint_id)

				actuator_names.append(actuator_name)
				actuator_ids.append(actuator_id)

				dof_ids.append(self.model.joint(joint_id).dofadr[0])
				q_ids.append(self.model.joint(joint_id).qposadr[0])
		
		return {
			'joints_names': np.array(joint_names),
			'joint_ids': np.array(joint_ids),
			'actuator_names': np.array(actuator_names),
			'actuator_ids': np.array(actuator_ids),
			'dof_ids': np.array(dof_ids),
			'q_ids': np.array(q_ids),
		}

	def update(self): pass
	def step(self, external_call = False): pass
	def get_error(self): pass

	def get_task_jacobian(self): pass
	def set_mass_matrix(self, M): pass
	def get_task_mass_matrix(self): pass
	
	def _get_joint_filter(self, subtree_type: str) -> callable:
		if subtree_type == "arm":
			return self._joint_is_arm
		elif subtree_type == "arm_left":
			return lambda j: self._joint_is_arm(j, "left")
		elif subtree_type == "arm_right":
			return lambda j: self._joint_is_arm(j, "right")
		elif subtree_type == "eye":
			return self._joint_is_eye
		elif subtree_type == "eye_left":
			return partial(self._joint_is_eye, side='left')
		elif subtree_type == "eye_right":
			return partial(self._joint_is_eye, side='right')
		elif subtree_type == "head":
			return partial(self._joint_is_head, eyes=False)
		elif subtree_type == "anything":
			return self._joint_is_anything
		else:
			raise ValueError(f"Invalid subtree type: {subtree_type}, expected one of {self.SUBTREE_TYPES}")
	
	@classmethod
	def _joint_is_arm(cls, joint_name: str, side: str = '') -> bool:
		return (joint_name.startswith("robot:") and ( \
				('shoulder' in joint_name) or \
				('elbow' in joint_name) or \
				('hand' in joint_name))) and (side in joint_name)
	
	@classmethod
	def _joint_is_anything(cls, joint_name: str) -> bool:
		return joint_name.startswith("robot:")
	
	@classmethod
	def _joint_is_eye(cls, joint_name: str, side: str = '') -> bool:
		return joint_name.startswith("robot:") and \
			('eye' in joint_name) and \
			(side in joint_name)
	
	@classmethod
	def _joint_is_head(cls, joint_name: str, eyes: bool = True) -> bool:
		return joint_name.startswith("robot:") and \
			('head' in joint_name or \
			(eyes and cls._joint_is_eye(joint_name)))  # material implication, F iff eyes and not joint_is_eye


class PoseController(Controller):

	def __init__(self, 
				env: me.MIMoEnv, subtree_type: str, 
				task: Task,
				gravity_compensation: bool = True, 
				**kwargs):
		
		super().__init__(env, subtree_type)
		
		self.goal_xpos = None
		self.goal_xmat = None

		self.eef_xpos = None
		self.eef_xmat = None
	
		#self.dt = self.model.opt.timestep # time scheduling to be done outside of the controller
		self._getters = {
			'site': lambda k: self.data.site(k),
			'body': lambda k: self.data.body(k),
			'geom': lambda k: self.data.geom(k),
		}

		self._update_eef: lambda: None # initialized after set_eef is called
		self._update_goal: lambda: None # initialized after set_eef is called

		## Declare variables here in order to avoid re-allocating memory at each step
		self.jac = np.zeros((6, self.model.nv))
		self.eef_quat = np.zeros(4)
		self.goal_quat = np.zeros(4)
		
		self.M_inv = np.zeros((self._indexes['dof_ids'].shape[0], self._indexes['dof_ids'].shape[0]))
		self.M_full = np.zeros((self.model.nv, self.model.nv)) # isn't this matrix huge?
		self.M_inv_tmp = np.zeros((self.model.nv, self.model.nv)) # isn't this matrix huge?
		##

		self.task = task

		self.eef_name = None
		

	def set_goal(self, goal_name: str, goal_type: str, static: bool = False):
		"""Initialize the eef getter and updater or - if static == True - directly set
		the goal position and orientation given its name and type (updated becomes noop)
		"""

		assert goal_type in self._getters, f"Invalid goal type: {goal_type}, expected one of {self._getters.keys()}"

		if static:
			self.goal_xpos = self._getters[goal_type](goal_name).xpos
			self.goal_xmat = self._getters[goal_type](goal_name).xmat
			self._update_goal = lambda: None

		else:
			def _ue():
				self.goal_xpos = self._getters[goal_type](goal_name).xpos
				self.goal_xmat = self._getters[goal_type](goal_name).xmat

			self._update_goal = _ue
	
	def set_eef(self, eef_name, eef_type):
		"""Initialize the eef getter and updater
		
		Position, Orienation, and Jacobian of the eef are updated by calling the _update_eef method.
		"""

		assert eef_type in self._getters, f"Invalid eef type: {eef_type}, expected one of {self._getters.keys()}"

		self.eef_name = eef_type+':'+eef_name

		if eef_type == 'site':
			get_jac = partial(mujoco.mj_jacSite,
					 m=self.model, d=self.data, site=self.model.site(eef_name).id)
		elif eef_type == 'body':
			get_jac = partial(mujoco.mj_jacBody,
					 m=self.model, d=self.data, body=self.model.body(eef_name).id)
		elif eef_type == 'geom':
			get_jac = partial(mujoco.mj_jacGeom,
					 m=self.model, d=self.data, geom=self.model.geom(eef_name).id)

		def _ue():
			self.eef_xpos = self._getters[eef_type](eef_name).xpos
			self.eef_xmat = self._getters[eef_type](eef_name).xmat
			get_jac(jacp=self.jac[:3], jacr=self.jac[3:]) # Q: does this actually work? Things are not going out of scope?

		self._update_eef = _ue

	def update(self):
		self._update_eef() 	# update the eef position, orientation, and Jacobian
		self._update_goal() # update the goal position and orientation

	def get_error(self):

		return self.task.x_dot_dot(
								self.eef_xpos, self.eef_xmat,
								self.goal_xpos, self.goal_xmat,
								self.jac, 
								self.data.qvel, 
								self.data.qacc
							)

	def step(self, external_call = False):

		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal

		if not external_call:
			self.update()
			mujoco.mj_fullM(self.model, self.M_full, self.data.qM)
			self.set_mass_matrix(self.M_full)
			self.get_task_mass_matrix()


		err = self.get_error()
		
		
		# print(f"Error signal: {err}")
		ctrl[self._indexes["actuator_ids"]] = (self.jac.T @ self.Mx @ err)[self._indexes["dof_ids"]] # control signal
		ctrl = self._compensate_gravity(ctrl)

		return ctrl

	def get_task_jacobian(self):
		return self.jac

	def set_mass_matrix(self, M):
		#M = M[np.ix_(self._indexes['dof_ids'], self._indexes['dof_ids'])]

		if abs(np.linalg.det(M)) >= 1e-6:
			self.M_inv = np.linalg.inv(M)
		else:
			self.M_inv = np.linalg.pinv(M, rcond=1e-6)

	def get_task_mass_matrix(self):
		Mx_inv = self.jac @ self.M_inv @ self.jac.T 
		
		if abs(np.linalg.det(Mx_inv)) >= 1e-6:
			self.Mx = np.linalg.inv(Mx_inv)
		else:
			self.Mx = np.linalg.pinv(Mx_inv, rcond=1e-6)

		return self.Mx

	def get_config_mass_matrix_inv(self):
		return self.M_inv
		

class PostureController(Controller):
	"""Control the robot directly in joint space."""

	def __init__(self, 
				env: me.MIMoEnv, eta: float = 0.4,
				**kwargs):
		
		super().__init__(env, 'anything', False)

		self.goal_posture = None
		self.eta = eta
		self.M = np.zeros((self.model.nv, self.model.nv))
		self.eef_name = 'joints'

		self.A = np.zeros((self.model.nv, self.model.nv))
		self.A[self._indexes['dof_ids'],self._indexes['dof_ids']] = 1

	def set_goal(self, goal_posture: NDArray | None = None):
		"""
		Set the goal posture.
		
		If not provided, the goal posture is the current posture of the group specified by the subtree_type.
		"""

		self.goal_posture = goal_posture.copy() if goal_posture is not None else self.data.qpos[self._indexes['q_ids']].copy() # partial, only the joints that are controlled by this controller as specified by the subtree_type

	def update(self):
		pass

	def get_error(self):
		err = np.zeros((self.model.nv), dtype=np.float64) # error signal
		return err
	
		err[self._indexes['q_ids']] = self.goal_posture - self.data.qpos[self._indexes['q_ids']]

		return self.A @ err

	def step(self, external_call = False):
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal

		err = self.get_error()

		# NOTE: if we assume no joint is free to rotate by 2PI we can avoid dealing
		# with the modulo of the rotation (direction of rotation)
		
		ctrl[self._indexes["actuator_ids"]] = self.eta * err # control signal

		ctrl = self._compensate_gravity(ctrl)

		return ctrl


	def get_task_jacobian(self):
		return np.eye(self.model.nv)

	def set_mass_matrix(self, M):
		self.M = M

	def get_task_mass_matrix(self):
		"""
		Since the task space IS the configuration space, the mass matrix is the same.
		"""
		# NOTE: _I think_

		return self.M

class UnderractuatedController(Controller):
	def __init__(self, 
				env: me.MIMoEnv,
				**kwargs):
		
		super().__init__(env, 'anything', False)

		#self.underact_jnts = [i for i in range(self.model.nv) if i not in self._indexes['dof_ids']] # slow but effective
		# dof_ids contains all the DOF indexes that have an actuator associated


		self.M = np.eye(self.model.nv)

		# sets to 1 only the elements that do not have an actuator associated
		self.J = np.eye(self.model.nv)
		self.J[self._indexes['dof_ids'],self._indexes['dof_ids']] = 0

		self.J_inv = np.linalg.pinv(self.J, rcond=1e-10)

  
	def update(self):
		pass

	def get_error(self):
		return self.data.qfrc_actuator
		#return np.zeros((self.model.nv), dtype=np.float64) # error signal

	def step(self, external_call=False):
		return self.get_error()

	def get_task_jacobian(self):
		return self.J

	def set_mass_matrix(self, M):
		self.M = M

	def get_task_mass_matrix(self):
		"""
		Since the task space IS the configuration space, the mass matrix is the same.
		"""
		# NOTE: _I think_

		return self.J  @ self.M @ self.J_inv

class GravityCompensationController():
	def __init__(self, 
				env: me.MIMoEnv,
				**kwargs):
		
		self.model = env.model
		self.data = env.data

		self.actuators = env.mimo_actuators
		self.controlled_joints = []
		self.controlled_dofs = []

		for i in self.actuators:
			joint_id = self.model.actuator(i).trnid[0]
			self.controlled_joints.append(joint_id)
			self.controlled_dofs.append(self.model.joint(joint_id).dofadr[0])
		
	

	def step(self):
		return self.data.qfrc_bias[self.controlled_dofs]
	

class NUllController(Controller):
	def __init__(self, 
				env: me.MIMoEnv,
				**kwargs):
		
		super().__init__(env, 'anything', False)

		#self.underact_jnts = [i for i in range(self.model.nv) if i not in self._indexes['dof_ids']] # slow but effective
		# dof_ids contains all the DOF indexes that have an actuator associated


		self.M_inv = np.eye(self.model.nv)

		# sets to 1 only the elements that do not have an actuator associated
		self.J = np.eye(self.model.nv)

  
	def update(self):
		pass

	def get_error(self):
		return np.zeros((self.model.nv), dtype=np.float64) # error signal

	def step(self, external_call=False):
		return self.get_error()

	def get_task_jacobian(self):
		return self.J

	def set_mass_matrix(self, M):
		if abs(np.linalg.det(M)) >= 1e-6:
			self.M_inv = np.linalg.inv(M)
		else:
			self.M_inv = np.linalg.pinv(M, rcond=1e-6)

	def get_task_mass_matrix(self):
		Mx_inv = self.J @ self.M_inv @ self.J.T 
		
		if abs(np.linalg.det(Mx_inv)) >= 1e-6:
			self.Mx = np.linalg.inv(Mx_inv)
		else:
			self.Mx = np.linalg.pinv(Mx_inv, rcond=1e-6)

		return self.Mx