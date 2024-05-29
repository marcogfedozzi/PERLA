"""Controller for a sub-tree of the robot's joints"""

__all__ = ['PoseController']

import numpy as np
import mujoco

from typing import List, Tuple, Dict
from numpy.typing import NDArray

import mimoEnv.envs.mimo_env as me
from babybotreprise.control.tasks import Task, ObjectAvoidanceTask

from functools import partial

class MetaController:
	def __init__(self,
				env: me.MIMoEnv, **kwargs):

		self.model = env.model
		self.data = env.data

		self.actuators = env.mimo_actuators


class Controller(MetaController):
	SUBTREE_TYPES = ["arm", "arm_left", "arm_right", "eye", "eye_left", "eye_right", "head", "anything", "nothing"] # TODO: add others

	def __init__(self,
				env: me.MIMoEnv, subtree_type: str, lamb = 1.0, **kwargs):

		super().__init__(env)

		assert subtree_type in self.SUBTREE_TYPES, f"Invalid subtree type: {subtree_type}, expected one of {self.SUBTREE_TYPES}"

		self.subtree_type = subtree_type
		self._indexes = self._get_indexes(self.subtree_type)

		self.err = np.empty((0))
		self.task_jac = np.empty((0))
		self._lamb = lamb

		self.A = np.empty((0)) # activation matrix

	def _get_indexes(self, subtree_type, filt = None) -> Dict[str, NDArray]:
		_filter = filt if filt is not None else self._get_joint_filter(subtree_type)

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

			constraint_id = self.model.equality(joint_name).id # To check if the joint is constrained (e. fixing the initial position)

			if _filter(joint_name) and not self.model.eq_active[constraint_id]:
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
	def step(self): pass
	def get_error(self): pass

	def get_task_jacobian(self): pass

	def set_activation(self, a):
		"""Update the activation value of A. No check is performed on the shape of a."""
		self.A[np.diag_indices_from(self.A)] = a
		
	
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
		elif subtree_type == "nothing":
			return self._joint_is_nothing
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
	def _joint_is_nothing(cls, joint_name: str) -> bool:
		return False
	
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
				task: Task, lamb: float | NDArray = 1.0,
				**kwargs):
		
		super().__init__(env, subtree_type, lamb)


		self._ndim = task.ndim
		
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

		self._nav = self._indexes['dof_ids'].shape[0] # number of actuated DOFs

		## Declare variables here in order to avoid re-allocating memory at each step
		self.jac = np.zeros((6, self.model.nv))
		self.eef_quat = np.zeros(4)
		self.goal_quat = np.zeros(4)
		
		##

		self.task = task
		self.name = self.task.__class__.__name__


		self.eef_name = None

		self.err = np.empty(self._ndim)
		self.task_jac = np.empty((self._ndim, self.model.nv))
		self.A = np.eye(self._ndim) * self._lamb
		

	def set_goal(self, goal_name: str, goal_type: str, static: bool = False):
		"""Initialize the eef getter and updater or - if static == True - directly set
		the goal position and orientation given its name and type (updated becomes noop)
		"""

		assert goal_type in self._getters, f"Invalid goal type: {goal_type}, expected one of {self._getters.keys()}"

		if static:
			self.goal_xpos = self._getters[goal_type](goal_name).xipos
			self.goal_xmat = self._getters[goal_type](goal_name).ximat
			self._update_goal = lambda: None

		else:
			def _ue():
				self.goal_xpos = self._getters[goal_type](goal_name).xipos
				self.goal_xmat = self._getters[goal_type](goal_name).ximat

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
			get_jac(jacp=self.jac[:3], jacr=self.jac[3:]) 

		self._update_eef = _ue

	def update(self):
		self._update_eef() 	# update the eef position, orientation, and Jacobian
		self._update_goal() # update the goal position and orientation
		self.err, task_jac = self.task.get_error_and_task_jacobian(self.eef_xpos, self.eef_xmat,
								self.goal_xpos, self.goal_xmat,
								self.jac)
	
		self.task_jac = task_jac #[:,self._indexes['dof_ids']]
		#self.A = np.eye(self.task_jac.shape[0]) 


	def step(self):

		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal

		self.update()

		print(self.err)
		
		ctrl[self._indexes["actuator_ids"]] = (np.linalg.pinv(self.task_jac) @ (self._lamb * self.err))[self._indexes['dof_ids']] # control signal

		return ctrl

	def get_task_jacobian(self):
		return self.task_jac
	

	
class ObjectAvoidanceController(PoseController):
	def __init__(self, 
				env: me.MIMoEnv, subtree_type: str, radius: float = 0.1, lamb: float | NDArray = 1.0,
				**kwargs):
		task  = ObjectAvoidanceTask(lamb, **kwargs)
		self.radius = radius
		super().__init__(env, subtree_type, task, 1.0)

		self.A = np.eye(self._ndim) 

	
	def update(self):
		"""Update the activation so that it's larger than 0 only if obstacle is within radius"""
		super().update()

		self.A = self._cos_activation(np.linalg.norm(self.eef_xpos - self.goal_xpos)) * np.eye(self._ndim) 
	
	def set_obstacle(self, obs_name: str, obs_type: str, static: bool = False):
		self.set_goal(obs_name, obs_type, static)

	
	def _cos_activation(self, dist):
		if dist > self.radius: return 0
		return 0.5 * (1 + np.cos(np.pi/self.radius * dist))

class PostureController(Controller):
	"""Control the robot directly in joint space."""

	def __init__(self, 
				env: me.MIMoEnv, lamb: float = 0.4,
				**kwargs):
		
		super().__init__(env, 'anything', False)

		self.goal_posture = None
		self._lamb = lamb
		self.eef_name = 'joints'


		self.err = np.empty(self.model.nv)
		self.task_jac = np.eye(self.model.nv)
		self.A = np.eye(self.model.nv) * self._lamb

	def set_goal(self, goal_posture: NDArray | None = None):
		"""
		Set the goal posture.
		
		If not provided, the goal posture is the current posture of the group specified by the subtree_type.
		"""

		self.goal_posture = goal_posture.copy() if goal_posture is not None else self.data.qpos[self._indexes['q_ids']].copy() # partial, only the joints that are controlled by this controller as specified by the subtree_type

	def update(self):
		self.err = self.goal_posture - self.data.qpos[self._indexes['q_ids']]

	def get_error(self):
		err = np.zeros((self.model.nv), dtype=np.float64) # error signal
		#return err
	
		err[self._indexes['q_ids']] = self.err

		return err

	def step(self, external_call = False):
		ctrl = np.zeros((self.model.nu), dtype=np.float64) # control signal

		err = self.get_error()

		# NOTE: if we assume no joint is free to rotate by 2PI we can avoid dealing
		# with the modulo of the rotation (direction of rotation)
		
		ctrl[self._indexes["actuator_ids"]] = err # control signal

		return ctrl


	def get_task_jacobian(self):
		return np.eye(self.model.nv)

class UnderractuatedController(Controller):
	def __init__(self, 
				env: me.MIMoEnv,
				subtree_types = ['anything'],
				**kwargs):
		
		super().__init__(env, 'nothing', False)

		_filt = []

		for st in subtree_types:
			assert st in self.SUBTREE_TYPES, f"Invalid subtree type: {st}, expected one of {self.SUBTREE_TYPES}"

			_filt.append(self._get_joint_filter(st))

		
		self._indexes = self._get_indexes(self.subtree_type, filt=partial(self._composed_filter, filt=_filt))
		print(self._indexes)

		#self.underact_jnts = [i for i in range(self.model.nv) if i not in self._indexes['dof_ids']] # slow but effective
		# dof_ids contains all the DOF indexes that have an actuator associated

		# sets to 1 only the elements that do not have an actuator associated


		self.err = np.zeros((self.model.nv))

		self.A = np.eye(self.model.nv)
		self.A[self._indexes['dof_ids'],self._indexes['dof_ids']] = 0

		self.task_jac = np.eye(self.model.nv)

	def _composed_filter(cls, joint_name: str, filt) -> bool:
		flag = False
		for f in filt:
			flag = flag or f(joint_name)
		
		return flag
  
	def update(self):
		pass

	def get_error(self):
		return self.data.qvel
		#return np.zeros((self.model.nv), dtype=np.float64) # error signal

	def step(self, external_call=False):
		return self.get_error()

	def get_task_jacobian(self):
		return self.task_jac



class NUllController(Controller):
	def __init__(self, 
				env: me.MIMoEnv,
				**kwargs):
		
		super().__init__(env, 'anything', False)

		#self.underact_jnts = [i for i in range(self.model.nv) if i not in self._indexes['dof_ids']] # slow but effective
		# dof_ids contains all the DOF indexes that have an actuator associated

		# sets to 1 only the elements that do not have an actuator associated

		self.err = np.zeros((self.model.nv))
		self.task_jac = np.eye(self.model.nv)
		self.A = np.eye(self.model.nv)

	def update(self):
		pass

	def get_error(self):
		return np.zeros((self.model.nv), dtype=np.float64) # error signal

	def step(self, external_call=False):
		return np.zeros((self.model.nu), dtype=np.float64) # error signal

	def get_task_jacobian(self):
		return self.task_jac
	

"""
class ObjectListAvoidanceController(Controller):

	def __init__(self, 
				env: me.MIMoEnv, subtree_type: str, obstacles: List[str] = [], radius: float = 0.2, lamb: float | NDArray = 1.0,
				**kwargs):
		
		super().__init__(env, subtree_type, lamb)

		self.obstacles = []

		for obj in obstacles:
			id = None
			getter = None
			if obj.startswith('body:'):
				id = self.model.geom(obj.split('body:')[1]).id
				getter = lambda k: self.data.body(k)
			elif obj.startswith('site:'):
				id = self.model.geom(obj.split('site:')[1]).id
				getter = lambda k: self.data.site(k)
			else: # either 'geom:' or assumed geom
				id = self.model.geom(obj.split('geom:')[1]).id
				getter = lambda k: self.data.geom(k)

			self.obstacles.append({'id': id, 'getter': getter})

		self.obstacles = obstacles
		self.radius = radius

		self._ndim = 3

		self.eef_xpos = None
		self.eef_xmat = None
	


		self._update_eef: lambda: None # initialized after set_eef is called
		self._update_goal: lambda: None # initialized after set_eef is called

		self._nav = self._indexes['dof_ids'].shape[0] # number of actuated DOFs

		## Declare variables here in order to avoid re-allocating memory at each step
		self.jac = np.zeros((3, self.model.nv))
		self.eef_quat = np.zeros(4)
		self.goal_quat = np.zeros(4)
		
		##

		self.eef_name = None

		self.err = np.empty(self._ndim)
		self.A = np.eye(self._ndim)

	def set_obstacle(self, obs_name: str, obs_type: str, static: bool = False):
		self.set_goal(obs_name, obs_type, static)
	
	def update(self):
		self._update_eef() 	# update the eef position, orientation, and Jacobian

		# compute err as summation of inv quad distances to all objects
		distances = self.get_distances() # [n_obstacles, 3] 

		for dist in distances:
			d_ = np.linalg.norm(dist)
			
			if d_ > self.radius: continue

			n_ = -dist / d_ #[3,] 
			self.err += self._inv_quad_distance(n_, d_) # push away from the object
	

	def set_eef(self, eef_name, eef_type):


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
			get_jac(jacp=self.jac[:3], jacr=self.jac[3:]) 

		self._update_eef = _ue
	
	def get_distances(self):
		distances = np.zeros((len(self.obstacles), 3))
		for i, ob in enumerate(self.obstacles):
			distances[i] = ob['getter'](ob['id']).pos - self.eef_xpos
		
		return distances
		
	
	@classmethod
	def _inv_quad_distance(cls, n, d):
		return n / d**2
"""