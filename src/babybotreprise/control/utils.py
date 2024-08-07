__all__ = ['Frame']

import numpy as np
import mujoco

from typing import List, Tuple, Dict
from numpy.typing import NDArray

import mimoEnv.envs.mimo_env as me
import mimoEnv.utils as me_utils

from functools import partial

class Frame:
	def __init__(self, env: me.MIMoEnv, name: str, ftype: str, heading: NDArray = np.asarray([1, 0, 0])):
		self.env = env
		self.name = name
		self.ftype = ftype
		self.k = heading
		self._get_xpos, self._get_xmat, self._get_jac = self.frame_getter()
		self._jac = np.empty((6,self.env.model.nv), dtype=np.float64)

		self.is_static = True
	
	@property
	def xpos(self) -> NDArray:
		return self._get_xpos(self.name)
	@property
	def xmat(self) -> NDArray:
		return self._get_xmat(self.name)
	
	@property
	def jac(self) -> NDArray:
		self._get_jac(jacp=self._jac[:3], jacr=self._jac[3:])
		return self._jac
	
	@xpos.setter
	def xpos(self, value: NDArray):
		raise AttributeError("xpos is read-only")
	@xmat.setter
	def xmat(self, value: NDArray):
		raise AttributeError("xmat is read-only")
	@jac.setter
	def jac(self, value: NDArray):
		raise AttributeError("jac is read-only")
	
	def frame_getter(self):
		"""Returns a function that retrieves the frame of the given type and name from the environment.
		
		The function can be used to get the xpos, xmat, ... of the frame.
		"""

		env = self.env
		ftype = self.ftype

		if ftype == 'site':
			_get_xpos  = lambda name : env.data.site(name).xpos
			_get_xmat  = lambda name : env.data.site(name).xmat
			_get_jac   = partial(mujoco.mj_jacSite,  m=env.model, d=env.data, site=int(env.model.site(self.name).id))
		elif ftype == 'body':
			_get_xpos  = lambda name : env.data.body(name).xpos
			_get_xmat  = lambda name : env.data.body(name).xmat
			_get_jac   = partial(mujoco.mj_jacBody, m=env.model, d=env.data, body=int(env.model.body(self.name).id))
		elif ftype == 'ibody':
			_get_xpos  = lambda name : env.data.body(name).xipos
			_get_xmat  = lambda name : env.data.body(name).ximat
			_get_jac   = partial(mujoco.mj_jacBodyCom, m=env.model, d=env.data, body=int(env.model.body(self.name).id))
		elif ftype == 'geom':
			_get_xpos  = lambda name : env.data.geom(name).xpos
			_get_xmat  = lambda name : env.data.geom(name).xmat
			_get_jac   = partial(mujoco.mj_jacGeom, m=env.model, d=env.data, geom=int(env.model.geom(self.name).id))
		elif ftype == 'worldbody':
			_get_xpos  = lambda name : env.data.body(name).xpos
			_get_xmat  = lambda name : env.data.body(name).xmat
			_get_jac   = lambda *args, **kwargs: None # TODO: check if this works
		

		return _get_xpos, _get_xmat, _get_jac

class ControllableFrame(Frame):
	def __init__(self, env: me.MIMoEnv, name: str, ftype: str, heading: NDArray = np.asarray([1, 0, 0])):
		self.body_id = env.model.body(name).id
		self.mocap_id = env.model.body_mocapid[self.body_id]

		assert self.mocap_id >= 0, f"Body <{name}> is not a mocap body"

		super().__init__(env, name, ftype, heading)
		self.is_static = False

	@property
	def xpos(self) -> NDArray:
		return self.env.data.xpos[self.body_id]

	@xpos.setter
	def xpos(self, xpos: NDArray):
		self.env.data.mocap_pos[self.mocap_id] = xpos

	@property
	def xmat(self) -> NDArray:
		return self.env.data.xmat[self.body_id]
	
	@xmat.setter
	def xmat(self, xmat: NDArray):
		self.env.data.mocap_quat[self.mocap_id] = xmat


class IndexGetter:
	SUBTREE_TYPES = ["arm", "arm_left", "left_arm", "arm_right", "right_arm", "eye", "eye_left", "left_eye", "eye_right", "right_eye", "head", "anything", "nothing"] # TODO: add others
	
	def __init__(self, model: mujoco.MjModel):
		self.model = model 

	def __call__(self, subtree_type=None, root_body_id=None, check_constraints: bool = True, include_root: bool = True) -> Dict[str, NDArray]:
		
		assert subtree_type is not None or root_body_id is not None, "Either subtree_type or root_body_id must be provided"
		
		if subtree_type is not None:
			assert subtree_type in self.SUBTREE_TYPES, f"Invalid subtree type: {subtree_type}, expected one of {self.SUBTREE_TYPES}"
			_filter = self._get_predef_filter(subtree_type)

		elif root_body_id is not None:
			_filter = self._get_subtree_filter(root_body_id, include_root)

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

			if _filter(joint_name) and not (check_constraints and self.model.eq_active[constraint_id]):
				joint_names.append(joint_name)
				joint_ids.append(joint_id)

				actuator_names.append(actuator_name)
				actuator_ids.append(actuator_id)

				dof_ids.append(self.model.joint(joint_id).dofadr[0])
				q_ids.append(self.model.joint(joint_id).qposadr[0])
		
		return {
			'joint_names': np.array(joint_names),
			'joint_ids': np.array(joint_ids),
			'actuator_names': np.array(actuator_names),
			'actuator_ids': np.array(actuator_ids),
			'dof_ids': np.array(dof_ids),
			'q_ids': np.array(q_ids),
		}
	

	def _get_subtree_filter(self, root_body_id: str | int, include_root: bool) -> callable:
		root_body_id = self.model.body(root_body_id).id
		body_subtree = me_utils.get_child_bodies(self.model, root_body_id)
	
		if not include_root:
			body_subtree = body_subtree[1:]

		jnts = []
		for body in body_subtree:
			num_jnts = self.model.body(body).jntnum.item()
			frst_jnt = self.model.body(body).jntadr.item()
			jnts += [self.model.joint(frst_jnt + i).name for i in range(num_jnts)]
		
		def _is_in_subtree(joint_name: str) -> bool:
			return joint_name in jnts
	
		return _is_in_subtree
	
	@classmethod
	def _get_predef_filter(cls, subtree_type: str) -> callable:
		if subtree_type == "arm":
			return cls._joint_is_arm
		elif subtree_type in ["arm_left", "left_arm"] :
			return lambda j: cls._joint_is_arm(j, "left")
		elif subtree_type in ["arm_right", "right_arm"]:
			return lambda j: cls._joint_is_arm(j, "right")
		elif subtree_type == "eye":
			return cls._joint_is_eye
		elif subtree_type in ["eye_left", "left_eye"]:
			return partial(cls._joint_is_eye, side='left')
		elif subtree_type in ["eye_right", "right_eye"]:
			return partial(cls._joint_is_eye, side='right')
		elif subtree_type == "head":
			return partial(cls._joint_is_head, eyes=False)
		elif subtree_type == "anything":
			return cls._joint_is_anything
		elif subtree_type == "nothing":
			return cls._joint_is_nothing
		else:
			raise ValueError(f"Invalid subtree type: {subtree_type}, expected one of {cls.SUBTREE_TYPES}")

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
