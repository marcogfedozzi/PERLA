__all__ = ['Frame', 'ControllableFrame', 'OffsetFrame', 'MinOffsetFrame']

# This module contains the definition of *frames*, interfaces that hide the nature of MuJoCo
# objects to increase their polymorphism, enabling other components to access data of a frame
# without knowing whether it represents a geometry, object, site, or else.

import numpy as np
import mujoco

from numpy.typing import NDArray

import mimoEnv.envs.mimo_env as me
import mimoEnv.utils as me_utils

from functools import partial
from scipy.spatial.transform import Rotation as R

from abc import ABC
from perla.control.utils import wxyz_to_rot_mat

class iFrame(ABC):
	"""The highest level interface."""
	
	@property
	def xpos(self) -> NDArray: return None

	@property
	def xmat(self) -> NDArray: return None

	@property
	def xquat(self) -> NDArray: return None

	@property
	def jac(self) -> NDArray: return None
	
	@xpos.setter
	def xpos(self, value: NDArray): pass

	@xmat.setter
	def xmat(self, value: NDArray): pass

	@xquat.setter
	def xquat(self, value: NDArray): pass

	@jac.setter
	def jac(self, value: NDArray): pass

class StaticFrame(iFrame):
	"""A frame in space not necessarily connected to any physical object."""
	
	def __init__(self, xpos = None, xmat = None, xquat = None, jac = None, frame: iFrame = None):
		"""
		Initializes the object with optional parameters for position, matrix, quaternion, and Jacobian.

		Args:
			xpos (NDArray | None): The position array. Defaults to None.
			xmat (NDArray | None): The matrix array. Defaults to None.
			xquat (NDArray | None): The quaternion array. Defaults to None.
			jac (NDArray | None): The Jacobian array. Defaults to None.
			frame (iFrame): An instance of the iFrame class. If provided, the values of 
				xpos, xmat, xquat, and jac will be set based on the values of the frame object.
		"""

		if frame is not None:
			xpos 	= frame.xpos.copy()
			xmat 	= frame.xmat.copy()
			xquat 	= frame.xquat.copy()
			jac 	= frame.jac.copy()

		self.xpos: NDArray | None = xpos.copy() if xpos is not None else None
		if xmat is not None:
			self.xmat: NDArray | None = xmat.copy()
		if xquat is not None:
			self.xquat: NDArray | None = xquat.copy()
		self.jac: NDArray | None = jac.copy() if jac is not None else None
	
	@property
	def xpos(self) -> NDArray:
		return self._xpos
	@property
	def xmat(self) -> NDArray:
		return self._xmat
	@property
	def xquat(self) -> NDArray:
		return self._xquat
	@property
	def jac(self) -> NDArray:
		return self._jac
	
	@xpos.setter
	def xpos(self, value: NDArray):
		assert value.shape == (3,), f"Expected shape (3,), got {value.shape}"
		setattr(self, '_xpos', value)

	@xmat.setter
	def xmat(self, value: NDArray):
		assert value.shape == (3,3) or value.shape == (9,), f"Expected shape (3,3) or (9,), got {value.shape}"
		setattr(self, '_xmat', value.reshape(3,3))
		setattr(self, '_xquat', me_utils.quat_wfirst(R.from_matrix(value.reshape(3,3)).as_quat()))

	@xquat.setter
	def xquat(self, value: NDArray):
		assert value.shape == (4,), f"Expected shape (4,), got {value.shape}"
		setattr(self, '_xquat', value)
		setattr(self, '_xmat', R.from_quat(me_utils.quat_wlast(value)).as_matrix())

	@jac.setter
	def jac(self, value: NDArray):
		setattr(self, '_jac', value)

class Frame(iFrame):
	"""A frame representing an object in the simulation."""
	
	def __init__(self, env: me.MIMoEnv, name: str, ftype: str, heading: NDArray = np.asarray([1, 0, 0])):
		"""Initialization method.

		Args:
			env (MujocoEnv): the environment instance
			name (str): the name of the object referred to in the simulation
			ftype (str): the type of the object. One of ("site", "body", "ibody", "geom", "worldbody")
			heading (np.NDArray): a 3D vector representing the heading of this frame with respect to its own coordinate frame 
		"""
		
		self.env = env
		self.name = name
		self.ftype = ftype
		self.k = heading
		self._get_xpos, self._get_xmat, self._get_xquat, self._get_jac = self.frame_getter()
		self._jac = np.empty((6,self.env.model.nv), dtype=np.float64)

		self.is_static = True
	
	@property
	def xpos(self) -> NDArray:
		return self._get_xpos(self.name)
	@property
	def xmat(self) -> NDArray:
		return self._get_xmat(self.name).reshape(3,3)
	@property
	def xquat(self) -> NDArray:
		return self._get_xquat(self.name)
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
	@xquat.setter
	def xquat(self, value: NDArray):
		raise AttributeError("xquat is read-only")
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
			_get_xquat = lambda name : me_utils.quat_wfirst(R.from_matrix(env.data.site(name).xmat.reshape(3,3)).as_quat())
			_get_jac   = partial(mujoco.mj_jacSite,  m=env.model, d=env.data, site=int(env.model.site(self.name).id))
		elif ftype == 'body':
			_get_xpos  = lambda name : env.data.body(name).xpos
			_get_xmat  = lambda name : env.data.body(name).xmat
			_get_xquat = lambda name : env.data.body(name).xquat
			_get_jac   = partial(mujoco.mj_jacBody, m=env.model, d=env.data, body=int(env.model.body(self.name).id))
		elif ftype == 'ibody':
			_get_xpos  = lambda name : env.data.body(name).xipos
			_get_xmat  = lambda name : env.data.body(name).ximat
			_get_xquat = lambda name : me_utils.quat_wfirst(R.from_matrix(env.data.body(name).ximat.reshape(3,3)).as_quat())
			_get_jac   = partial(mujoco.mj_jacBodyCom, m=env.model, d=env.data, body=int(env.model.body(self.name).id))
		elif ftype == 'geom':
			_get_xpos  = lambda name : env.data.geom(name).xpos
			_get_xmat  = lambda name : env.data.geom(name).xmat
			_get_xquat = lambda name : me_utils.quat_wfirst(R.from_matrix(env.data.geom(name).xmat.reshape(3,3)).as_quat())
			_get_jac   = partial(mujoco.mj_jacGeom, m=env.model, d=env.data, geom=int(env.model.geom(self.name).id))
		elif ftype == 'worldbody':
			_get_xpos  = lambda name : env.data.body(name).xpos
			_get_xmat  = lambda name : env.data.body(name).xmat
			_get_xquat = lambda name : env.data.body(name).xquat
			_get_jac   = lambda *args, **kwargs: None # TODO: check if this works
		

		return _get_xpos, _get_xmat, _get_xquat, _get_jac

	def __copy__(self):
		return self.__class__(self.env, self.name, self.ftype, self.k)
	
	def static_copy(self):
		"""Returns a copy of the position of the frame, disconnected from the simulation object."""
		
		return StaticFrame(xpos=self.xpos, xmat=self.xmat, xquat=self.xquat, jac=self.jac)

class ControllableFrame(Frame):
	"""A frame representing a mocap body, and can therefore be moved."""

	def __init__(self, env: me.MIMoEnv, name: str, heading: NDArray = np.asarray([1, 0, 0])):
		self.body_id = env.model.body(name).id
		self.mocap_id = env.model.body_mocapid[self.body_id]

		assert self.mocap_id >= 0, f"Body <{name}> is not a mocap body"

		super().__init__(env, name, "body", heading)
		self.is_static = False

	@property
	def xpos(self) -> NDArray:
		return self.env.data.mocap_pos[self.mocap_id]

	@xpos.setter
	def xpos(self, xpos: NDArray):
		self.env.data.mocap_pos[self.mocap_id] = xpos

	@property
	def xmat(self) -> NDArray:
		#return self.env.data.xmat[self.body_id].reshape(3,3)
		# NOTE: passing from quaternion to rotation matrix is quite simple, we can use a lightweight function for that.
		return wxyz_to_rot_mat(self.env.data.mocap_quat[self.mocap_id])
	
	@xmat.setter
	def xmat(self, xmat: NDArray):
		# NOTE: passing from rotation matrix to quaternion is not obvious, so we use scipy's Rotation class to do it for us.
		self.env.data.mocap_quat[self.mocap_id] = me_utils.quat_wfirst(R.from_matrix(xmat.reshape(3,3)).as_quat())
	
	@property
	def xquat(self) -> NDArray:
		return self.env.data.mocap_quat[self.mocap_id]
	
	@xquat.setter
	def xquat(self, xquat: NDArray):
		self.env.data.mocap_quat[self.mocap_id] = xquat

class OffsetFrame(Frame):
	"""A utility frame whose pose if connected to, but not superimposed with, a simulation object.
	
	This is used to refer to a frame that should move with the original object, while keeping a fixed distance from it.
	"""

	def __init__(self, env: me.MIMoEnv, name: str, ftype: str, offset: NDArray, 
			  offset_in_world_coords: bool = False, keep_world_z: bool = False,
			  heading: NDArray = np.asarray([1, 0, 0])):
		super().__init__(env, name, ftype, heading)
		self.offset = offset
		self.owc = offset_in_world_coords

		self._get_offset = None

		if self.owc:
			self._get_offset = self._world_offset
		else:
			if keep_world_z:
				self._get_offset = self._local2world_keepz_offset
			else:
				self._get_offset = self._local2world_offset
	@property
	def xpos(self) -> NDArray:
		return self._get_xpos(self.name) + self._get_offset()
	
	def _local2world_keepz_offset(self):
		r = self._get_xmat(self.name).reshape(3,3).copy()

		r[2,:] = np.asarray([0, 0, 1])  # keep world z-axis
		r[:,2] = np.asarray([0, 0, 1])  # keep world z-axis
		r /= np.linalg.norm(r[:2,:2])  # normalize the rotation matrix
		return r.dot(self.offset)

	def _local2world_offset(self):
		return self._get_xmat(self.name).reshape(3,3).dot(self.offset)
	
	def _world_offset(self):
		return self.offset

class MinOffsetFrame(OffsetFrame):
	def __init__(self, env: me.MIMoEnv, name: str, ftype: str, offset: NDArray, 
			  heading: NDArray = np.asarray([1, 0, 0]),
			  min_z: float = 0.0,
			  ):
		super().__init__(env, name, ftype, offset, offset_in_world_coords=False, keep_world_z=False, heading=heading)

		self.min_z = min_z

	@property
	def xpos(self) -> NDArray:
		xpos = super().xpos
		xpos[2] = max(xpos[2], self.min_z)
		return xpos