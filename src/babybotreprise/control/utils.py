__all__ = ['IndexGetter', 'wxyz_to_rot_mat', 'median_distanced', 'argmedian']

import numpy as np
import mujoco

from typing import TypedDict
from numpy.typing import NDArray

import mimoEnv.utils as me_utils

from functools import partial

def argmedian(x):
  # WARN: only returns item the true median if x has odd len
  return np.argpartition(x, len(x) // 2)[len(x) // 2]

def median_distanced(x: NDArray, point: NDArray) -> float:
  """
  Return the "median-distanced" element of a list of point form a target point.

  The "median-distanced" element is the element whose distance to the target point 
  is the median of the distances of all elements to the target point.
  """

  dists = np.linalg.norm(x - point, axis=1)
  return x[argmedian(dists)]

def wxyz_to_rot_mat(q: NDArray):
	# q shape i [4] in (w, x, y, z) format
	w, x, y, z = q[0], q[1], q[2], q[3]
	R = np.array([
		[1 - 2*(y**2 + z**2), 2*(x*y - z*w),     	2*(x*z + y*w)],
		[2*(x*y + z*w),       1 - 2*(x**2 + z**2), 	2*(y*z - x*w)],
		[2*(x*z - y*w),       2*(y*z + x*w),       	1 - 2*(x**2 + y**2)]
	])
	return R

class JointGroup(TypedDict):
	joint_names: 	NDArray[np.str_]
	joint_ids: 		NDArray[np.int_]
	actuator_names: NDArray[np.str_]
	actuator_ids: 	NDArray[np.int_]
	dof_ids: 		NDArray[np.int_]
	q_ids: 			NDArray[np.int_]

class IndexGetter:
	SUBTREE_TYPES = [
		"arm", "arms", "arm_left", "left_arm", "arm_right", "right_arm", 
		"eyes", "eye", "eye_left", "left_eye", "eye_right", "right_eye", 
		"legs",
		"head", 
		"anything", "nothing", 
	] # TODO: add others
	
	def __init__(self, model: mujoco.MjModel):
		self.model = model 

	def __call__(self, 
			  subtree_type=None, root_body_id=None, joint_list=None, 
			  check_constraints: bool = True, include_root: bool = True) -> JointGroup | None:

		assert (subtree_type is not None) + (joint_list is not None) + (root_body_id is not None) == 1, \
			"Only one of subtree_type, joint_list or root_body_id must be provided"


		if subtree_type is not None:
			#assert subtree_type in self.SUBTREE_TYPES, f"Invalid subtree type: {subtree_type}, expected one of {self.SUBTREE_TYPES}"
			if not (subtree_type in self.SUBTREE_TYPES):
				# Silently ignore the wrong subtree type
				return None
			
			_filter = self._get_predef_filter(subtree_type)

		elif root_body_id is not None:
			_filter = self._get_subtree_filter(root_body_id, include_root)
		
		elif joint_list is not None:
			_filter = lambda j: j in joint_list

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
		
		joint_group: JointGroup = {
			'joint_names': np.array(joint_names),
			'joint_ids': np.array(joint_ids, dtype=np.int32), # address of actuated joints in jnt
			'actuator_names': np.array(actuator_names),
			'actuator_ids': np.array(actuator_ids, dtype=np.int32),
			'dof_ids': np.array(dof_ids, dtype=np.int32), # address of actuated joints in qvel
			'q_ids': np.array(q_ids, dtype=np.int32), # address of actuated joints in qpos
		}

		return joint_group
	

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
		if subtree_type in ["arm", "arms"]:
			return cls._joint_is_arm
		elif subtree_type in ["arm_left", "left_arm"] :
			return lambda j: cls._joint_is_arm(j, "left")
		elif subtree_type in ["arm_right", "right_arm"]:
			return lambda j: cls._joint_is_arm(j, "right")
		elif subtree_type in ["eye", "eyes"]:
			return cls._joint_is_eye
		elif subtree_type in ["eye_left", "left_eye"]:
			return partial(cls._joint_is_eye, side='left')
		elif subtree_type in ["eye_right", "right_eye"]:
			return partial(cls._joint_is_eye, side='right')
		elif subtree_type == "head":
			return partial(cls._joint_is_head, eyes=False)
		elif subtree_type == "anything":
			return cls._joint_is_anything
		elif subtree_type == "legs":
			return cls._joint_is_legs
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

	@classmethod
	def _joint_is_legs(cls, joint_name: str) -> bool:
		return joint_name.startswith("robot:") and \
			('hip' 	in joint_name or \
			#'left_hip' 		in joint_name or \
			'knee' 			in joint_name or \
			'foot' 			in joint_name or \
			'toes' 			in joint_name	)