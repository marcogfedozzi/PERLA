import os
import numpy as np
from numpy.typing import NDArray

from mimoEnv.envs.mimo_env import MIMoEnv, DEFAULT_PROPRIOCEPTION_PARAMS, SCENE_DIRECTORY
import mimoEnv.utils as me_utils
from mimoActuation.actuation import SpringDamperModel


from mimoTouch.touch import TrimeshTouch, Touch
from mimoVision.vision import SimpleVision, Vision
from mimoVestibular.vestibular import SimpleVestibular, Vestibular
from mimoProprioception.proprio import SimpleProprioception, Proprioception
from mimoEnv.envs.dummy import MIMoDummyEnv

from mimoEnv.envs.custom import MIMoCustomEnv, SELFBODY_XML, TOUCH_PARAMS
from mimoEnv.scene_composition import SceneComposer



import babybotreprise as bbr
from babybotreprise.control.params import BodyPose, ToysPath
from babybotreprise.control.frames import Frame
from typing import Optional, Dict
from contextlib import contextmanager


class MIMoToysEnv(MIMoCustomEnv):
	def __init__(self,
				 init_pose: str ="supine",
				 toys_path: Optional[str] = None,
				 frame_skip: int =1,
				 proprio_params=DEFAULT_PROPRIOCEPTION_PARAMS,
				 touch_params=TOUCH_PARAMS,
				 vision_params=None,
				 vestibular_params=None,
				 actuation_model=SpringDamperModel,
				 goals_in_observation=True,
				 done_active=True,
				 proprio_class=SimpleProprioception,
				 touch_class=TrimeshTouch,
				 vision_class=SimpleVision,
				 vestibular_class=SimpleVestibular,
				 MIMo_version="v1",
				 reset_after_every_object=False,
				 scene_params={},
				 is_toy_control_active=False,
				 toys_return_to_start_time=-1,
				 reference_body_name="mimo_location",
				 **kwargs,
	):
		
		self.ver = MIMo_version
		self.init_pose: BodyPose = bbr.control.params.body_poses.get_pose(init_pose)
		self.toys_path: ToysPath = bbr.control.params.toys_path.get_path(toys_path if toys_path else init_pose)

		self.scene_composer = SceneComposer(mimo_version=self.ver,
								init_mimo_pos=self.init_pose.init_xpos,
								init_mimo_quat=self.init_pose.init_xquat,
								locked_position=self.init_pose.locked,
								**scene_params)
		
		self.scene_data = self.scene_composer.make_scene()
		self.scene_composer.write_scene_file()

		super().__init__(self.scene_composer.output_scene_file,
				 self.init_pose.fixed_joint_posture,
				 frame_skip, proprio_params, touch_params, vision_params, vestibular_params,
				 actuation_model, goals_in_observation, done_active, proprio_class, touch_class,
				 vision_class, vestibular_class, **kwargs)

		# WARN: self.toy_ctrl needs to be reset before usage, as it is initialized
		# with num_toys=-1, as the scene file is not yet created at this point.
		self.toy_ctrl = bbr.control.AutonomousMocapControl(self, "toy_mocap", "toy_ctrl", 
											   num_toys=self.num_toys, time_between_motions=self.toys_path.time_between_motions,
											   offset_body=self.toys_path.offset_body, path_points=self.toys_path.points,
											   sample_toys_randomly=False,
											   return_to_init_time=toys_return_to_start_time,
											   toys_sample_limit=1 if reset_after_every_object else self.num_toys
											)
		
		self.reset_after_every_object = reset_after_every_object
		self._is_toy_control_active = is_toy_control_active
		if self._is_toy_control_active:
			self.toy_ctrl.start() # start the countdown

		self.ref_bname = reference_body_name
		self.ref_bid = me_utils.get_body_id(self.model, body_name=self.ref_bname)

		# ----- EEFs ----- #

		self.HEAD_SUBSET = ['head', 'left_eye', 'right_eye']		
		self.HAND_SUBSET = ["left_hand", "right_hand"]

		self.eefs = {h: Frame(self, f"eef:{h}", "site", heading=np.asarray([1, 0, 0])) for h in self.HEAD_SUBSET}
		self.eefs.update({h: Frame(self, f"eef:{h}", "site", heading=np.asarray([0, (-1)**('right' in h), 0])) for h in self.HAND_SUBSET})

	
	"""
	def reset_model(self):
		Generate a new random environment and reset the toys controller

		obs = super().reset_model()

		# WARN: cannot reset the env scene, I would need to reload the file
		# and probably re-initialize the env.
		# Look at: https://mujoco.readthedocs.io/en/stable/programming/modeledit.html
		# To see how to modify a scene at runtime in MuJoCo>=3.2.5

		# NOTE: this will silently restart the sampling if all toys are sampled at least once 
		#if self._is_toy_control_active:
		#	self.toy_ctrl.reset()

		return obs
	"""

	def _rel_xpos(self, xpos):
		return me_utils.world_pos_to_body(self.data, xpos, self.ref_bid).astype(np.float32)
	
	def _rel_xquat(self, xquat):
		return me_utils.world_quat_to_body(self.data, xquat, self.ref_bid).astype(np.float32)

	def step(self, action):
		"""
		Step the toys controller before the environment
		"""

		if self._is_toy_control_active:
			self.toy_ctrl.step()

		obs, reward, terminated, truncated, info = super().step(action)

		if self._is_toy_control_active:
			info["toy_id"] 		= np.atleast_1d(self.toy_ctrl.current_toy_num).astype(np.int32)
			info["toy_xpos"] 	= self._rel_xpos(self.toy_ctrl.toy_xpos)
			info["toy_xquat"] 	= self._rel_xquat(self.toy_ctrl.toy_xquat)
		else:
			info["toy_id"] 		= -np.ones((1), dtype=np.int32)
			info["toy_xpos"] 	= np.zeros(3, dtype=np.float32)
			info["toy_xquat"] 	= np.asarray([1, 0, 0, 0], dtype=np.float32)
		
		info.update(self.eef_pose)

		return obs, reward, terminated, truncated, info
	
	"""
	def is_truncated(self):
		return self.toy_ctrl.should_reset or super().is_truncated()
	"""
	
	@property
	def is_toy_control_active(self) -> bool:
		return self._is_toy_control_active

	@is_toy_control_active.setter
	def is_toy_control_active(self, value: bool):
		raise AttributeError("Cannot modify 'is_toy_control_active' attribute directly")

	@contextmanager
	def set_toy_control(self, value):
		# Save the current state
		original_state = self._is_toy_control_active
		# Deactivate toy control
		self._is_toy_control_active = value
		try:
			yield self
		finally:
			# Restore the original state
			self._is_toy_control_active = original_state

	@property
	def num_toys(self) -> int:
		return self.scene_composer.num_toys
	
	@property
	def num_sample_toys(self):
		return 1 if self.reset_after_every_object else self.num_toys
	
	@property
	def target_joint_posture(self):
		return self.init_pose.target_joint_posture
	
	@property
	def current_toy_num(self):
		return self.toy_ctrl.current_toy_num if self._is_toy_control_active else -1
	

	def sample_goal(self):
		""" A dummy function returning an empty array of shape (0,).

		Returns:
			numpy.ndarray: An empty size 0 array.
		"""
		return super().sample_goal().astype(np.float32)

	def get_achieved_goal(self):
		"""Dummy function returning an empty array with the same shape as the goal.

		Returns:
			numpy.ndarray: An empty size 0 array.
		"""
		return super().get_achieved_goal().astype(np.float32)
	
	def is_success(self, achieved_goal, desired_goal):
		"""Wrap in np.atleast_1d to ensure that the output is always an array"""
		return np.atleast_1d(self.toy_ctrl.is_done)
		#return np.atleast_1d(super().is_success(achieved_goal, desired_goal))
	
	def is_failure(self, achieved_goal, desired_goal):
		return np.atleast_1d(super().is_failure(achieved_goal, desired_goal))
	
	@property
	def eef_pose(self) -> Dict[str, Dict[str, NDArray]]:
		d = {f"eef_{k}_xpos": self._rel_xpos(v.xpos) for k, v in self.eefs.items()}
		d.update({f"eef_{k}_xquat": self._rel_xquat(v.xquat) for k, v in self.eefs.items()})
		return d
	
	@classmethod
	def split_keys(cls, d: Dict):
		
		orig_keys = []
		split_keys = []

		for k in d.keys():
			if k.startswith("eef"):
				orig_keys.append(k)
				s = k.split("_")
				split_keys.append((s[0], "_".join(s[1:-1]), s[-1]))
			if k.startswith("toy"):
				orig_keys.append(k)
				s = k.split("_")
				split_keys.append(tuple(s))

		return orig_keys, split_keys