import numpy as np
from numpy.typing import NDArray

import mimoEnv.utils as me_utils
from mimoActuation.actuation import SpringDamperModel

from mimoTouch.touch import TrimeshTouch
from mimoVision.vision import SimpleVision
from mimoVestibular.vestibular import SimpleVestibular
from mimoProprioception.proprio import SimpleProprioception

from mimoEnv.envs.custom import MIMoCustomEnv
from mimoEnv.scene_composition import SceneComposer
from perla.control import AutonomousMocapControl as AMCtrl


from perla.control.params import BodyPose
from perla.control.frames import Frame
from typing import Dict, List
from contextlib import contextmanager

class MIMoToysEnv(MIMoCustomEnv):
	"""The default MIMo environment to be used for data collection.

	At initialization it generates a random scene file and loads its XML.
	At each step it calls the update on the toy controller
	
	"""
	
	def __init__(self,
				 init_pose: BodyPose,

				 vision_params: Dict,
				 proprio_params: Dict,
				 scene_composer: SceneComposer,
				 toy_controller: AMCtrl,
				 touch_params: Dict,

				 frame_skip: int = 1,

				 vestibular_params=None,
				 actuation_model=SpringDamperModel,
				 vision_class=SimpleVision,
				 goals_in_observation=True,
				 done_active=True,
				 proprio_class=SimpleProprioception,
				 touch_class=TrimeshTouch,
				 vestibular_class=SimpleVestibular,
				 MIMo_version="v1",
				 reset_after_every_object=False,
				 is_toy_control_active=False,
				 reference_body_name="mimo_location",
				 **kwargs,
	):
		
		self.ver = MIMo_version
		self.init_pose: BodyPose = init_pose

		self.scene_composer: SceneComposer = scene_composer
		
		self.scene_data = self.scene_composer.make_scene()
		self.scene_composer.write_scene_file()


		super().__init__(self.scene_composer.output_scene_file,
				 self.init_pose.fixed_joint_posture,
				 frame_skip, proprio_params, touch_params, vision_params, vestibular_params,
				 actuation_model, goals_in_observation, done_active, proprio_class, touch_class,
				 vision_class, vestibular_class, **kwargs)

		# WARN: self.toy_ctrl needs to be reset before usage, as it is initialized
		# with num_toys=-1, as the scene file is not yet created at this point.
		self.toy_ctrl: AMCtrl = toy_controller(env=self, num_toys=self.num_toys,
									toys_sample_limit=1 if reset_after_every_object else self.num_toys
								)
		
		self.reset_after_every_object = reset_after_every_object
		self._is_toy_control_active = is_toy_control_active

		self.ref_bname = reference_body_name
		self.ref_bid = me_utils.get_body_id(self.model, body_name=self.ref_bname)

		# ----- EEFs ----- #

		self.HEAD_SUBSET = ['head', 'left_eye', 'right_eye']		
		self.HAND_SUBSET = ["left_hand", "right_hand"]

		self.eefs = {h: Frame(self, f"eef:{h}", "site", heading=np.asarray([1, 0, 0])) for h in self.HEAD_SUBSET}
		self.eefs.update({h: Frame(self, f"eef:{h}", "site", heading=np.asarray([0, (-1)**('right' in h), 0])) for h in self.HAND_SUBSET})

		# actuation, limit, torque, velocity
		#self.proprio_params["components"]
		self.component_lens = {
			"actuation": len(self.actuation_model.observations().flatten()),
			"limit": len(self.proprioception.joint_limits),
			"qpos": len(self.proprioception.joint_qpos),
			"torque": len(self.proprioception.joint_qpos),
			"velocity": len(self.proprioception.joint_qvel)
		}

		self._proprio_components = sorted(["qpos"] + self.proprio_params["components"])


	def _rel_xpos(self, xpos):
		"""Return a position relative to the reference body of this environment"""

		return me_utils.world_pos_to_body(self.data, xpos, self.ref_bid).astype(np.float32)
	
	def _rel_xquat(self, xquat):
		"""Return a quaternion orientation relative to the reference body of this environment"""

		return me_utils.world_quat_to_body(self.data, xquat, self.ref_bid).astype(np.float32)
	

	def split_proprioception(self, proprio, components: List[str] | None = None):
		"""An utility that can be used to split the proprioception array into its components."""

		components = components if components is not None else self._proprio_components

		split_proprio = {}

		idx = 0

		for k in self.component_lens:
			if k in components:
				split_proprio[k] = proprio[idx:idx+self.component_lens[k]]
				idx += self.component_lens[k]
		
		return split_proprio


	def step(self, action):
		"""
		Step the toys controller before the environment.

		Args:
			action (np.NDArray): the control signal to step the environment.

		Returns:
			obs (np.NDArray): the observation coming from the state after the transition induced by `action`
			reward (float): the reward for the transition
			terminated (bool): whether the transition lead to the final state
			truncated (bool): whether the environment has been stopped
			info (dict): a dictionary with auxiliary informations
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

	def close(self):
		"""Perform cleanup of temporary files if necessary."""
		self.scene_composer.close()
		super().close()

	def reset(self, *, seed = None, options = None):
		"""Reset the environment, potentially passing a new random seed."""

		self.toy_ctrl.reset()
		if self._is_toy_control_active:
			self.toy_ctrl.reset() # start the countdown
		return super().reset(seed=seed, options=options)