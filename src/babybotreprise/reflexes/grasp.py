import mimoEnv.envs
import mujoco
import mimoEnv

import numpy as np
from enum import Enum
import mimoEnv.utils as me_utils
import babybotreprise.control.utils as bb_utils

from math import ceil

from functools import partial
from typing import Dict

class GraspReflex():
	"""
	State machine:

	step: check contact on indicated body (> than threshold). Keep track of time since beginning of contact.
		if timer > min_time and contact on palm -> close
		if timer > min_time and contact on backhand -> open

	Close:
		apply velocity to fingers until contact on fingers is detected
	Open:
		apply velocity on fingers until they are back to the initial (open) position
	"""

	class EGraspState(Enum):
		REST = 'rest'
		CLOSE = 'close'
		OPEN = 'open'

	class EHandType(Enum):
		V1 = 'V1'
		V2 = 'V2'

	STATES = EGraspState
	HANDTYPES = EHandType

	def __init__(self, env: mimoEnv.envs.MIMoDummyEnv, body_name: str, 
				contact_force_threshold: float = 0.1, contact_disp_threshold: float = 0.003,
				palm_contact_time_threshold: float = 0.5, back_contact_time_threshold: float | None = None, finger_contact_time_threshold: float | None = None,
				close_velocity: float = 0.1, open_velocity: float = -0.1,
				minimum_finger_contacts: int = 1,
				rest_velocity_coef: float = 1.0):
		self.env = env
		self.body_name = body_name
		self.body_id = env.model.body(body_name).id
		self.contact_force_threshold = contact_force_threshold
		self.contact_disp_threshold = contact_disp_threshold

		self.min_fngr_cnts = minimum_finger_contacts

		self.palm_contact_time_threshold = palm_contact_time_threshold
		self.back_contact_time_threshold = back_contact_time_threshold if back_contact_time_threshold is not None else palm_contact_time_threshold
		self.fngr_contact_time_threshold = finger_contact_time_threshold if finger_contact_time_threshold is not None else palm_contact_time_threshold
		
		_palm_win_size = int(ceil(self.palm_contact_time_threshold / self.env.model.opt.timestep))
		_back_win_size = int(ceil(self.back_contact_time_threshold / self.env.model.opt.timestep))
		_fngr_win_size = int(ceil(self.fngr_contact_time_threshold / self.env.model.opt.timestep))

		self.palm_contact_window = np.zeros(_palm_win_size)
		self.back_contact_window = np.zeros(_back_win_size)
		self.fngr_contact_window = np.zeros(_fngr_win_size)

		# NOTE: assume regular structure of the hand where the fingers are the ONLY children of the palm

		# Get all actuated joints in the (hand) subtree

		fingers_indexes = bb_utils.IndexGetter(env.model)(root_body_id=self.body_id, include_root=False)

		self.jnt_names = fingers_indexes['joint_names']
		self.jnt_ids = fingers_indexes['joint_ids']
		self.qpos_ids = fingers_indexes['q_ids']
		self.actuator_ids = fingers_indexes['actuator_ids']
		self.finger_ids = me_utils.get_child_bodies(env.model, self.body_id)[1:]

		# State
		self.state = self.STATES.REST

		# Hand type
		self._hand_type = self.HANDTYPES.V2 if len(self.actuator_ids) > 1 else self.HANDTYPES.V1

		# Rest pose
		self.rest_pose = np.zeros_like(self.jnt_ids)
		self.close_pose = np.zeros_like(self.jnt_ids)
		self.open_pose = np.zeros_like(self.jnt_ids)


		# Set velocities
		
		self.close_velocity = self._set_velocity(close_velocity, proportional=True)
		self.open_velocity = self._set_velocity(open_velocity)
		self.rest_velocity_coef = self._set_velocity(rest_velocity_coef)

		
	def _store_pose(self, finger_qpos: Dict | None = None):
		"""Take the curent joint configuration as the rest pose."""

		assert finger_qpos is None or len(finger_qpos) == len(self.qpos_ids), "Invalid finger_qpos shape"

		if finger_qpos is None:
			return self.env.data.qpos[self.qpos_ids]

		pose = np.zeros_like(self.qpos_ids, dtype=np.float64)
		
		# Double loop is suboptimal, but is the simplest to implement
		for n, q in finger_qpos.items():
			id = self.env.model.joint(n).qposadr[0]

			for j, qid in enumerate(self.qpos_ids):
				if qid == id:
					pose[j] = q
					break

		return pose

	def store_rest_pose(self, finger_qpos: Dict | None = None):
		self.rest_pose = self._store_pose(finger_qpos)
	
	def store_open_pose(self, finger_qpos: Dict | None = None):
		self.open_pose = self._store_pose(finger_qpos)
	
	def store_close_pose(self, finger_qpos: Dict | None = None):
		self.close_pose = self._store_pose(finger_qpos)

	def _get_joint_ranges(self, jnts):
		return self.env.model.jnt_range[jnts]
	
	def _update_contact_window(self, perp_force, force_window, min_contact_num=1):
		avg_force = 0.0
		if len(perp_force) >= min_contact_num:
			avg_force = np.amax(perp_force, axis=0)
	
		force_window = np.roll(force_window, -1)
		force_window[-1] = avg_force

		return force_window


	
	def update_state(self):
		hand_cnt = filter(lambda c: c[1] == self.body_id and np.linalg.norm(c[2]) > self.contact_force_threshold, self.env.touch.get_contacts())

		# 1. Are contacts on the palm or backhand?

		# NOTE: contacts on the palm are on the positive y-axis, contacts on the backhand are on the negative y-axis
		perp_palm_forces = []
		perp_back_forces = []
		for c in hand_cnt:
			c_rel_pos = self.env.touch.get_contact_position_relative(c[0], self.body_id)

			perp_push = c[2][1] # NOTE: push along Y axis is perp to skin
			
			# Add contact forces to the respective lists
			if c_rel_pos[1] > self.contact_disp_threshold:
				perp_palm_forces.append(-perp_push) # negative when pushing on palm
			elif c_rel_pos[1] < -self.contact_disp_threshold:
				perp_back_forces.append(perp_push) # positive when pushing on backhand

		perp_fingers_forces = []

		for c in filter(lambda c: c[1] in self.finger_ids and np.linalg.norm(c[2]) > self.contact_force_threshold, self.env.touch.get_contacts()):

			contact = self.env.data.contact[c[0]]
			body_id1 = self.env.model.geom(contact.geom1).bodyid.item()
			body_id2 = self.env.model.geom(contact.geom2).bodyid.item()

			# skip processing contact between fingers
			if body_id1 in self.finger_ids and body_id2 in self.finger_ids:
				continue

			perp_fingers_forces.append(abs(c[2][1]))


		## -- Update contact windows -- ##
		self.fngr_contact_window = self._update_contact_window(perp_fingers_forces, self.fngr_contact_window, self.min_fngr_cnts)
		self.back_contact_window = self._update_contact_window(perp_back_forces, 	self.back_contact_window)
		self.palm_contact_window = self._update_contact_window(perp_palm_forces, 	self.palm_contact_window)

		## -- Are the fingers in contact? -- ##
		if np.mean(self.fngr_contact_window) > self.contact_force_threshold: return self.STATES.REST

		## -- Is the backhand in contact? -- ##
		if np.mean(self.back_contact_window) > self.contact_force_threshold: return self.STATES.OPEN

		## -- Is the palm in contact? -- ##
		if np.mean(self.palm_contact_window) > self.contact_force_threshold: return self.STATES.CLOSE
		
		## -- No contact -- ##
		return self.STATES.REST
	
	def execute(self):
		if self.state == self.STATES.CLOSE:
			ctrl = self._close_grasp()
		elif self.state == self.STATES.OPEN:
			ctrl = self._open_grasp()
		elif self.state == self.STATES.REST:
			ctrl = self._rest()
		
		return ctrl
	
	def step(self, force_state = None):
		# Get only the contact sensors of the body
		if force_state is None:
			self.state = self.update_state()
		else:
			assert force_state in self.STATES, f"Invalid force_state: {force_state}, expected one of {self.STATES}"
			self.state = force_state
		
		ctrl = self.execute()

		return ctrl
	

	def _set_velocity(self, velocity, proportional=False):
	
		if self._hand_type == self.HANDTYPES.V1:
			return velocity
	
		# V2 hand, set proportional velocity to all actuators
		velocities = np.ones_like(self.env.data.qpos[self.actuator_ids]) * velocity # NOTE: inverted joint direction
	
		if proportional:
			for idx, name in enumerate(self.jnt_names):
				if "_side" in name:
					velocities[idx] *= 0.4
				if "_mf_" in name:
					velocities[idx] *= 0.8
				if "_lf_" in name:
					velocities[idx] *= 2.0
				if "distal" in name:
					velocities[idx] *= 0.6
				if "_th_" in name:
					velocities[idx] *= 0.4
	
		return velocities
	#
	# def _close_grasp(self):
	# 	"""Send velocity commands to finger actuators.
	# 	NOTE: the this does not take care of stopping the fingers when they are in contact with an object, 
	# 	as it is handled by the step function. 
	# 	"""
	# 	
	# 	ctrl = np.zeros((self.env.model.nu), dtype=np.float64)
	# 	ctrl[self.actuator_ids] = -self.close_velocity
	# 	return ctrl

	# def _open_grasp(self):
	# 	
	# 	ctrl = np.zeros((self.env.model.nu), dtype=np.float64)
	# 	ctrl[self.actuator_ids] = +self.open_velocity
	# 	return ctrl
	
	# def _rest(self):
	# 	"""Bring fingers back to the rest pose"""
	# 
	# 	err = self.rest_pose - self.env.data.qpos[self.qpos_ids]
	# 	vel = err * self.rest_velocity_coef
	# 
	# 	ctrl = np.zeros((self.env.model.nu), dtype=np.float64)
	# 	ctrl[self.actuator_ids] = vel
	# 
	# 	return ctrl
	
	def _reach_config(self, target_pose, vel):
		"""Reach the desired configuration"""
		err = target_pose - self.env.data.qpos[self.qpos_ids]
		des_vel = err * vel

		ctrl = np.zeros((self.env.model.nu), dtype=np.float64)

		ctrl[self.actuator_ids] = des_vel

		return ctrl

	def _rest(self):
		return self._reach_config(target_pose=self.rest_pose, vel=self.rest_velocity_coef)
	
	def _open_grasp(self):
		return self._reach_config(target_pose=self.open_pose, vel=self.open_velocity)
	
	def _close_grasp(self):
		return self._reach_config(target_pose=self.close_pose, vel=self.close_velocity)