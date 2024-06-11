import mimoEnv.envs
import mujoco
import mimoEnv

import numpy as np
from enum import Enum
import mimoEnv.utils as me_utils
import babybotreprise.control.utils as bb_utils

from math import ceil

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

	class GraspState(Enum):
		REST = 'rest'
		CLOSE = 'close'
		OPEN = 'open'

	STATES = GraspState

	def __init__(self, env: mimoEnv.envs.MIMoDummyEnv, body_name: str, 
				contact_force_threshold: float = 0.1, contact_disp_threshold: float = 0.003,
				contact_time_threshold: float = 0.5, close_velocity: float = 0.1, open_velocity: float = -0.1,
				rest_velocity_coef: float = 1.0):
		self.env = env
		self.body_name = body_name
		self.body_id = env.model.body(body_name).id
		self.contact_force_threshold = contact_force_threshold
		self.contact_disp_threshold = contact_disp_threshold
		self.contact_time_threshold = contact_time_threshold
		self.close_velocity = close_velocity
		self.open_velocity = open_velocity
		self.rest_velocity_coef = rest_velocity_coef

		_win_size = int(ceil(contact_time_threshold / self.env.model.opt.timestep))

		self.palm_contact_window = np.zeros(_win_size)
		self.back_contact_window = np.zeros(_win_size)
		self.fngr_contact_window = np.zeros(_win_size)

		# NOTE: assume regular structure of the hand where the fingers are the ONLY children of the palm

		# Get all actuated joints in the (hand) subtree

		fingers_indexes = bb_utils.IndexGetter(env.model)(root_body_id=self.body_id, include_root=False)

		self.jnt_ids = fingers_indexes['joint_ids']
		self.qpos_ids = fingers_indexes['q_ids']
		self.actuator_ids = fingers_indexes['actuator_ids']
		self.finger_ids = me_utils.get_child_bodies(env.model, self.body_id)[1:]

		# State
		self.state = self.STATES.REST

		# Rest pose
		self.rest_pose = np.zeros_like(self.jnt_ids)

	def store_rest_pose(self, finger_qpos=None):
		"""Take the curent joint configuration as the rest pose."""

		assert finger_qpos is None or len(finger_qpos) == len(self.qpos_ids), "Invalid finger_qpos shape"

		self.rest_pose = self.env.data.qpos[self.qpos_ids] if finger_qpos is None else finger_qpos

	def _get_joint_ranges(self, jnts):
		return self.env.model.jnt_range[jnts]
	
	def _update_contact_window(self, perp_force, force_window):
		avg_force = 0.0
		if len(perp_force) > 0:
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

		perp_fingers_forces = [abs(c[2][1]) for c in filter(
			lambda c: c[1] in self.finger_ids and np.linalg.norm(c[2]) > self.contact_force_threshold, 
			self.env.touch.get_contacts()
		)]

		## -- Update contact windows -- ##
		self.fngr_contact_window = self._update_contact_window(perp_fingers_forces, self.fngr_contact_window)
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
	
	def step(self):
		# Get only the contact sensors of the body
		self.state = self.update_state()
		
		ctrl = self.execute()

		return ctrl
	
	def execute(self):
		if self.state == self.STATES.CLOSE:
			ctrl = self._close_grasp()
		elif self.state == self.STATES.OPEN:
			ctrl = self._open_grasp()
		else:
			ctrl = self._rest()
		
		return ctrl
	
	def _close_grasp(self):
		"""Send velocity commands to finger actuators.
		NOTE: the this does not take care of stopping the fingers when they are in contact with an object, 
		as it is handled by the step function. 
		"""
		
		ctrl = np.zeros((self.env.model.nu), dtype=np.float64)
		ctrl[self.actuator_ids] = -self.close_velocity
		return ctrl

	def _open_grasp(self):
		
		ctrl = np.zeros((self.env.model.nu), dtype=np.float64)
		ctrl[self.actuator_ids] = +self.open_velocity
		return ctrl
	
	def _rest(self):
		"""Bring fingers back to the rest pose"""

		err = self.rest_pose - self.env.data.qpos[self.qpos_ids]
		vel = err * self.rest_velocity_coef
	
		ctrl = np.zeros((self.env.model.nu), dtype=np.float64)
		ctrl[self.actuator_ids] = vel

		return ctrl