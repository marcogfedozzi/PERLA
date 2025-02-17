import numpy as np
from numpy.typing import NDArray

# V1SH
import torch
from mimoEnv.envs import MIMoCustomEnv
import mimoEnv.utils as me_utils
from mimoVision.vision import LogPolarVision, SimpleVision

import babybotreprise as bbr
from babybotreprise.vision.utils import (
		LOGPOLAR_VISION_PARAMS, CHROMA_PARAMS, ORIENTATION_PARAMS, 
		MOTION_PARAMS, REC_SUPP_PARAMS, SALIENCY_SUPPRESSION_PARAMS,
)
from babybotreprise.control.timers import GeneratorTimer
from babybotreprise.control.utils import median_distanced

from collections import deque

from typing import Dict

import numpy as np
from numpy.typing import NDArray
import logging
import random


class TargetScheduler:
	
	def __init__(self, env: MIMoCustomEnv,
			period=None, dist_args=None, trigger_on_start=False):

		self._caller = GeneratorTimer()(env.data, period, dist_args, trigger_on_start=trigger_on_start)

		self.env = env

	def reset(self):
		self._caller.reset()

	def __call__(self, obs) -> NDArray | None:

		out = None

		if self._caller():
			out = self._exec(obs)
			self._caller.reset()

		self._update(obs)
		return out
	
	def _exec(self, obs) -> NDArray: 
		pass

	def _update(self, obs):
		pass


class AttentionTargetScheduler(TargetScheduler):
	def __init__(self, 
			env: MIMoCustomEnv, 
			period: float = None, dist_args: float = None,
			dominant_eye: str = "eye_left", 
			default_target: NDArray = np.array([0.2, 0.0, 0.25]),
			min_distance: float = 0.1,
			max_distance: float = 0.8,
			update_every_n_steps: int = 1,
			window_len: int = 10,
			window_persist: bool = False,
			head_eef_site_name: str = 'eef:head',
			chroma_params=CHROMA_PARAMS,
			orientation_params=ORIENTATION_PARAMS,
			motion_params=MOTION_PARAMS,
			recurrent_suppression_params=REC_SUPP_PARAMS,
			saliency_suppression_params=SALIENCY_SUPPRESSION_PARAMS,):
		
		super().__init__(env, period=period, dist_args=dist_args)
 

		device = "cuda" if torch.cuda.is_available() else "cpu"
		self.is_logpolar = env.VisionClass == LogPolarVision
		self.vision_params = env.vision_params
		self.default_target = me_utils.body_pos_to_world(self.env.data, default_target, self.env.model.body('upper_body').id)

		self.min_distance = min_distance
		self.max_distance = max_distance

		self.uens = update_every_n_steps
		self.n_steps = 0

		self.head_eef = head_eef_site_name


		assert dominant_eye in ["eye_left", "eye_right", "left", "right", "left_eye", "right_eye"], f"Invalid dominant eye: {dominant_eye}"

		self.dominant_eye = "eye_left" if "left" in dominant_eye else "eye_right"

		if self.is_logpolar:
			padding_mode = "toroidal"
		else:
			padding_mode = "replicate"
		
		# WARN: remember this is active when you'll start the learning process!
		torch.autograd.set_grad_enabled(False)
		
		self.v1hs = bbr.vision.V1SH(padding_mode=padding_mode,
						chroma_params=chroma_params,
						orientation_params=orientation_params,
						motion_params=motion_params,
						recurrent_suppression_params=recurrent_suppression_params,
						saliency_suppression_params=saliency_suppression_params,
						device=device,
						dtype=torch.half if device == "cuda" else torch.float32
		)
		# Attention Window

		self.attn_win = deque(maxlen=window_len)
		self.attn_win_persist = window_persist
		self.superimg = None

	
	def _exec(self, obs) -> NDArray:
		"""Use V1SH to find the most salient point in the dominant eye's view, then return its 3D position.
		
		This function returns a valid result only every 'period' seconds; otherwise returns None.
		"""

		# get the median value from the window
		if len(self.attn_win) == 0:
			return self.default_target
		else:
			point = median_distanced(np.array(self.attn_win), self.env.data.site(self.head_eef).xpos)
			#point = np.median(self.attn_win, axis=0) # median point along y axis

		if not self.attn_win_persist:
			# empty the window
			self.attn_win.clear()

		return point # [3,]

	def _bind_point(self, point: NDArray) -> NDArray:
		"""If the point is too close or too far from the head, return the closest valid point."""

		# Distance from target to between the eyes
		d = point - self.env.data.site(self.head_eef).xpos
		d_norm = np.linalg.norm(d)

		if d_norm < self.min_distance:
			return d / d_norm * self.min_distance + self.env.data.site(self.head_eef).xpos
	
		if d_norm > self.max_distance:
			return d / d_norm * self.max_distance + self.env.data.site(self.head_eef).xpos
		
		return point

	def _update(self, obs):
		"""Set te current observation as the previous image in the V1HS system."""
		
		img = obs[self.dominant_eye]

		if self.n_steps % self.uens != 0:
			self.v1hs.set_previous_image(img)
			self.n_steps += 1
			return

		out = self.v1hs(img)
		if out is not None:
			values, indexes, self.superimg = out

			# DEBUG
			print(f"Attn values {values}")

			# DEBUG
			if indexes.shape[0] > 0:
				_, point = self.env.vision.get_3D_point(indexes[0,0], indexes[0,1], self.dominant_eye)
				self.attn_win.append(point)
			
		self.v1hs.set_previous_image(img)
		

		self.n_steps = 1

class RandomTargetScheduler(TargetScheduler):
	def __init__(self, env: MIMoCustomEnv,
			offset: NDArray,
			polar_aperture: float, azimuth_aperture: float, radius: float,
			min_radius: float = 0.2, num_points: int = 1, seed: int | None = None,
			period: float = None, dist_args: float = None
			):		
		
		super().__init__(env, period=period, dist_args=dist_args)

		self.offset = offset
		self.poap 	= polar_aperture
		self.azap 	= azimuth_aperture
		self.r 		= radius
		self.MIN_RADIUS = min_radius
		self.N = num_points
		self.rng = np.random.default_rng(seed)

	
	def _exec(self, obs) -> NDArray:
		"""Return a random target within the workspace.
		The target is generated in the spherical segment starting from the center and with the 
		given aperture and radius.

		NOTE: remember axes orientation is x: front, y: left, z: up;
		
		This function returns a valid result only every 'period' seconds; otherwise returns None.
		"""

		point = np.zeros((self.N, 3), dtype=np.float64)

		# Generate random target
		polar = self.rng.uniform(-self.poap, self.poap, self.N)
		azimuth = self.rng.uniform(-self.azap+np.pi/2, self.azap+np.pi/2, self.N)
		radius = self.rng.uniform(self.MIN_RADIUS, self.r, self.N)


		# Convert to cartesian
		point[:, 0] = radius * np.sin(azimuth) * np.cos(polar)
		point[:, 1] = radius * np.sin(azimuth) * np.sin(polar)
		point[:, 2] = radius * np.cos(azimuth)

		point = me_utils.body_pos_to_world(self.env.data, point+self.offset, self.env.model.body('upper_body').id)

		return point


class RandAttnTargetScheduler(TargetScheduler):
	def __init__(self, env: MIMoCustomEnv, p: float,
			rand_params: Dict, attn_params: Dict,
			period: float = None, dist_args: float = None,
			):
		"""
		p: chance of generating a random target [0,1];
		"""

		assert 0 <= p <= 1, f"Invalid probability: {p}"

		super().__init__(env, period=period, dist_args=dist_args)

		self.p = p
		self.rand = RandomTargetScheduler(env, period=period, dist_args=dist_args, **rand_params)
		self.attn = AttentionTargetScheduler(env, period=period, dist_args=dist_args, **attn_params)

	def _exec(self, obs) -> NDArray:
		"""Return a random target within the workspace with probability p, otherwise return the most salient point.
		
		This function returns a valid result only every 'period' seconds; otherwise returns None.
		"""

		if np.random.rand() < self.p:
			return self.rand._exec(obs)
		else:
			return self.attn._exec(obs)
	
	def _update(self, obs):
		self.rand._update(obs)
		self.attn._update(obs)

class ComplexTargetScheduler(TargetScheduler):
	"""
	Complex target scheduler that can return:
	- a single target from the attention system, 
	- a single target from the random system,
	- N random targets from the random system,
	- the first target from the attention system and the rest from the random system.
	"""

	def __init__(self, env: MIMoCustomEnv, weights: NDArray | None, num_controllers: int,
			rand_params: Dict, attn_params: Dict, fixed_tgt = np.array([0.3, 0.0, 0.5]),
			period: float = None, dist_args: float = None, trigger_on_start=False
			):
		
		super().__init__(env, period=period, dist_args=dist_args, trigger_on_start=trigger_on_start)

		self.fixed_tgt_pos = fixed_tgt
		self._foos = [
			self._get_single_attention_target, 
			self._get_single_random_target, 
			self._get_multiple_random_targets, 
			self._get_first_attn_then_rand,
			self._get_fixed_target
		]

		assert weights is None or len(weights) == len(self._foos), "Invalid number of weights"
		self.weights = weights / np.sum(weights)
		self.num_controllers = num_controllers
		
		rand_params['num_points'] = num_controllers
		self.rand = RandomTargetScheduler(env, period=period, dist_args=dist_args, **rand_params)

		self.attn = AttentionTargetScheduler(env, period=period, dist_args=dist_args, **attn_params)


	def _exec(self, obs) -> NDArray:

		foo = random.choices(self._foos, weights=self.weights)[0]
		return foo(obs)

	def _update(self, obs):
		self.rand._update(obs)
		self.attn._update(obs)
	
	def _get_single_attention_target(self, obs) -> NDArray:
		"""Get a single target from the attention system and tile it to match the number of controllers."""

		logging.debug("Attention") # DEBUG

		return np.tile(self.attn._exec(obs), (self.num_controllers, 1))
	
	def _get_single_random_target(self, obs) -> NDArray:
		"""Get a single target from the random system and tile it to match the number of controllers."""

		logging.debug("Random") # DEBUG
		return np.tile(self.rand._exec(obs)[0], (self.num_controllers, 1)) # get only one point from the N generated
	
	def _get_multiple_random_targets(self, obs) -> NDArray:
		"""Get N random targets from the random system."""

		logging.debug("Multiple Random") # DEBUG
		return self.rand._exec(obs)
	
	def _get_first_attn_then_rand(self, obs) -> NDArray:
		"""Get the first target from the attention system and the rest from the random system."""

		logging.debug("Attn+Rand") # DEBUG
		out = np.zeros((self.num_controllers, 3), dtype=np.float64)
		out[0] = self.attn._exec(obs)
		out[1:] = self.rand._exec(obs)[1:]
		
		return out
	
	def _get_fixed_target(self, obs) -> NDArray:
		"""Get a fixed target."""

		logging.debug("Fixed")
		return np.tile(self.fixed_tgt_pos, (self.num_controllers, 1))
	
