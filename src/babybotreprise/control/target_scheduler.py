import numpy as np
from numpy.typing import NDArray

# V1SH
import torch
from mimoEnv.envs import MIMoCustomEnv
import mimoEnv.utils as me_utils
from mimoVision.vision import LogPolarVision

import babybotreprise as bbr
from babybotreprise.vision import V1SH
from babybotreprise.control.timers import GeneratorTimer
from babybotreprise.control.utils import median_distanced
from babybotreprise.control.frames import iFrame, ControllableFrame

from collections import deque

from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray
import logging
import random
from functools import partial



class TargetScheduler:
	
	def __init__(self, env: MIMoCustomEnv,
			period=None, dist_args=None, trigger_on_start=False):

		self._caller = GeneratorTimer()(env.data, period, dist_args, trigger_on_start=trigger_on_start)

		self.env = env

	def init(self, *args, **kwargs):
		"""Some target schedulers will need to be init after the original instantiation."""
		pass

	def reset(self):
		self._caller.reset()

	def __call__(self, *args, **kwargs) -> NDArray | None:

		out = None

		if self._caller():
			out = self._exec(*args, **kwargs)
			self._caller.reset()

		self._update(*args, **kwargs)
		return out
	
	def _exec(self, *args, **kwargs) -> NDArray: 
		pass

	def _update(self, *args, **kwargs):
		pass

	def is_attn(self):
		return False
	
	def is_rand(self):
		return False



class AttentionTargetScheduler(TargetScheduler):
	def __init__(self, 
			env: MIMoCustomEnv, 
			v1sh: V1SH,
			period: float = None, dist_args: float = None,
			dominant_eye: str = "eye_left", 
			default_target: NDArray = np.array([0.2, 0.0, 0.25]),
			min_distance: float = 0.1,
			max_distance: float = 0.8,
			update_every_n_steps: int = 1,
			window_len: int = 10,
			window_persist: bool = False,
			head_eef_site_name: str = 'eef:head',):
		
		super().__init__(env, period=period, dist_args=dist_args)
 
		self.is_logpolar = env.VisionClass == LogPolarVision
		self.vision_params = env.vision_params
		self.default_target = me_utils.body_pos_to_world(self.env.data, default_target, self.env.model.body('upper_body').id)

		self.min_distance = min_distance
		self.max_distance = max_distance

		self.uens = update_every_n_steps
		self.n_steps = 0

		self.head_eef = head_eef_site_name

		#assert dominant_eye in ["eye_left", "eye_right", "left", "right", "left_eye", "right_eye"], f"Invalid dominant eye: {dominant_eye}"

		self.dominant_eye = dominant_eye #"eye_left" if "left" in dominant_eye else "eye_right"

		if self.is_logpolar:
			padding_mode = "toroidal"
		else:
			padding_mode = "replicate"

		# ---- V1SH Filter ---- #

		self.v1hs = v1sh(
			padding_mode=padding_mode, 
			height=env.vision.height[self.dominant_eye], 
			width=env.vision.width[self.dominant_eye]
		)
		
		# ---- Attention Window ---- #

		self.attn_win = deque(maxlen=window_len)
		self.attn_win_persist = window_persist
		self.superimg = None

	
	def _exec(self, *args, **kwargs) -> NDArray:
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

	def _update(self, img_left, img_right):
		"""Set te current observation as the previous image in the V1HS system."""
		
		img = img_left if "left" in self.dominant_eye else img_right

		if self.n_steps % self.uens != 0:
			self.v1hs.set_previous_image(img)
			self.n_steps += 1
			return

		with torch.no_grad():
			# Filter the image
			out = self.v1hs(img)

		if out is not None:
			values, indexes, self.superimg = out

			logging.debug(f"Attn values {values}")

			if indexes.shape[0] > 0:
				_, point = self.env.vision.get_3D_point(indexes[0,0], indexes[0,1], self.dominant_eye)
				
				point = self._bind_point(point)

				self.attn_win.append(point)
			
		self.v1hs.set_previous_image(img)
		
		self.n_steps = 1
	
	def reset(self):
		super().reset()
		self.v1hs.reset()
		self.attn_win.clear()
		self.n_steps = 0
	
	def is_attn(self):
		return True

class RandomTargetScheduler(TargetScheduler):
	def __init__(self, env: MIMoCustomEnv,
			offset: NDArray,
			polar_aperture: float, azimuth_aperture: float, radius: float,
			min_radius: float = 0.2, num_points: int = 1, seed: int | None = None,
			period: float = None, dist_args: float = None, reference_body: float = "mimo_location"
			):		
		
		super().__init__(env, period=period, dist_args=dist_args)

		self.offset = offset
		self.poap 	= polar_aperture
		self.azap 	= azimuth_aperture
		self.r 		= radius
		self.MIN_RADIUS = min_radius
		self.N = num_points
		self.rng = np.random.default_rng(seed)
		self.reference_body = reference_body

	
	def _exec(self, *args) -> NDArray:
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

		#print('*'*10)
		#print(self.reference_body)
		#print(point+self.offset)
		point = me_utils.body_pos_to_world(self.env.data, point+self.offset, self.env.model.body(self.reference_body).id)
		#print(me_utils.get_body_position(self.env.data, self.env.model.body(self.reference_body).id))
		#print(me_utils.get_body_rotation(self.env.data, self.env.model.body(self.reference_body).id))
		#print(point)
		#print('*'*10)

		return point
	
	def is_rand(self):
		return True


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

	def _exec(self, *args, **kwargs) -> NDArray:
		"""Return a random target within the workspace with probability p, otherwise return the most salient point.
		
		This function returns a valid result only every 'period' seconds; otherwise returns None.
		"""

		if np.random.rand() < self.p:
			return self.rand._exec(*args, **kwargs)
		else:
			return self.attn._exec(*args, **kwargs)
	
	def _update(self, *args, **kwargs):
		self.rand._update(*args, **kwargs)
		self.attn._update(*args, **kwargs)
	
	def is_rand(self):
		return True
	
	def is_attn(self):
		return True

class ComplexTargetScheduler(TargetScheduler):
	"""
	Complex target scheduler that can return:
	- a single target from the attention system, 
	- a single target from the random system,
	- N random targets from the random system,
	- the first target from the attention system and the rest from the random system.
	"""

	def __init__(self, env: MIMoCustomEnv, weights: NDArray | None,
			rand_sched: RandomTargetScheduler, attn_sched: AttentionTargetScheduler, fixed_tgt = np.array([0.3, 0.0, 0.5]),
			period: float = None, dist_args: float = None, trigger_on_start=False, reference_body="upper_body"
			):
		
		super().__init__(env, period=period, dist_args=dist_args, trigger_on_start=trigger_on_start)


		self.fixed_tgt_pos = me_utils.body_pos_to_world(self.env.data, fixed_tgt, self.env.model.body(reference_body).id) if fixed_tgt is not None else None

		self._foos = [
			self._get_single_attention_target, 
			self._get_single_random_target, 
			self._get_multiple_random_targets, 
			self._get_first_attn_then_rand,
			self._get_fixed_target
		]

		assert weights is None or len(weights) == len(self._foos), "Invalid number of weights"
		self.weights = weights / np.sum(weights)
		self.num_controllers = None

		self.rand = partial(rand_sched, env=env, period=period, dist_args=dist_args)
		self.attn = partial(attn_sched, env=env, period=period, dist_args=dist_args)

		# Force to initialize the scheduler by passing the num_controllers
		# before doing anything with it 
		def _notinit(*args, **kwargs):
			raise NotImplementedError("Target scheduler not initialized")

		self._exec = _notinit
		self._update = _notinit

	def init(self, num_controllers: int):
		self.num_controllers = num_controllers
		self.rand = self.rand(num_points=self.num_controllers)
		self.attn = self.attn()
		self._exec = self._exec_init
		self._update = self._update_init


	def _exec_init(self, *args, **kwargs) -> NDArray:
		if self.num_controllers is None:
			raise RuntimeError("Target scheduler not initialized")

		foo = random.choices(self._foos, weights=self.weights)[0]
		return foo(*args, **kwargs)

	def _update_init(self, *args, **kwargs):
		if self.num_controllers is None:
			raise RuntimeError("Target scheduler not initialized")

		self.rand._update(*args, **kwargs)
		self.attn._update(*args, **kwargs)
	
	def _get_single_attention_target(self, *args, **kwargs) -> NDArray:
		"""Get a single target from the attention system and tile it to match the number of controllers."""

		logging.debug("Attention") # DEBUG

		return np.tile(self.attn._exec(*args, **kwargs), (self.num_controllers, 1))
	
	def _get_single_random_target(self, *args, **kwargs) -> NDArray:
		"""Get a single target from the random system and tile it to match the number of controllers."""

		logging.debug("Random") # DEBUG
		return np.tile(self.rand._exec(*args, **kwargs)[0], (self.num_controllers, 1)) # get only one point from the N generated
	
	def _get_multiple_random_targets(self, *args, **kwargs) -> NDArray:
		"""Get N random targets from the random system."""

		logging.debug("Multiple Random") # DEBUG
		return self.rand._exec(*args, **kwargs)
	
	def _get_first_attn_then_rand(self, *args, **kwargs) -> NDArray:
		"""Get the first target from the attention system and the rest from the random system."""

		logging.debug("Attn+Rand") # DEBUG
		out = np.zeros((self.num_controllers, 3), dtype=np.float64)
		out[0] = self.attn._exec(*args, **kwargs)
		out[1:] = self.rand._exec(*args, **kwargs)[1:]
		
		return out
	
	def _get_fixed_target(self, *args, **kwargs) -> NDArray:
		"""Get a fixed target."""

		logging.debug("Fixed")
		return np.tile(self.fixed_tgt_pos, (self.num_controllers, 1))
	
	def reset(self):
		super().reset()
		self.rand.reset()
		self.attn.reset()

	def is_attn(self):
		return self.weights[0] > 0 and all(w == 0 for w in self.weights[1:])
	
	def is_rand(self):
		return self.weights[1] > 0 and all(w == 0 for w in self.weights[:1] + self.weights[2:])

class MocapTargetScheduler(TargetScheduler):
	"""
	Return the xpos of a mocap body.

	This forces the target to lie on the origin of a (moving) frame, e.g. the controlled Toy.
	"""
	
	def __init__(self, env: MIMoCustomEnv, mocap_name: str,
			period: float = None, dist_args: float = None, trigger_on_start=False,
			*args, **kwargs
			):
		
		super().__init__(env=env, period=period, dist_args=dist_args, trigger_on_start=trigger_on_start)

		self.mocap = ControllableFrame(env, mocap_name) 
		self.num_controllers = None

		
	def init(self, num_controllers: int):
		self.num_controllers = num_controllers
	
	def _exec(self, *args, **kwargs):
		return np.tile(self.mocap.xpos, (self.num_controllers, 1))