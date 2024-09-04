
import time
import numpy as np
from collections import deque

# TODO: substitute all calls to time with env.data.time

class cTimer:
		def __init__(self, period: float):
			self.period = period
			self.T = period
			self.time = 0

		# Init the time the first time it is called
		def reset(self):
			self.time = time.time()

		def time_passed(self):
			return time.time() - self.time
		
		def time_passed_frac(self):
			return self.time_passed() / self.T
			
		def time_left(self):
			return self.T - (time.time() - self.time)
		
		def time_left_frac(self):
			return self.time_left() / self.T
			
		def __call__(self) -> bool:
			return self.time_left() <= 0
		
class cRandomTimer(cTimer):
	def __init__(self, period, pdf):
		self.pdf = pdf

		super().__init__(period)

	def reset(self):
		self.time = time.time()
		self.T = self.pdf()

class flagTimer(cTimer):
	def __init__(self, period):
		super().__init__(period)
		self.flag = False

	def __call__(self) -> bool:
		return self.flag and self.time_left() <= 0
	
	def on(self):
		self.flag = True
		self.reset()

	def off(self):
		self.flag = False
	

class GeneratorTimer:
	def __call__(self, period=None, dist_args=None):

		assert period is not None or dist_args is not None, "At least one between period and prob must be set."

		if dist_args is None or dist_args == {}:
			return cTimer(period)
		
		rng = np.random.default_rng()
	
		if 'lambda' in dist_args:
			pdf = lambda : rng.exponential(scale=dist_args['lambda'])
		
		else:
			assert period is not None, "a period is required"
		
			if 'a' in dist_args and 'b' in dist_args:
				pdf = lambda: period*rng.beta(a=dist_args['a'], b=dist_args['b'])

			elif 'a' in dist_args:
				pdf = lambda: period*rng.power(a=dist_args['a'])
			
			else:
				raise AttributeError(f"unknown distribution with parameters {dist_args}")
		
		return cRandomTimer(period=period, pdf=pdf)
	
class DeltaTimer:
	def __init__(self, maxlen=100):
		self.dt_win = deque(maxlen=maxlen)
		self.trigger_time = 0
	
	def reset(self):
		self.trigger_time = time.time()
	
	def step(self):
		self.dt_win.append(time.time() - self.trigger_time)
		self.trigger_time = time.time()
	
	@property
	def dt(self):
		return np.mean(self.dt_win)