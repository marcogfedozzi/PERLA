from babybotreprise.vision.types import DoGParams, GaborParams, GaussParams

import numpy as np
import logging

LOGPOLAR_VISION_PARAMS = {
	"eye_left":     {"width": 256, "height": 256, 'maxRadius': 128},
	"eye_right":    {"width": 256, "height": 256, 'maxRadius': 128},
}

LOWRES_LOGPOLAR_VISION_PARAMS = {
	"eye_left":     {"width": 64, "height": 64, 'maxRadius': 32, 'logFraction': 0.25},
	"eye_right":    {"width": 64, "height": 64, 'maxRadius': 32, 'logFraction': 0.25},
}

#LOWRES_LOGPOLAR_VISION_PARAMS = {
#	"eye_left":     {"width": 256, "height": 256, 'maxRadius': 128, 'logFraction': 0.25},
#	"eye_right":    {"width": 256, "height": 256, 'maxRadius': 128, 'logFraction': 0.25},
#}

LOWRES_VISION_PARAMS = {
	"eye_left":     {"width": 64, "height": 64},
	"eye_right":    {"width": 64, "height": 64},
}

from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS

NUM_THETAS = 8
CHROMA_PARAMS = dict(
	weight=1.0,
	params=DoGParams(
		kernel_size=15, # 15
		inner_sigma=1, # 1
		outer_sigma=5, # 5
	)
)

ORIENTATION_PARAMS = dict(
	weight=1.0, 
	params=GaborParams(
		kernel_size=21,
		sigma=1, # NOTE: roughly 1/5 of the size of the gaussian blur applied pre-V1SH 
		theta=[np.pi *i/NUM_THETAS for i in range(NUM_THETAS)],
		lambd=15, gamma=0.5, psi=np.pi/2)
)

MOTION_PARAMS = dict(
	weight=1.0
)

REC_SUPP_PARAMS = dict(
	params=DoGParams(
		kernel_size=7, # 75, #7,
		inner_sigma= 0.3, #  5, #0.3,
		outer_sigma= 1,#  25, #1,
	)
)
SALIENCY_SUPPRESSION_PARAMS = dict(
	downsample_iterations=4,
	threshold=0.05,
	n_salient_points=5,
	temperature=1e-4,
	params = GaussParams(
		kernel_size=45, # 15
		sigma=9, # 5
	)
)

	  
class VisionParams:
	def __init__(self, is_logpolar: bool, is_lowres: bool):
		self.is_logpolar = is_logpolar
		self.is_lowres = is_lowres

		self.chroma_params = CHROMA_PARAMS
		self.orientation_params = ORIENTATION_PARAMS
		self.motion_params = MOTION_PARAMS
		self.rec_supp_params = REC_SUPP_PARAMS
		self.saliency_suppression_params = SALIENCY_SUPPRESSION_PARAMS

		max_border_pad = max([c['params']['kernel_size'] for c in (self.chroma_params, self.orientation_params)])//2
		
		if self.is_logpolar:
			from mimoVision.vision import LogPolarVision
			self.vision_class = LogPolarVision
			if self.is_lowres:
				self.params = LOWRES_LOGPOLAR_VISION_PARAMS
			else:
				self.params = LOGPOLAR_VISION_PARAMS
		else:
			from mimoVision.vision import SimpleVision
			self.vision_class = SimpleVision
			if self.is_lowres:
				self.params = LOWRES_VISION_PARAMS
			else:
				self.params = DEFAULT_VISION_PARAMS
		
		s = self.params['eye_left']['height']
		for i in range(self.saliency_suppression_params['downsample_iterations']+1):
			if s < max_border_pad:
				logging.debug(f"Downsample iterations reduced to {i}")
				break
			s = s//2

		self.saliency_suppression_params['downsample_iterations'] = i-1
	
	@property
	def kernels_params(self):
		return {
			"chroma_params": self.chroma_params,
			"orientation_params": self.orientation_params,
			"motion_params": self.motion_params,
			"recurrent_suppression_params": self.rec_supp_params,
			"saliency_suppression_params": self.saliency_suppression_params
		}