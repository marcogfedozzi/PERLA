from babybotreprise.vision.types import DoGParams, GaborParams, GaussParams

import numpy as np
from numpy.typing import NDArray
import cv2 as cv

LOGPOLAR_VISION_PARAMS = {
	"eye_left":     {"width": 256, "height": 256, 'maxRadius': 128},
	"eye_right":    {"width": 256, "height": 256, 'maxRadius': 128},
}

#LOWRES_LOGPOLAR_VISION_PARAMS = {
#	"eye_left":     {"width": 64, "height": 64, 'maxRadius': 32},
#	"eye_right":    {"width": 64, "height": 64, 'maxRadius': 32},
#}

LOWRES_LOGPOLAR_VISION_PARAMS = {
	"eye_left":     {"width": 256, "height": 256, 'maxRadius': 128, 'logFraction': 0.125},
	"eye_right":    {"width": 256, "height": 256, 'maxRadius': 128, 'logFraction': 0.125},
}

LOWRES_VISION_PARAMS = {
	"eye_left":     {"width": 64, "height": 64},
	"eye_right":    {"width": 64, "height": 64},
}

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
	donwsample_iterations=4,
	threshold=0.05,
	n_salient_points=5,
	temperature=1e-4,
	params = GaussParams(
		kernel_size=45, # 15
		sigma=9, # 5
	)
)

	  
