from babybotreprise.vision.types import DoGParams, GaborParams, GaussParams

import numpy as np
from numpy.typing import NDArray
import cv2 as cv

LOGPOLAR_VISION_PARAMS = {
	"eye_left":     {"width": 256, "height": 256, 'maxRadius': 128}, #, 'logFraction': 0.125},
	"eye_right":    {"width": 256, "height": 256, 'maxRadius': 128},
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


def show_rectangles(img: NDArray, indexes: NDArray, border_len=3, values: NDArray | np.float64 = 0.0,):

	# remember OpenCV defines points in the format [cols, rows], [x,y]
	# but images are accessed [row, col], [y, x]


	img = img.copy()
	indexes = np.atleast_2d(indexes)
	w, h = img.shape[:2]

	for idx in indexes:
		x, y = idx

		if y < -2 or y > img.shape[1] + 2 or x < -2 or x > img.shape[0] + 2:
			continue

		cv.rectangle(img, (max(0, x-border_len), max(0, y-border_len)), (min(x+border_len, img.shape[0]), min(y+border_len, img.shape[1])), (255,255,255), 1)
		
		img[max(y-2, 0):min(y+2, img.shape[0]), max(x-1, 0):min(x+1, img.shape[1])] = [200,200,200]
		img[max(y-1, 0):min(y+1, img.shape[0]), max(x-2, 0):min(x+2, img.shape[1])] = [200,200,200]
		cv.rectangle(img, (max(0, x-1), max(0, y-1)), (min(x+1, img.shape[1]), min(y+1, img.shape[0])), (255,255,255), 2)
	
	# draw a cross in the center of the image
	cv.line(img, (img.shape[1]//2, img.shape[0]//2-10), (img.shape[1]//2, img.shape[0]//2+10), (255,255,255), 2)
	cv.line(img, (img.shape[1]//2-10, img.shape[0]//2), (img.shape[1]//2+10, img.shape[0]//2), (255,255,255), 2)


	cv.imshow("rectangles", cv.cvtColor(img, cv.COLOR_RGB2BGR))
	cv.waitKey(1)
	  
