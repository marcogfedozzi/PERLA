import cv2 as cv
from typing import List, Dict
import numpy as np
import numpy as np
import cv2 as cv

# NOTE:
# sigma must be ~7 time ksize when vertical or horizontal

NUM_POINTS = 5

d = dict(
    ksize = [10,],
    sigma = [1, 3, 5, 10],
    theta = [0, np.pi/4 , np.pi/2],
    lambd = [1, 5, 10, 15],
    gamma = [0.5, 1, 2],
    psi = [0, 45, 90],
)

# default_args = dict(
#     ksize = 21,#7,
#     sigma = 1,#1,
#     theta = 0,
#     lambd = 1,
#     gamma = 0.5,
#     psi = 0,
# )
default_args = dict(
    ksize = 10,#7,
    sigma = None,#1,
    theta = 0,#np.pi/4,
    lambd = None,
    gamma = 2,
    psi = np.pi/2,
)

def find_max_point(filt):
    max_index = np.unravel_index(np.argmax(filt), filt.shape)
    print(f"MAX value {filt[max_index]} == {np.max(filt)}")

    #max_index = np.argmax(filt)
    return max_index

def draw_red_box(img, max_index, border_size):
    y, x = max_index
    img_height, img_width = img.shape[:2]
    x1 = max(0, x - border_size)
    y1 = max(0, y - border_size)
    x2 = min(img_width - 1, x + border_size)
    y2 = min(img_height - 1, y + border_size)
    cv.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

def mark_best_n_points(filt, n):
    max_indexes = np.asarray(np.unravel_index(np.argpartition(filt, kth=-n, axis=None)[-n:], filt.shape)).T

    norm_filt = cv.normalize(filt, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    norm_filt = cv.cvtColor(norm_filt, cv.COLOR_GRAY2BGR)
    for max_index in max_indexes:
        draw_red_box(norm_filt, max_index, 0)
    
    return norm_filt

def dog(img, sigma1, sigma2):
    return cv.GaussianBlur(img, (7*sigma1, 7*sigma1), sigma1) - cv.GaussianBlur(img, (7*sigma2, 7*sigma2), sigma2)


def show_gabor(params: List[str], tmp_d: Dict, img):
    last_call = len(params) == 0

    if last_call:

        _ttd = tmp_d.copy()
        
        if _ttd['lambd'] is None: _ttd['lambd'] = _ttd['ksize']
        if _ttd['sigma'] is None: _ttd['sigma'] = _ttd['ksize'] / 7

        _ttd['ksize'] = (_ttd['ksize'], _ttd['ksize'])


        print(_ttd)

        kernel = cv.getGaborKernel(
            **_ttd,
            ktype=cv.CV_32F,
        )
        cv.imshow(f"gabor_{tmp_d}", cv.normalize(kernel, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))
        print(f"kernel {np.min(kernel)} {np.max(kernel)}")

        filt = cv.filter2D(img, -1, kernel)


        cv.imshow(f'filtered_{tmp_d}', mark_best_n_points(filt, NUM_POINTS))

        dog_filt = dog(filt, _pos_sigma, _neg_sigma)
        cv.imshow(f'DOG_filtered_{tmp_d}', mark_best_n_points(dog_filt, NUM_POINTS))
        
        ### NOTE ###
        # Donwsampling is used to force the factor that the n points with the maximum values
        # are not too close to each other.

        # downsample filt of a factor of 4
        dog_filt_ds = dog_filt[::4, ::4]
        cv.imshow(f'DOG_DS_filtered_{tmp_d}', mark_best_n_points(dog_filt_ds, NUM_POINTS))



        cv.waitKey(0)
        return

    s = params[0]


    for val in d[s]:
        tmp_d[s] = val

        show_gabor(params[1:], tmp_d, img)



#img = np.float32(cv.imread("toys.jpg", cv.IMREAD_GRAYSCALE)//255)
img = np.float32(cv.imread("toys.jpg", cv.IMREAD_GRAYSCALE)/255)


print(np.min(img), np.max(img))

#img = cv.normalize(np.float32(cv.GaussianBlur(img, (21,21), 3)), None, 0, 1, cv.NORM_MINMAX)
img = cv.GaussianBlur(img, (21,21), 3)
#img = cv.pyrDown(img)

#print(np.min(img), np.max(img))

cv.imshow('original', cv.normalize(img, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))

## Sombrero filtering
# TODO: find good values for sigma,
# take an image with stripes with same orientation except for one
# and see if is focuses on the only different one
_pos_sigma = 7
_neg_sigma = 35
_somsize = 6*_neg_sigma+1


# pos = cv.sepFilter2D(np.float32(img)/255, -1, cv.getGaussianKernel(ksize=_somsize, sigma=_pos_sigma), cv.getGaussianKernel(ksize=_somsize, sigma=_pos_sigma))
# neg = cv.sepFilter2D(np.float32(img)/255, -1, cv.getGaussianKernel(ksize=_somsize, sigma=_neg_sigma), cv.getGaussianKernel(ksize=_somsize, sigma=_neg_sigma))
# cv.imshow(f"pos", cv.normalize(pos, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))
# cv.imshow(f"neg", cv.normalize(neg, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))
# sombrero = pos - neg
# #antisomb = neg - pos
# cv.imshow(f"sombrero", cv.normalize(sombrero, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))
# #cv.imshow(f"antisombrero", cv.normalize(antisomb, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))

show_gabor(['ksize'], default_args.copy(), img)