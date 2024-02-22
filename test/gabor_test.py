import cv2 as cv
from typing import List, Dict
import numpy as np
import numpy as np
import cv2 as cv
from math import ceil

# NOTE:
# sigma must be ~7 time ksize when vertical or horizontal

KERNEL_SIZE = 3
NUM_THETAS = 8
N_DOG_RESIZE = 5

NUM_POINTS = 3

FILT_DOWNSIZE_PYR = False # whether to use pyrDown or pixel_max_resize to downsize the image before DoG filtering

SHOW_FILT = False
SHOW_GABOR = True

borderType = cv.BORDER_REPLICATE
# borderType = cv.BORDER_REFLECT

d = dict(
    ksize = [21,], # 10
    sigma = [1, 2, 3],
    theta = [2*np.pi *i/NUM_THETAS for i in range(NUM_THETAS)],
    #theta = [3*np.pi/4,], #np.pi/2
    lambd = [1, 5, 10, 15],
    gamma = [0.5, 1, 2],
    psi = [0, np.pi/2, np.pi,],
)

default_args = dict(
    ksize = 21  ,#7,
    sigma = None,#1,
    theta = 0, #-np.pi/4,
    lambd = 15  ,#1,
    gamma = 0.5  ,#0.5,
    psi = np.pi/2,
)   

def get_kernel(kernel_size=3):
    """
    Generate square kernel with 1 in the central spot, and the 
    sum of the other spots sums to -1.
    Each concentric ring around the center sums to a value of -1/(kernel_size//2)
    """
    
    k = np.ones((kernel_size, kernel_size), np.float32)
    for i in range(kernel_size//2):
        s = i
        e = kernel_size-i-1
        c = -1/(4*(kernel_size-1-2*i)*(kernel_size//2))
        k[s, s:e+1] = c
        k[e, s:e+1] = c
        k[s+1:e, s] = c
        k[s+1:e, e] = c

    return k

def draw_red_cross(img, max_index_tl, max_index_br, border_size=1):
    y1, x1 = max_index_tl
    y2, x2 = max_index_br
    
    #val = np.max(img[y1:y1+1, x1:x2+1])
    # xc = (x1+x2)//2
    # yc = (y1+y2)//2
    
    bs = border_size
    yc, xc = np.unravel_index(np.argmax(img[y1:y2+1, x1:x2+1], axis=None), img[y1:y2+1, x1:x2+1].shape)
    print(xc, x1, yc, y1)
    xc += x1
    yc += y1
    val = img[yc, xc]

    xtl = max(0, xc - bs)
    ytl = max(0, yc - bs)

    xbr = min(img.shape[1], xc + bs)
    ybr = min(img.shape[0], yc + bs)


    return (xtl, ytl), (xbr, ybr), val

def upsample_pos(x, upsample_scale):
    return (int(x * 2**upsample_scale), int((x+1)*2**(upsample_scale)-1))

def mark_best_n_points(filt, n, downsample_steps=0):
    filt_reszd = pixel_max_resize(filt, 2**downsample_steps)
    #filt_reszd = reduce_img(filt, downsample_steps)

    cv.imshow(f"resized filt", cv.normalize(filt_reszd, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))

    max_indexes = np.asarray(np.unravel_index(np.argpartition(filt_reszd, kth=-n, axis=None)[-n:], filt_reszd.shape)).T
    print(f"MAX indexes {max_indexes}")
    norm_filt = cv.normalize(filt, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)

    rects = []
    for max_index in max_indexes:
        y1, y2 = upsample_pos(max_index[0], downsample_steps)
        x1, x2 = upsample_pos(max_index[1], downsample_steps)
        print(f"MAX index {(y1,x1)}  {(y2,x2)}")

        rects.append(draw_red_cross(norm_filt, (y1,x1), (y2,x2), 0))

    norm_filt = cv.cvtColor(norm_filt, cv.COLOR_GRAY2BGR)
    for (xtl, ytl), (xbr, ybr), val in rects:
        print(val, (ytl, xtl), (ybr, xbr))

        cv.rectangle(norm_filt, (xtl, ytl), (xbr, ybr), (0, 0, int(val*255)), 2)
    
    return norm_filt

def dog(img, sigma1, sigma2):
    return cv.GaussianBlur(img, (ceil(7*sigma1), ceil(7*sigma1)), sigma1, borderType=borderType) \
            - cv.GaussianBlur(img, (ceil(7*sigma2), ceil(7*sigma2)), sigma2, borderType=borderType)

def hard_diff(img, kernel_size):
    k = get_kernel(kernel_size)
    return cv.filter2D(img, -1, k)

def pixel_max_resize(img, factor):
    if factor == 1: return img

    source_h, source_w = img.shape
    h, w = source_h // factor, source_w // factor
    return img.reshape(h,source_h // h,-1,source_w // w).swapaxes(1,2).reshape(h,w,-1).max(axis=2)

def reduce_img(img, factor):
    for _ in range(factor):
        img = cv.pyrDown(img, borderType=borderType)
    return img

def plot_image_and_kernel(img, kernel, shape):
    out = np.zeros((shape[0], shape[1]*2 + shape[1]//8, 3), dtype=np.uint8)
    img = mark_best_n_points(img, NUM_POINTS)

    out[:, :shape[1], :] = cv.normalize(
        cv.resize(
            img,
            dsize=img.shape[0:2], interpolation=cv.INTER_NEAREST),
        None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    
    out[:, -shape[1]:, :] = cv.normalize(
        cv.resize(
            cv.cvtColor(kernel, cv.COLOR_GRAY2BGR),
            dsize=img.shape[0:2], interpolation=cv.INTER_NEAREST),
        None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)

    return out

filtered_unresized_bank = []
filtered_bank           = []
saliency_bank           = []
saliency_ds_bank        = []
hard_saliency_bank      = []
hard_saliency_ds_bank   = []
kernel_bank             = []

def show_gabor(params: List[str], tmp_d: Dict, img, param_name: str = ''):
    last_call = len(params) == 0

    if last_call:

        _ttd = tmp_d.copy()
        
        if _ttd['lambd'] is None: _ttd['lambd'] = _ttd['ksize']
        if _ttd['sigma'] is None: _ttd['sigma'] = _ttd['ksize'] / 7

        _ttd['ksize'] = (_ttd['ksize'], _ttd['ksize'])

        #print(_ttd)

        kernel = cv.getGaborKernel(
            **_ttd,
            ktype=cv.CV_32F,
        )

        kernel_bank.append(kernel.copy())

        prt_t = f"{param_name}={tmp_d[param_name]}"
        
        if SHOW_GABOR:
            cv.imshow(f"gabor_{prt_t}", cv.normalize(kernel, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))
        if SHOW_FILT:
            _t = np.zeros((32,32,1))
            h, w = _t.shape[0:2]
            _t[h//2, w//2] = 1
            _t[4:12, 4:12] = 1
            dog_filt = dog(_t, _pos_sigma, _neg_sigma)
            cv.imshow(f"DoG", cv.normalize(dog_filt, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))

        filt = cv.filter2D(img, -1, kernel, borderType=borderType)

        filtered_unresized_bank.append(filt.copy())
        
        if SHOW_FILT:
            cv.imshow(f'filtered_{prt_t}', mark_best_n_points(filt, NUM_POINTS))

        ##########################################################
        ## DoG Filtering ##
        filtered_bank.append(filt)

        ds_ = []
        
        for i in range(N_DOG_RESIZE):
            filt = cv.pyrDown(filt) if FILT_DOWNSIZE_PYR else pixel_max_resize(filt, 2)
            filt = cv.normalize(filt, None, 0, 1, cv.NORM_MINMAX, cv.CV_32F)
            dog_filt = dog(filt, _pos_sigma, _neg_sigma)
            #dog_filt = cv.normalize(dog_filt, None, 0, 1, cv.NORM_MINMAX, cv.CV_32F)
            ds_.append(cv.resize(dog_filt, dsize=img.shape, interpolation=cv.INTER_NEAREST))

            if SHOW_FILT:
                print(f"[{i}]Max val {prt_t} filt {[np.max(filt)]}] DoG: [{np.max(dog_filt)}]")
                cv.imshow(f'DOG_filtered_DS{i}_{prt_t}', cv.normalize(
                    cv.resize(
                        mark_best_n_points(dog_filt, NUM_POINTS), dsize=img.shape, interpolation=cv.INTER_NEAREST),
                        None, 0, 255, cv.NORM_MINMAX, cv.CV_8U
                ))
                cv.imshow(f'filtered_DS{i}_{prt_t}', cv.normalize(
                    cv.resize(
                        mark_best_n_points(filt, NUM_POINTS), dsize=img.shape, interpolation=cv.INTER_NEAREST),
                        None, 0, 255, cv.NORM_MINMAX, cv.CV_8U
                ))
        
        saliency_bank.append(ds_)
        ### NOTE ###
        # Donwsampling is used to force the factor that the n points with the maximum values
        # are not too close to each other.


        ##########################################################
        ## Hard Difference filtering ##
        # Similar to DOG but with hard difference instead of soft Gaussian

        # hard_diff_filt = hard_diff(filt, KERNEL_SIZE)
        # #cv.imshow(f'hard_diff_filtered_{tmp_d}', cv.resize(mark_best_n_points(hard_diff_filt, NUM_POINTS), dsize=orig_size, interpolation=cv.INTER_NEAREST))
        # 
        # hard_filt_ds = reduce_img(hard_diff_filt, 2)
        # #cv.imshow(f'hard_diff_DS_filtered_{tmp_d}', cv.resize(mark_best_n_points(hard_filt_ds, NUM_POINTS), dsize=orig_size, interpolation=cv.INTER_NEAREST))
        # 
        # hard_saliency_bank.append(hard_diff_filt)
        # hard_saliency_ds_bank.append(hard_filt_ds)
        ##########################################################
        #if SHOW_FILT:
        #    cv.waitKey(0)
        return

    s = params[0]

    for val in d[s]:
        tmp_d[s] = val
        
        show_gabor(params[1:], tmp_d, img, s)



img = np.float32(cv.imread("keys.jpg", cv.IMREAD_GRAYSCALE)/255)
# img = np.float32(cv.imread("lines_0-25pi.png", cv.IMREAD_GRAYSCALE)/255)
# img = np.float32(cv.imread("lines_multi_dl_dt_ro_0-25pi.png", cv.IMREAD_GRAYSCALE)/255)
# img = np.float32(cv.imread("lines_dl_dt_do_0-25pi.png", cv.IMREAD_GRAYSCALE)/255)


print(np.min(img), np.max(img))

#img = cv.GaussianBlur(img, (21,21), 3, borderType=borderType)
img = cv.pyrDown(img, borderType=borderType)

cv.imshow('original', cv.normalize(img, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))

## Sombrero filtering
# TODO: find good values for sigma,
# take an image with stripes with same orientation except for one
# and see if is  focuses on the only different one
_pos_sigma = 0.3 #1
_neg_sigma = 1 #5
_somsize = 6*_neg_sigma+1

show_gabor(['theta','sigma'], default_args.copy(), img)

filtered_unresized_tot = np.mean(filtered_unresized_bank, axis=0)
filtered_tot = np.max(filtered_bank, axis=0)
saliency_per_param = np.mean(saliency_bank, axis=1)  # [num_params, img_height, img_width]
saliency_tot = np.max(saliency_per_param, axis=0)   # [img_height, img_width]

#cv.imshow(f'filtered_unrsd_tot',    cv.resize(mark_best_n_points(filtered_unresized_tot, NUM_POINTS), dsize=img.shape, interpolation=cv.INTER_NEAREST))
#cv.imshow(f'filtered_tot',          cv.resize(mark_best_n_points(filtered_tot, NUM_POINTS), dsize=img.shape, interpolation=cv.INTER_NEAREST))

# for i, (dog_img, kernel) in enumerate(zip(saliency_per_param, kernel_bank)):
#     cv.imshow(f'DOG_{i}',  cv.normalize(plot_image_and_kernel(dog_img, kernel, img.shape), None, 0, 255, cv.NORM_MINMAX, cv.CV_8U))

cv.imshow(f'DOG_filtered_tot', cv.resize(mark_best_n_points(saliency_tot, NUM_POINTS,3), dsize=img.shape, interpolation=cv.INTER_NEAREST))

#cv.imshow(f'filtered_unresized_tot', filtered_unresized_tot)
#cv.imshow(f'filtered_tot', filtered_tot)
#cv.imshow(f'DOG_filtered_tot', saliency_tot)
#cv.imshow(f'DOG_DS_filtered_tot', saliency_ds_tot)
#cv.imshow(f'hard_diff_filtered_tot', hard_saliency_tot)
#cv.imshow(f'hard_diff_DS_filtered_tot', hard_saliency_ds_tot)

cv.waitKey(0)
