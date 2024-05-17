import torch
import gymnasium as gym
import time
import numpy as np
from numpy.typing import NDArray
import mimoEnv
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import LogPolarVision, SimpleVision
import os
from cv2 import (imshow, waitKey, warpPolar,
                 cvtColor, COLOR_RGB2BGR,
                 WARP_INVERSE_MAP, WARP_POLAR_LOG, WARP_FILL_OUTLIERS,
                 INTER_NEAREST)
import cv2 as cv

import babybotreprise as bbr
from babybotreprise.vision.types import DoGParams, GaborParams, GaussParams
from math import ceil

#torch.backends.cudnn.benchmark = True # see [1]
#torch.set_float32_matmul_precision('high')

device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "explore_scene.xml")

# NOTE: it makes more sense to downsample by treating the logpolar image as cartesian instead og
# modifying the logFraction, as this more closely reflects the different receptive field of
# cells in the visual cortex... I think.
# logFraction reflects the compression of the cartesian image along the radial axis.
LOGPOLAR_VISION_PARAMS = {
    "eye_left":     {"width": 256, "height": 256, 'maxRadius': 128}, #, 'logFraction': 0.125},
    "eye_right":    {"width": 256, "height": 256, 'maxRadius': 128},
}

NUM_THETAS = 4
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

def show_img(img, num=0, text="img"):
    imshow(f'{text}-{num}', cvtColor((img*255).astype(np.uint8), COLOR_RGB2BGR))

def show_eye(obs, left=True):
    eye = 'left' if left else 'right'

    lpcart = warpPolar(obs[f'eye_{eye}'], (256, 256), (128, 128), 128, 
                       WARP_INVERSE_MAP+WARP_POLAR_LOG+WARP_FILL_OUTLIERS+INTER_NEAREST)

    imshow(f'eye_{eye}_lp', cvtColor(obs[f'eye_{eye}'], COLOR_RGB2BGR))
    imshow(f'eye_{eye}_cart', 
        cvtColor(lpcart, COLOR_RGB2BGR)
    )

    return lpcart

def show_rectangles(img: NDArray, values: NDArray, indexes: NDArray, border_len=3):
    img = img.copy()

    for idx in indexes:
        x, y = idx
        cv.rectangle(img, (max(0, x-border_len), max(0, y-border_len)), (min(x+border_len, img.shape[0]), min(y+border_len, img.shape[1])), (255,255,255), 1)
        
        img[max(y-2, 0):min(y+2, img.shape[0]), max(x-1, 0):min(x+1, img.shape[1])] = [200,200,200]
        img[max(y-1, 0):min(y+1, img.shape[0]), max(x-2, 0):min(x+2, img.shape[1])] = [200,200,200]
        cv.rectangle(img, (max(0, x-1), max(0, y-1)), (min(x+1, img.shape[1]), min(y+1, img.shape[0])), (255,255,255), 2)

    imshow("rectangles", cv.cvtColor(img, cv.COLOR_RGB2BGR))

def show_chroma(img, num = 0, text="chroma"):
    h, w, c = img.shape

    img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]

    n_rows = 2
    n_cols = 4

    new_img = np.zeros((n_rows*h, n_cols*w, 1), dtype=np.uint8)

    for i in range(0,n_rows,2):
        for j in range(n_cols):
            new_img[i*h:(i+1)*h, j*w:(j+1)*w, 0] = (img[..., j]*255).astype(np.uint8)
            new_img[(i+1)*h:(i+2)*h, j*w:(j+1)*w, 0] = ((1-img[..., j])*255).astype(np.uint8)

    imshow(f'{text}-{num}', new_img)

def show_orientation(img, num = 0, text='orientation'):

    h, w, c = img.shape
    img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]

    if c == 1:
        imshow(f'orientation-{num}', (img[:, :, 0]*255).astype(np.uint8))
        return

    n_cols = 4
    n_rows = 2*ceil(c/n_cols)

    new_img = np.zeros((n_rows*h, n_cols*w, 1), dtype=np.uint8)

    for i in range(0,n_rows,2):
        for j in range(n_cols):
            if i*n_rows//2+j >= c:
                break
            new_img[i*h:(i+1)*h, j*w:(j+1)*w, 0] = (img[:, :, i//2*n_cols+j]*255).astype(np.uint8)
            
            new_img[(i+1)*h:(i+2)*h, j*w:(j+1)*w, 0] = ((1-img[:, :, i//2*n_cols+j])*255).astype(np.uint8)

    imshow(f'{text}-{num}', new_img)

def show_motion(img, num=0, text='motion'):
    img = (img + 1)/2
    imshow(f'{text}-{num}', cvtColor((img*255).astype(np.uint8), COLOR_RGB2BGR))


IS_LOGPOLAR = True 

def main():
    """ Creates the environment and takes 200 time steps. MIMo takes no actions.
    The environment is rendered to an interactive window.
    """
    torch.autograd.set_grad_enabled(False)

    if IS_LOGPOLAR:
        VISION_PARAMS = LOGPOLAR_VISION_PARAMS
        padding_mode = "toroidal"
        vision_class = LogPolarVision
        print("Using logpolar vision")
    else:
        VISION_PARAMS = DEFAULT_VISION_PARAMS
        padding_mode = "replicate"
        vision_class = SimpleVision

    output_images = False

    #env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, vision_params=VISION_PARAMS, vision_class=vision_class, render_mode="rgb_array")
    env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, vision_params=VISION_PARAMS, vision_class=vision_class, render_mode="human")

    max_steps = 5000 # 20000

    _ = env.reset()

    v1hs = bbr.vision.V1HS(padding_mode=padding_mode,
                        chroma_params=CHROMA_PARAMS,
                        orientation_params=ORIENTATION_PARAMS,
                        motion_params=MOTION_PARAMS,
                        recurrent_suppression_params=REC_SUPP_PARAMS,
                        saliency_suppression_params=SALIENCY_SUPPRESSION_PARAMS,
                        device=device,
                        dtype=torch.half if device == "cuda" else torch.float32,
                        output_images=output_images
    )

    start = time.time()
    
    for step in range(max_steps):
        action = np.zeros(env.action_space.shape)
        obs, reward, done, trunc, info = env.step(action)
        env.render()


        # TODO: add gaussian blur to image in infant model before filtering it 

        
        img = obs['eye_left']


        if output_images:
            multiscale_bank, multiscale_img, superimg = v1hs(img)
        else:
            values, indexes, superimg = v1hs(img)
            # print(values, indexes)
            show_rectangles(img, values, indexes, border_len=SALIENCY_SUPPRESSION_PARAMS['params']['kernel_size']//2)

        # show_eye(obs, left=True)
        # show_img(v1hs._to_np(v1hs.previous_image), text="previous")

        # show_chroma(v1hs.get_chroma(superimg), num=-1, text="super-chroma")
        # show_orientation(v1hs.get_orientation(superimg), num=-1, text="super-orientation")
        # show_motion(v1hs.get_motion(superimg), num=-1, text="super-motion")

        if output_images:
            for i, (out, img) in enumerate(zip(multiscale_bank, multiscale_img)):
                img = cv.resize(img, (128, 128), interpolation=cv.INTER_NEAREST)
                out = cv.resize(out, (128, 128), interpolation=cv.INTER_NEAREST)
                show_img(img, i)
                show_chroma(v1hs.get_chroma(out), i)
                show_orientation(v1hs.get_orientation(out), i)
                show_motion(v1hs.get_motion(out), i)
        waitKey(1)


    print("Elapsed time: ", time.time() - start, "Simulation time:", max_steps*env.dt, "FPS:", max_steps*env.dt/(time.time() - start))
    env.close()


if __name__ == "__main__":
    main()
