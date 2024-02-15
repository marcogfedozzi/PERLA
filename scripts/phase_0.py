""" Simple script to view the showroom. We perform no training and MIMo takes no actions.
"""
import torch
import gymnasium as gym
import time
import numpy as np
import mimoEnv
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY, DEFAULT_VISION_PARAMS
from mimoVision.vision import LogPolarVision
import os
from cv2 import (imshow, waitKey, warpPolar,
                 cvtColor, COLOR_RGB2BGR,
                 WARP_INVERSE_MAP, WARP_POLAR_LOG, WARP_FILL_OUTLIERS,
                 INTER_NEAREST)

import babybotreprise as bbr
from babybotreprise.vision.types import DoGParams, GaborParams
from math import ceil

#### Profiling ####
import socket
from datetime import datetime, timedelta
from torch.autograd.profiler import record_function
import logging
logging.basicConfig(
   format="%(levelname)s:%(asctime)s %(message)s",
   level=logging.INFO,
   datefmt="%Y-%m-%d %H:%M:%S",
)
logger: logging.Logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)

TIME_FORMAT_STR: str = "%b_%d_%H_%M_%S"

def trace_handler(prof: torch.profiler.profile):
   # Prefix for file names.
   host_name = socket.gethostname()
   timestamp = datetime.now().strftime(TIME_FORMAT_STR)
   file_prefix = f"{host_name}_{timestamp}"

   # Construct the trace file.
   prof.export_chrome_trace(f"{file_prefix}.json.gz")

   # Construct the memory timeline file.
   prof.export_memory_timeline(f"{file_prefix}.html", device="cuda:0")
#### Profiling ####

device = "cuda" if torch.cuda.is_available() else "cpu"
#device = "cpu"

SELFBODY_XML = os.path.join(SCENE_DIRECTORY, "selfbody_scene_mocapgaze.xml")

LOGPOLAR_VISION_PARAMS = {
    "eye_left":     {"width": 256, "height": 256, 'maxRadius': 128}, #  'logFraction': 0.125},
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
        #sigma=3,
        #theta=0.0,
        sigma=[1,3], # NOTE: roughly 1/5 of the size of the gaussian blur applied pre-V1SH 
        theta=[2*np.pi *i/NUM_THETAS for i in range(NUM_THETAS)],
        lambd=15, gamma=0.5, psi=np.pi/2)
)

def show_eye(obs, left=True):
    eye = 'left' if left else 'right'

    lpcart = warpPolar(obs[f'eye_{eye}'], (256, 256), (128, 128), 128, 
                       WARP_INVERSE_MAP+WARP_POLAR_LOG+WARP_FILL_OUTLIERS+INTER_NEAREST)

    imshow(f'eye_{eye}_lp', cvtColor(obs[f'eye_{eye}'], COLOR_RGB2BGR))
    imshow(f'eye_{eye}_cart', 
        cvtColor(lpcart, COLOR_RGB2BGR)
    )

    return lpcart


def show_chroma(img):
    h, w, c = img.shape

    img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]

    new_img = np.zeros((2*h, 2*w, 1), dtype=np.uint8)
    new_img[:h, :w, :] = (img[:, :, 0:1]*255).astype(np.uint8) # r+g-
    new_img[:h, w:, :] = (img[:, :, 1:2]*255).astype(np.uint8) # g+r-
    new_img[h:, :w, :] = (img[:, :, 2:3]*255).astype(np.uint8) # b+y-
    new_img[h:, w:, :] = (img[:, :, 3:4]*255).astype(np.uint8) # y+b-

    imshow('chroma', new_img)


def _test_show_chroma(img):
    h, w, c = img.shape

    img = img / 2  # normalize from [-1, 1] to [0, 1]

    new_img = np.zeros((2*h, 4*w, 1), dtype=np.uint8)
    new_img[:h, :w, :]      = (img[:, :, 0:1]*255).astype(np.uint8) # r+
    new_img[:h, w:2*w, :]   = (img[:, :, 3:4]*255).astype(np.uint8) # g-
    new_img[:h, 2*w:3*w, :] = (img[:, :, 2:3]*255).astype(np.uint8) # g+
    new_img[:h, -w:, :]     = (img[:, :, 1:2]*255).astype(np.uint8) # r-

    new_img[h:, :w, :]      = (img[:, :, 4:5]*255).astype(np.uint8) # b+
    new_img[h:, w:2*w, :]   = (img[:, :, 7: ]*255).astype(np.uint8) # y-
    new_img[h:, 2*w:3*w, :] = (img[:, :, 6:7]*255).astype(np.uint8) # y+
    new_img[h:, -w:, :]     = (img[:, :, 5:6]*255).astype(np.uint8) # b-

    imshow('chroma', new_img)

def show_orientation(img):

    h, w, c = img.shape
    img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]

    if c == 1:
        imshow('orientation', (img[:, :, 0]*255).astype(np.uint8))
        return
    
    h_2, w_2 = h//2, w//2

    n_cols = 4
    n_rows = ceil(c/n_cols)

    new_img = np.zeros((n_rows*h//2, n_cols*w//2, 1), dtype=np.uint8)

    for i in range(n_rows):
        for j in range(n_cols):
            if i*n_rows+j >= c:
                break
            new_img[i*h_2:(i+1)*h_2, j*w_2:(j+1)*w_2, 0] = (img[::2, ::2, i*n_cols+j]*255).astype(np.uint8)

    imshow('orientation', new_img)


def main():
    """ Creates the environment and takes 200 time steps. MIMo takes no actions.
    The environment is rendered to an interactive window.
    """
    torch.autograd.set_grad_enabled(False)
    #torch.cuda.memory._record_memory_history(max_entries=10000)
    
    

    #env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, vision_class=LogPolarVision, vision_params=LOGPOLAR_VISION_PARAMS)
    env = gym.make("MIMoCustom-v0", model_path=SELFBODY_XML, vision_params=DEFAULT_VISION_PARAMS, render_mode="rgb_array")

    max_steps = 500 # 20000

    _ = env.reset()

    v1hs = bbr.vision.V1HS(padding_mode="replicate",
                        device=device, dtype=torch.float16,
                        chroma_params=CHROMA_PARAMS,
                        orientation_params=ORIENTATION_PARAMS,
    )

    start = time.time()
    
    for step in range(max_steps):
        action = np.zeros(env.action_space.shape)
        obs, reward, done, trunc, info = env.step(action)
        env.render()

        # TODO: add gaussian blur to image in infant model before filtering it 

        # for k in 'eye_left', 'eye_right':
        #     obs[k] = cv.GaussianBlur(obs[k], (11,11), 0.0)

        #lpcart = show_eye(obs, left=True)

        #show_chroma(v1hs(obs['eye_left']))
        img_bank = v1hs(obs['eye_left'])

        if step%2 == 0:
            imshow('eye_left', cvtColor(obs['eye_left'], COLOR_RGB2BGR))

            show_chroma(img_bank[:,:,:4])
            ## #_test_show_chroma(img_bank)
            show_orientation(img_bank[:,:,4:])
            waitKey(1)

    #torch.cuda.memory._record_memory_history(enabled=None)

    print("Elapsed time: ", time.time() - start, "Simulation time:", max_steps*env.dt, "FPS:", max_steps*env.dt/(time.time() - start))
    env.close()


if __name__ == "__main__":
    main()
