import cv2 as cv
import numpy as np

from math import ceil

import babybotreprise as bbr

class AttentionVisualizer:

    def __init__(self, is_logpolar, v1hs):
        self.is_logpolar = is_logpolar
        self.v1hs = v1hs


        if self.is_logpolar:
            from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS
            from mimoVision.vision import LogPolarVision as VisionClass
            padding_mode = "toroidal"
        else:
            from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS as VISION_PARAMS
            from mimoVision.vision import SimpleVision as VisionClass
            padding_mode = "replicate"
    
    def show(self, obs, superimg, dominant_eye, indexes, vis_type="all"):

        img = obs[dominant_eye]

        if vis_type in ["all", "rect", "rectangles"]:
            bbr.vision.utils.show_rectangles(img, indexes, border_len=11)

        if vis_type in ["all", "chroma"]:
            self._show_chroma(self.v1hs.get_chroma(superimg), text='(super) Chroma', num=-1)

        if vis_type in ["all", "orientation"]:
            self._show_orientation(self.v1hs.get_orientation(superimg), text='(super) Orientation', num=-1)
        
        if vis_type in ["all", "motion"]:
            self._show_motion(self.v1hs.get_motion(superimg), text='(super) Motion', num=-1)


    def _show_img(self, img, num=0, text="img"):
        cv.imshow(f'{text}-{num}', cv.cvtColor((img*255).astype(np.uint8), cv.COLOR_RGB2BGR))

    def _show_eye(self, obs, left=True):
        eye = 'left' if left else 'right'

        lpcart = cv.warpPolar(obs[f'eye_{eye}'], (256, 256), (128, 128), 128, 
                        cv.WARP_INVERSE_MAP+cv.WARP_POLAR_LOG+cv.WARP_FILL_OUTLIERS+cv.INTER_NEAREST)

        cv.imshow(f'eye_{eye}_lp', cv.cvtColor(obs[f'eye_{eye}'], cv.COLOR_RGB2BGR))
        cv.imshow(f'eye_{eye}_cart', 
            cv.cvtColor(lpcart, cv.COLOR_RGB2BGR)
        )

        return lpcart

    def _show_chroma(self, img, num = 0, text="chroma"):
        h, w, c = img.shape

        img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]

        n_rows = 2
        n_cols = 4

        new_img = np.zeros((n_rows*h, n_cols*w, 1), dtype=np.uint8)

        for i in range(0,n_rows,2):
            for j in range(n_cols):
                new_img[i*h:(i+1)*h, j*w:(j+1)*w, 0] = (img[..., j]*255).astype(np.uint8)
                new_img[(i+1)*h:(i+2)*h, j*w:(j+1)*w, 0] = ((1-img[..., j])*255).astype(np.uint8)

        cv.imshow(f'{text}-{num}', new_img)

    def _show_orientation(self, img, num = 0, text='orientation'):

        h, w, c = img.shape
        img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]

        if c == 1:
            cv.imshow(f'orientation-{num}', (img[:, :, 0]*255).astype(np.uint8))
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

        cv.imshow(f'{text}-{num}', new_img)

    def _show_motion(self, img, num=0, text='motion'):
        img = (img + 1)/2
        cv.imshow(f'{text}-{num}', cv.cvtColor((img*255).astype(np.uint8), cv.COLOR_RGB2BGR))

