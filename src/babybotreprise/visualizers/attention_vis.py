import cv2 as cv
import numpy as np
from numpy.typing import NDArray
from babybotreprise.vision.v1sh import V1SH

from math import ceil

class AttentionVisualizer:

    def __init__(self, is_logpolar, v1sh, shape=(256, 256)):
        self.is_logpolar = is_logpolar
        self.v1sh: V1SH = v1sh
        self.shape = shape


        if self.is_logpolar:
            from babybotreprise.vision.utils import LOGPOLAR_VISION_PARAMS as VISION_PARAMS
            from mimoVision.vision import LogPolarVision as VisionClass
            padding_mode = "toroidal"
        else:
            from mimoEnv.envs.mimo_env import DEFAULT_VISION_PARAMS as VISION_PARAMS
            from mimoVision.vision import SimpleVision as VisionClass
            padding_mode = "replicate"
    
    def show(self, obs, superimg, dominant_eye, indexes, vis_type="all"):
        # img       [ np.uint8 ]
        # superimg  [np.float32]

        _h, _w = obs[dominant_eye].shape[:2]
        sh = self.shape[0] / _h
        sw = self.shape[1] / _w 

        img = cv.resize(obs[dominant_eye], self.shape, interpolation=cv.INTER_NEAREST)
        superimg = cv.resize(superimg.astype(np.float32), self.shape, interpolation=cv.INTER_LINEAR)

        _f = False

        if vis_type in ["all", "rect", "rectangles"]:
            self._show_rectangles(img, indexes, border_len=11, sh=sh, sw=sw)
            _f = True

        if vis_type in ["all", "chroma"]:
            self._show_chroma(self.v1sh.get_chroma(superimg), text='(super) Chroma', num=-1)
            _f = True

        if vis_type in ["all", "orientation"]:
            self._show_orientation(self.v1sh.get_orientation(superimg), text='(super) Orientation', num=-1)
            _f = True
        
        if vis_type in ["all", "motion"]:
            self._show_motion(self.v1sh.get_motion(superimg), text='(super) Motion', num=-1)
            _f = True

        assert _f, f"Visualization unknown for type: {vis_type}"


    def _show_img(self, img, num=0, text="img"):
        img = img
        cv.imshow(f'{text}-{num}', cv.resize(cv.cvtColor((img*255).astype(np.uint8)), cv.COLOR_RGB2BGR))

    def _show_eye(self, obs, left=True):
        eye = 'left' if left else 'right'

        lpcart = cv.warpPolar(obs[f'eye_{eye}'], (256, 256), (128, 128), 128, 
                        cv.WARP_INVERSE_MAP+cv.WARP_POLAR_LOG+cv.WARP_FILL_OUTLIERS+cv.INTER_NEAREST)

        cv.imshow(f'eye_{eye}_lp', cv.cvtColor(obs[f'eye_{eye}'], cv.COLOR_RGB2BGR))
        cv.imshow(f'eye_{eye}_cart', cv.cvtColor(lpcart, cv.COLOR_RGB2BGR))

        return lpcart
    
    def _normalize(self, img):
        _m, _M = img.min(), img.max()
        #if _M - _m < 1e-2:
        #    return np.zeros_like(img)
        
        return (img - _m) / (_M - _m)

    def _show_chroma(self, img, num = 0, text="chroma"):
        h, w, c = img.shape
        #img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]
        img = self._normalize(img)

        _m, _M = img.min(), img.max()
        img = (img - _m) / (_M - _m)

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
        # img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]
        img = self._normalize(img)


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
        #img = (img + 1)/2
        img = self._normalize(img)

        cv.imshow(f'{text}-{num}', cv.cvtColor((img*255).astype(np.uint8), cv.COLOR_RGB2BGR))

    def _show_rectangles(self, img: NDArray, indexes: NDArray, border_len=3 , sh=1, sw=1):

        # remember OpenCV defines points in the format [cols, rows], [x,y]
        # but images are accessed [row, col], [y, x]

        img = img.copy()
        indexes = (np.atleast_2d(indexes)*np.array([sh, sw])).astype(np.uint8)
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
