import cv2 as cv
import numpy as np
from numpy.typing import NDArray
from babybotreprise.vision.v1sh import V1SH
from mimoVision.vision import LogPolarVision

from math import ceil, floor, sqrt
from matplotlib import pyplot as plt
from matplotlib.image import AxesImage

import torch
from functools import partial
from typing import List

class AttentionVisualizer:

    def __init__(self, mimo_vision, v1sh, shape=(256, 256), normalization_thresh=2e-2, vis_type="all"):
        self.mimo_vision = mimo_vision
        self.v1sh: V1SH = v1sh
        self.shape = shape
        self.norm_thresh = normalization_thresh
        self.min_i = 0
        self.max_i = 1

        self.vis_dict = self._get_vistypes(vis_type)

        assert any(self.vis_dict.values()), f"No known visualizations selected, got {vis_type}"

        self.figs, self.axes, self.ims = self._get_axes()

        self._x = np.arange(self.shape[0])
        self._y = np.arange(self.shape[1])

    def _get_vistypes(self, vis_type):
        vis_type = set(np.atleast_1d(vis_type))
        vis_dict = {k: False for k in ["rect", "chroma", "orientation", "motion", "multi", "multirect"]}

        if vis_type & {"all", "rect", "rectangles"}:
            vis_dict["rect"] = True

        if vis_type & {"all", "chroma"}:
            vis_dict["chroma"] = True

        if vis_type & {"all", "orientation"}:
            vis_dict["orientation"] = True

        if vis_type & {"all", "motion"}:
            vis_dict["motion"] = True

        if vis_type & {"multi"}:
            vis_dict["multi"] = True

        if vis_type & {"multirect"}:
            vis_dict["multirect"] = True

        return vis_dict

    def _get_axes(self):
        figs, axes, ims = {}, {}, {}
        
        if self.vis_dict["rect"]:
            figs["rect"], axes["rect"] = plt.subplots(1, 1)
            figs["rect"].suptitle('rectangles')

        def _set_axes(name, channels, ax_names):
            r = floor(sqrt(channels))
            c = ceil(channels / r)

            figs[name], axes[name] = plt.subplots(r, c)
            figs[name].suptitle(name)

            axes[name] = np.atleast_1d(axes[name])

            for i, a in enumerate(axes[name].flatten()):
                if i >= channels:
                    a.axis('off')
                    continue
                a.set_xticks([])
                a.set_yticks([])
                a.set_title(ax_names[i])

        if self.vis_dict["chroma"]:
            _set_axes("chroma", self.v1sh.chroma_channels, self.v1sh.chroma_names)

        if self.vis_dict["orientation"]:
            _set_axes("orientation", self.v1sh.orientation_channels, self.v1sh.orientation_names)
        
        if self.vis_dict["motion"]:
            _set_axes("motion", self.v1sh.motion_channels, self.v1sh.motion_names)
            
        if self.vis_dict["multi"]:
            figs["multi"], axes["multi"] = plt.subplots(1, 1)
            figs["multi"].suptitle('multi')

        
        if self.vis_dict["multirect"]:
            figs["multirect"], axes["multirect"] = plt.subplots(1, 1)
            figs["multirect"].suptitle('multirect')

        for k in figs.keys():
            figs[k].tight_layout()
            axes[k] = np.atleast_1d(axes[k]).flatten()
            
            ims[k] = [a.imshow(np.zeros(shape=self.shape, dtype=np.float32), cmap='gray') for a in axes[k]]
                
        return figs, axes, ims

    def show(self, img: torch.Tensor, superimg: torch.Tensor, dominant_eye, indexes):
        # img       [ np.uint8 ]
        # superimg  [np.float32]

        _h, _w = img.shape[:2]
        sh = self.shape[0] / _h
        sw = self.shape[1] / _w 

        img = self.v1sh._to_np(img)
        superimg = self.v1sh._to_np(superimg)

        img = cv.resize(img, self.shape, interpolation=cv.INTER_NEAREST)
        superimg = cv.resize(superimg.astype(np.float32), self.shape, interpolation=cv.INTER_LINEAR)

        self.min_i, self.max_i = np.min(superimg), np.max(superimg)

        if self.vis_dict["rect"]:
            self.ims["rect"][0].set_data(self._get_rectangles(img, indexes, border_len=11, sh=sh, sw=sw, dominant_eye=dominant_eye))

        for k in ("chroma", "orientation", "motion"):
            if self.vis_dict[k]:
                self._set_ims(getattr(self.v1sh, f"get_{k}")(superimg), k)

        if self.vis_dict["multi"]:
            img = self._show_multi(superimg, num=-1)[..., None].repeat(3, axis=2)
            self.ims["multi"][0].set_array(img)
        
        if self.vis_dict["multirect"]:
            filtered_img = (img.astype(np.float32) * self._get_single_img(superimg)[..., None])
            self.ims["multirect"][0].set_array(self._get_rectangles(filtered_img, indexes, border_len=11, sh=sh, sw=sw, dominant_eye=dominant_eye))


    def _set_ims(self, img, vis_type):
        h, w, c = img.shape
        #img = (img + 1) / 2  # normalize from [-1, 1] to [0, 1]
        img = self._normalize(img, img.min(), img.max())

        for i in range(c):
            self.ims[vis_type][i].set_data(img[..., i].astype(np.float32)[..., None].repeat(3, axis=2))

    def _get_single_img(self, superimg):
        chroma = self._normalize(self.v1sh.get_chroma(superimg))
        orientation = self._normalize(self.v1sh.get_orientation(superimg))
        motion = self._normalize(self.v1sh.get_motion(superimg))

        max_c = np.max(chroma, axis=2)
        max_o = np.max(orientation, axis=2)
        max_m = np.max(motion, axis=2)

        _min = np.min([max_c, max_o, max_m])
        _max = np.max([max_c, max_o, max_m])

        return self._normalize(np.maximum(np.maximum(max_c, max_o), max_m), _min, _max)

    def _show_multi(self, superimg, num=0):
        # create a single 2D img with the max of each channel

        return self._get_single_img(superimg)

    def _normalize(self, img, min = None, max = None):
        _m = min if min is not None else self.min_i
        _M = max if max is not None else self.max_i
        if _M - _m < self.norm_thresh:
            return np.ones_like(img)*0.5
        
        return (img - _m) / (_M - _m)

    def _get_rectangles(self, img: NDArray, indexes: NDArray, border_len=3 , sh=1, sw=1, dominant_eye='eye_left'):

        # remember OpenCV defines points in the format [cols, rows], [x,y]
        # but images are accessed [row, col], [y, x]

        img = (img.copy()*255).astype(np.uint8)
        indexes = (np.atleast_2d(indexes)*np.array([sh, sw])).astype(np.uint8)
        w, h = img.shape[:2]

        for idx in indexes:
            x, y = idx

            if isinstance(self.mimo_vision, LogPolarVision):
                indexes = self.mimo_vision.get_logpolar_from_cartesian_2D(x, y, dominant_eye)

            if y < -2 or y > img.shape[1] + 2 or x < -2 or x > img.shape[0] + 2:
                continue

            cv.rectangle(img, (max(0, x-border_len), max(0, y-border_len)), (min(x+border_len, img.shape[0]), min(y+border_len, img.shape[1])), (255,255,255), 1)
            
            img[max(y-2, 0):min(y+2, img.shape[0]), max(x-1, 0):min(x+1, img.shape[1])] = [200,200,200]
            img[max(y-1, 0):min(y+1, img.shape[0]), max(x-2, 0):min(x+2, img.shape[1])] = [200,200,200]
            cv.rectangle(img, (max(0, x-1), max(0, y-1)), (min(x+1, img.shape[1]), min(y+1, img.shape[0])), (255,255,255), 2)
        
        # draw a cross in the center of the image
        cv.line(img, (img.shape[1]//2, img.shape[0]//2-10), (img.shape[1]//2, img.shape[0]//2+10), (255,255,255), 2)
        cv.line(img, (img.shape[1]//2-10, img.shape[0]//2), (img.shape[1]//2+10, img.shape[0]//2), (255,255,255), 2)

        return img.astype(np.float32)/255.0
