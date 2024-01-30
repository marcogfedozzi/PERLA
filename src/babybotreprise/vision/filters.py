"""This module provides filtering functions aimed at simple visual processing
to be used during the 'phase 0' of the development process. 
"""

__all__ = ["V1HS"]

from typing import Any
import cv2 as cv

import numpy as np
from numpy.typing import NDArray

from functools import partial
from typing import Callable


class V1HS():
    _border_dict = {
        "const": cv.BORDER_CONSTANT,
        "reflect": cv.BORDER_REFLECT,
        "wrap": cv.BORDER_WRAP,
        "wrap_const": None
    }
    def __init__(self, dog_ratio=5, border_type=None, 
                inner_dog_size=5, outer_dog_size=25, 
                inner_dog_sigma=1, outer_dog_sigma=5,
                chroma_weight=1, orientation_weight=1, motion_weight=1,
                chroma_orientation_weight=1, orientation_motion_weight=1
                ) -> None:
        """
        
        NOTE: this class holds a representation of the previous image in order to simplify
        motion computation. Beware of this behavior if non-sequential utilization is required.
        (aka, if using this on a binocular system, a copy of this class should be instantiated for each eye)
        """

        self.previous_image = None

        self.dog_ratio = dog_ratio

        self.border_type = "const" if border_type is None else border_type
        
        assert self.border_type in ["const", "reflect", "wrap", "wrap_const"], \
            f"Border type {self.border_type} not supported. Supported types are: 'const', 'reflect', 'wrap', 'wrap_const'"
        
        if self.border_type == "wrap_const":
            _w_func = self._wrap_const
        else:
            _w_func = cv.copyMakeBorder

        self.border_len = (outer_dog_size - 1) // 2 
        
        self._make_border: Callable[[NDArray,], NDArray] = partial(
            _w_func, borderType=self._border_dict[self.border_type],
            top=self.border_len, bottom=self.border_len,
            left=self.border_len, right=self.border_len)

        self._inner_gauss = cv.getGaussianKernel(ksize=inner_dog_size, sigma=inner_dog_sigma)
        self._outer_gauss = cv.getGaussianKernel(ksize=outer_dog_size, sigma=outer_dog_sigma)

        self._sep_filter = lambda img, filter: \
                cv.sepFilter2D(img, ddepth=-1, kernelX=filter, kernelY=filter, 
                    borderType=cv.BORDER_ISOLATED)
        
        # Gabor filter
        # TODO

        self.chroma_weight = chroma_weight
        self.orientation_weight = orientation_weight
        self.motion_weight = motion_weight
        self.chroma_orientation_weight = chroma_orientation_weight
        self.orientation_motion_weight = orientation_motion_weight


    @classmethod
    def _wrap_const(cls, img: NDArray, top=1, bottom=1, left=1, right=1, borderType=None) -> NDArray:
        """Wrap image around y axis, fill with 0 on x axis."""

        h, w, c = img.shape

        new_img = np.zeros((h+top+bottom, w+left+right, c), dtype=img.dtype)

        new_img[bottom:-top, left:-right, :] = img
        new_img[:bottom, left:-right, :] = img[-top:, :, :]
        new_img[-top:, left:-right, :] = img[:bottom, :, :]

        return img

    def __call__(self, img) -> Any:
        """Return saliency map of input image after performing filtering inspired by V1HS theory.

        Args:
            img (np.ndarray): input image expected as a numpy array of shape (height, width, RGB)
        

        Filtering includes:
        - color filtering (Difference of Gaussians, 5:1 ratio)
        - orientation filtering (Gabor filters + DoG)
        - motion filtering (time difference + DoG)

        2 additional filtered images are generated as the sum of the maps for:
        - color + orientation
        - orientation + motion

        The Difference of Gaussians (DoG)(or its inverse) is applied to all images in order to simulate the recurrent
        connections of neurons in V1 area, as the activity of one neuron is inhibited (enhanced) by that of it
        neighors.
        See:    Zhaoping, Li. "A new framework for understanding vision from the perspective of the 
                primary visual cortex." Current opinion in neurobiology 58 (2019): 1-10.

        Of these filtered images, the one with the highest maxima is returned, after
        weighting each map by a fixed coefficient.

        Color filtering is based on single and double opponent cells of Red vs Green and Blue vs Yellow,
        See:    Shapley, Robert, and Michael J. Hawken. "Color in the cortex: single-and double-opponent cells."
                Vision research 51.7 (2011): 701-717.
        """
        # NOTE: compute entropy of each image to see whether it's a better metric than maxima

        img = img / 255.0 # rescale to [0, 1]

        img = self._make_border(img)

        # Color filtering
        # NOTE: do not "DoG" the image yet, as it is needed for the other filters
        # it will be DOG'd later with the rest
        _r = img[:,:,0]
        _g = img[:,:,1]
        _b = img[:,:,2]
        _y = (_r + _g) / 2

        ## Single Opponent Cells
        # spatial tuning is a gaussian for every color channel
        # color channels interact with each other through a difference of gaussians 
        _rg = (self._sep_filter(_r, self._inner_gauss) - self._sep_filter(_g, self._outer_gauss) + 1) / 2 # rescale to [0, 1]
        
        _gr = (self._sep_filter(_g, self._inner_gauss) - self._sep_filter(_r, self._outer_gauss) + 1) / 2
        
        _by = (self._sep_filter(_b, self._inner_gauss) - self._sep_filter(_y, self._outer_gauss) + 1) / 2
        
        _yb = (self._sep_filter(_y, self._inner_gauss) - self._sep_filter(_b, self._outer_gauss) + 1) / 2
        
        chroma_img = self.chroma_weight * np.stack([_rg, _gr, _by, _yb], axis=-1) # [h, w, 4]

        # Orientation filtering
        ...
        orientation_img = ... # [h, w, 8] (8: directions of angles)

        # Motion filtering
        ...
        motion_img = ... # [h, w, 1]

        # Sum of color and orientation
        ...
        chroma_orientation_img = ... # [h, w, 3*8]

        # Sum of orientation and motion
        ...
        orientation_motion_img = ... # [h, w, 8*1]

        # DoG all images
        # img_stack = np.concatenate([
        #     chroma_img, orientation_img, motion_img,
        #     chroma_orientation_img, orientation_motion_img
        # ], axis=-1) # [h, w, 44]

        # NOTE: is the concat final image too big? Would it be better to
        # compute the maxima of each map keeping only the best one at each
        # given moment?

        saliency = ... # [h, w, 1]

        self.previous_image = img[self.border_len:-self.border_len, self.border_len:-self.border_len, :] # remove borders
        
        return chroma_img # TMP
    
        return saliency


# TODO: replicate operation with PyTorch computation only, to test differences in performances
    # https://pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html#torch.nn.functional.conv2d