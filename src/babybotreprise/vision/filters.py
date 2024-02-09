"""This module provides filtering functions aimed at simple visual processing
to be used during the 'phase 0' of the development process. 
"""

__all__ = ["V1HS"]

from typing import Any
import cv2 as cv

import torch
from torch import nn
# import torchvision.transforms.v2 as T

import numpy as np
from numpy.typing import NDArray

from functools import partial
from typing import Callable, TypedDict, Dict
from babybotreprise.vision.types import GaussParams, GaborParams

class V1HS():
    _border_dict = {
        "const": cv.BORDER_CONSTANT,
        "reflect": cv.BORDER_REFLECT,
        "wrap": cv.BORDER_WRAP,
        "wrap_const": None
    }
    def __init__(self,
                chroma_params:      Dict[str, float],
                orientation_params: Dict[str, float],
                border_type=None, motion_weight=1,
                chroma_orientation_weight=1, orientation_motion_weight=1,
                device: str | torch.device ="cpu"
                ) -> None:
        """
        
        NOTE: this class holds a representation of the previous image in order to simplify
        motion computation. Beware of this behavior if non-sequential utilization is required.
        (aka, if using this on a binocular system, a copy of this class should be instantiated for each eye)
        """

        self.previous_image = None

        self.device = torch.device(device)


        self.border_type = "const" if border_type is None else border_type
        
        assert self.border_type in ["const", "reflect", "wrap", "wrap_const"], \
            f"Border type {self.border_type} not supported. Supported types are: 'const', 'reflect', 'wrap', 'wrap_const'"
        
        if self.border_type == "wrap_const":
            _w_func = self._wrap_const
        else:
            _w_func = cv.copyMakeBorder

        ## TODO ##
        # check consistency among filter sizes and use the larger one as the border size    
        outer_dog_size = chroma_params["outer_gauss_params"]["ksize"]

        self.border_len = (outer_dog_size - 1) // 2 
        
        self._make_border: Callable[[NDArray,], NDArray] = partial(
            _w_func, borderType=self._border_dict[self.border_type],
            top=self.border_len, bottom=self.border_len,
            left=self.border_len, right=self.border_len)

        ## Chroma filter ##
        self.chroma_filter = ChromaFilter(**chroma_params, device=self.device)
        
        # Orientation filter
        self.orientation_filter = OrientationFilter(**orientation_params, device=self.device)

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

    def __call__(self, img: NDArray) -> Any:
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
        # or maybe just rescale the maximum by the entropy of the image?

        img = (img/255).astype(np.float32) # convert to float32

        img = self._make_border(img)

        ## Color filtering ##

        chroma_img = self.chroma_filter(img) # [h, w, 4]

        # Orientation filtering
        ...
        orientation_img = self.orientation_filter(img) # [h, w, n_theta*n_sigma] (e.g. 8: directions of angles, 3: sigmas = 24 maps)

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

        saliency_bank = np.concatenate([chroma_img, orientation_img], axis=-1) # [h, w, n]
        saliency = ... # [h, w, 1]

        self.previous_image = img[self.border_len:-self.border_len, self.border_len:-self.border_len, :] # remove borders

        
        
        return saliency_bank # TMP
    
        # return saliency


# TODO: replicate operation with PyTorch computation only, to test differences in performances
    # https://pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html#torch.nn.functional.conv2d

class GaussianMeta:
    @classmethod
    def _get_gaussian_kernel(cls, ksize, sigma):
        """
        https://stackoverflow.com/a/75029908
        https://discuss.pytorch.org/t/is-there-anyway-to-do-gaussian-filtering-for-an-image-2d-3d-in-pytorch/12351/10
        
        """

        support = torch.arange(-ksize // 2 + 1, ksize // 2 + 1.)
        support = torch.dstack(torch.meshgrid(support, support, indexing='ij'))

        kernel = torch.exp(-torch.sum(support ** 2, dim=-1) / (2 * sigma ** 2))

        return kernel / kernel.sum()


class GaussianFilter(torch.nn.Conv2d, GaussianMeta):
    def __init__(self,
                *args,
                sigma = 1.0,
                **kwargs
        ) -> None:

        super().__init__(*args, **kwargs, bias=False)

        kernel = self._get_gaussian_kernel(self.kernel_size[0], sigma)
        self.weight.data = kernel.unsqueeze(0).unsqueeze(0)
        self.weight.requires_grad = False

class DoGFilter_SingleOpponent(torch.nn.Conv2d, GaussianMeta):
    def __init__(self,
                *args,
                positive_gauss: GaussParams,
                negative_gauss: GaussParams,
                **kwargs
        ) -> None:

        super().__init__(*args, **kwargs, bias=False)

        self.kernel_size = (max(positive_gauss["ksize"], negative_gauss["ksize"]),) * 2
        kernel = torch.zeros(self.kernel_size, requires_grad=False)

        lp = (self.kernel_size[0] - positive_gauss["ksize"]) // 2
        ln = (self.kernel_size[0] - negative_gauss["ksize"]) // 2

        kernel[lp:lp+positive_gauss["ksize"], lp:lp+positive_gauss["ksize"]] += self._get_gaussian_kernel(**positive_gauss)
        kernel[ln:ln+negative_gauss["ksize"], ln:ln+negative_gauss["ksize"]] -= self._get_gaussian_kernel(**negative_gauss)

        self.weight.data = kernel.unsqueeze(0).unsqueeze(0)
        self.weight.requires_grad = False

class DoGFilter_DoubleOpponent(torch.nn.Conv2d, GaussianMeta):
    def __init__(self,
                *args,
                positive_gauss: GaussParams,
                negative_gauss: GaussParams,
                **kwargs
        ) -> None:
        """
        Positive and negative kernels are stacked in a 2xkxk tensor, where k is the (largest) kernel size
        """

        super().__init__(*args, **kwargs, bias=False)

        self.groups = self.in_channels
        self.out_channels = self.in_channels # NOTE: out_channels =/= kernel size!

        self.kernel_size = (max(positive_gauss["ksize"], negative_gauss["ksize"]),) * 2
        kernel = torch.zeros((self.out_channels*2, 1, *self.kernel_size), requires_grad=False)

        lp = (self.kernel_size[0] - positive_gauss["ksize"]) // 2
        ln = (self.kernel_size[0] - negative_gauss["ksize"]) // 2

        kernel[0::2, :, lp:lp+positive_gauss["ksize"], lp:lp+positive_gauss["ksize"]] += self._get_gaussian_kernel(**positive_gauss)
        kernel[1::2, :, ln:ln+negative_gauss["ksize"], ln:ln+negative_gauss["ksize"]] -= self._get_gaussian_kernel(**negative_gauss)

        self.M = torch.zeros((self.out_channels, self.out_channels*2), requires_grad=False)
        for i in range(self.out_channels):
            self.M[i, i*2] = 1
            j = (1+i//2) * self.out_channels - 2 * (i % 2) - 1 
            self.M[i, j] = -1

        self.weight.requires_grad = False
        # NOTE: all inputs are convolved with all outputs

    def forward(self, x):
        out = (super().forward(x) + 1) / 2 # [8,1,H,W]
        out = torch.matmul(self.M, out) # [4,1,H,W]
        return out



class _DoGFilter_DoubleOpponent_OLD(GaussianFilter):
    def __init__(self, positive_gauss: GaussParams, negative_gauss: GaussParams):
        self.positive_kernel = _get_gaussian_kernel(**positive_gauss)
        self.negative_kernel = _get_gaussian_kernel(**negative_gauss)
        self.border_type = border_type
        self.device = torch.device(device)

        # TODO: the double opponent cells should be implemented as a convolutional layer
        # with 2 channels, positive and negative, and I might be able to get some cool properties
        # if I stack correctly the channels of the input image

    def __call__(self, img1, img2):
        out =   cv.sepFilter2D(img1, ddepth=-1, kernelX=self.positive_kernel, kernelY=self.positive_kernel, 
                    borderType=cv.BORDER_ISOLATED) - \
                cv.sepFilter2D(img1, ddepth=-1, kernelX=self.negative_kernel, kernelY=self.negative_kernel, 
                    borderType=cv.BORDER_ISOLATED)
    
        out = (out + 1) /2 # rescale to [0, 1]
    
        return out

class _DoGFilter_SingleOpponent(_DoGFilter_DoubleOpponent):
    def __call__(self, img) -> Any:
        return super().__call__(img, img)

def _get_kernel_bank(kernel_params: GaussParams | GaborParams, kernel_getter: Callable):
    """
    Generate a kernel bank based on the given kernel parameters.

    Args:
        kernel_params (GaussParams | GaborParams): The parameters for generating the kernels.
        kernel_getter (Callable): A function that returns a kernel based on the given parameters.

    Returns:
        List: A list of kernels generated based on the given parameters.
    """
    
    _kernel_bank = []
    
    def _rec_foo(key_list, tp):
        if len(key_list) == 0:
            _kernel_bank.append(kernel_getter(**tp))
            return

        k = key_list[0]
        v = kernel_params[k]
        if isinstance(v, list):
            for vv in v:
                tp[k] = vv
                _rec_foo(key_list[1:], tp)
        else:
            tp[k] = v
            _rec_foo(key_list[1:], tp)
    
    _rec_foo(list(kernel_params.keys()), {})
    return _kernel_bank


class ChromaFilter:

    def __init__(self, 
                inner_gauss_params: GaussParams = GaussParams(ksize=5,sigma=1),
                outer_gauss_params: GaussParams = GaussParams(ksize=25,sigma=5), weight=1.0,
                device: str | torch.device = "cpu"):

        self.inner_kernel = cv.getGaussianKernel(**inner_gauss_params)
        self.outer_kernel = cv.getGaussianKernel(**outer_gauss_params)

        self._dog_filter = _DoGFilter_DoubleOpponent(positive_gauss=inner_gauss_params, negative_gauss=outer_gauss_params)
        
        self.weight = weight
        self.device = torch.device(device)
    
    def __call__(self, img: NDArray) -> NDArray:

        # NOTE: do not "DoG" the image yet, as it is needed for the other filters
        # it will be DOG'd later with the rest
        _r = img[:,:,0]
        _g = img[:,:,1]
        _b = img[:,:,2]
        _y = (_r + _g) / 2

        ## Single Opponent Cells
        # spatial tuning is a gaussian for every color channel
        # color channels interact with each other through a difference of gaussians 
        _rg = self._dog_filter(_r, _g)
        
        _gr = self._dog_filter(_g, _r)
        
        _by = self._dog_filter(_b, _y)
        
        _yb = self._dog_filter(_y, _b)
        
        chroma_img = self.weight * np.stack([_rg, _gr, _by, _yb], axis=-1) # [h, w, 4]

        return chroma_img
    
class OrientationFilter:

    def __init__(self, gabor_params: GaborParams, 
                inner_gauss_params: GaussParams = GaussParams(ksize=5,sigma=1),
                outer_gauss_params: GaussParams = GaussParams(ksize=25,sigma=5),
                downsample_iter: int = 3, weight=1.0, border_type=cv.BORDER_REPLICATE,
                device: str | torch.device = "cpu"):
        
        self.kernel_bank = _get_kernel_bank(gabor_params, cv.getGaborKernel) # [num_combinations, ksize, ksize]
        self._dog_filter = _DoGFilter_SingleOpponent(positive_gauss=inner_gauss_params, negative_gauss=outer_gauss_params)
        self.weight = weight
        self.downsample_iter = downsample_iter
        self.device = torch.device(device)

        self.border_type = border_type
    
    
    def _iso_orientation_suppression(self, img: NDArray) -> NDArray:
        # 1. downsample image
        img = cv.normalize(cv.pyrDown(img), None, 0, 1, cv.NORM_MINMAX, cv.CV_32F)

        # 2. apply DoG to suppress activity of points close to each other
        img = self._dog_filter(img)

        return img

    
    def __call__(self, img) -> Any:
        # Q: should I pyrDown it here? Shoould I assume it was downsampled before?
        img_bank = np.zeros((img.shape[0], img.shape[1], len(self.kernel_bank)), dtype=img.dtype)

        img = cv.cvtColor(img, cv.COLOR_RGB2GRAY)

        for i, kernel in enumerate(self.kernel_bank):
            img_bank[:,:,i] = cv.filter2D(img, -1, kernel, self.border_type) # would be great to parallelize this

            for _ in range(self.downsample_iter):
                # NOTE: I could avoid resizing up to fit the downsampled image
                # by designing a custom function to compute the mean of each pixel
                # in the original image... but I don't know how to do that in a way
                # that is faster than just resizing the image

                img_bank[:,:,i] += cv.resize(
                    self._iso_orientation_suppression(img_bank[:,:,i]),
                    dsize=img.shape[:2], interpolation=cv.INTER_NEAREST
                )
                # NOTE: if you want to weight the sum based on the entropy of the image
                # to it befoer resizing it

        img_bank = self.weight * img_bank / self.downsample_iter

        return img_bank