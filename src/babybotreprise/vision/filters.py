"""This module provides filtering functions aimed at simple visual processing
to be used during the 'phase 0' of the development process. 
"""

__all__ = ["V1HS"]

from typing import Any
import cv2 as cv

import torch
from torch import nn
from torchvision.transforms.functional import rgb_to_grayscale, center_crop
# import torchvision.transforms.v2 as T

import numpy as np
from numpy.typing import NDArray

from functools import partial
from typing import Callable, TypedDict, Dict, Tuple
from babybotreprise.vision.types import GaussParams, DoGParams, GaborParams, GaussParams

from math import ceil

class V1HS():
    def __init__(self,
                chroma_params:      Dict[str, float | DoGParams],
                orientation_params: Dict[str, float | GaborParams],
                motion_params:      Dict[str, float],
                recurrent_suppression_params: Dict[str, float | DoGParams],
                saliency_suppression_params: Dict[str, float | GaussParams],
                padding_mode=None,
                chroma_orientation_weight=1, orientation_motion_weight=1,
                output_images: bool = False,
                device: str | torch.device ="cpu",
                dtype: torch.dtype = torch.float32
                ) -> None:
        """
        
        NOTE: this class holds a representation of the previous image in order to simplify
        motion computation. Beware of this behavior if non-sequential utilization is required.
        (aka, if using this on a binocular system, a copy of this class should be instantiated for each eye)
        """

        self.previous_image = None
        self.output_images = output_images

        self.device = torch.device(device)
        self.dtype = dtype

        self.border_len = max([c['params']['kernel_size'] for c in (chroma_params, orientation_params)])//2

        self.padding_mode = "const" if padding_mode is None else padding_mode
        
        assert self.padding_mode in ['constant', 'reflect', 'replicate', 'circular', 'toroidal'], \
            f"Border type {self.padding_mode} not supported. Supported types are: 'constant', 'reflect', 'replicate', 'circular', 'toroidal'"
        
        if self.padding_mode == "toroidal":
            self._pad = self._toroidal_pad
        else: 
            self._pad = partial(
                torch.nn.functional.pad,
                #pad=[self.border_len,]*4,
                mode=self.padding_mode,
                value=0
            )
        
        ## Chroma filter ##
        self.chroma_filter = ChromaFilter(**chroma_params, device=self.device, dtype=self.dtype)
        
        # Orientation filter
        self.orientation_filter = OrientationFilter(**orientation_params, device=self.device, dtype=self.dtype)

        self.motion_filter = MotionFilter(**motion_params, device=self.device, dtype=self.dtype)

        self.chroma_orientation_weight = chroma_orientation_weight
        self.orientation_motion_weight = orientation_motion_weight

        ### Out Tensor order ###

        self._chroma_len        = 4
        self._orientation_len   = self.orientation_filter.kernel_bank.shape[0]
        self._motion_len        = 1

        self._chroma_indexes        = np.arange(0, self._chroma_len)
        self._orientation_indexes   = np.arange(self._chroma_len, self._chroma_len + self._orientation_len)
        self._motion_indexes        = np.arange(self._chroma_len + self._orientation_len, self._chroma_len + self._orientation_len+self._motion_len)

        # Recurrent Suppression
        self.recurrent_suppression_filter = RecurrentSuppressionFilter(
            **recurrent_suppression_params, device=self.device, dtype=self.dtype
        )
        ##

        self._tot_channels = self._chroma_len + self._orientation_len + self._motion_len


        self.saliency_filter = SoftmaxSaliencyFilter(**saliency_suppression_params,device=self.device, dtype=self.dtype)
        self.downsample_iterations = self.saliency_filter.downsample_iterations
        self.n_salient_points = self.saliency_filter.n_salient_points



        print(f"V1HS initialized on {self.device}")
    
    def get_chroma(self, img: NDArray) -> NDArray:
        return img[..., self._chroma_indexes]
    def get_orientation(self, img: NDArray) -> NDArray:
        return img[..., self._orientation_indexes]
    def get_motion(self, img: NDArray) -> NDArray:
        return img[..., self._motion_indexes]

    def _toroidal_pad(self, img: torch.Tensor, pad: Tuple[int]) -> torch.Tensor:
        """Wrap image around y axis, fill with 0 on x axis."""

        top, bottom, left, right = pad

        c, h, w = img.shape

        new_img = torch.zeros((c, h+top+bottom, w+left+right), dtype=img.dtype, device=self.device, requires_grad=False)

        new_img[..., bottom:-top, left:-right] = img # IMG center

        # wrap around y axis
        new_img[..., :bottom, left:-right]  = img[...,   -top:, :]
        new_img[..., -top:, left:-right]    = img[..., :bottom, :]

        # const around x axis
        new_img[..., :,  :left]     = new_img[..., :,   left+1].unsqueeze(-1)
        new_img[..., :, -right:]    = new_img[..., :, -right-1].unsqueeze(-1)

        return new_img

    def _filter_image(self, img: torch.Tensor) -> torch.Tensor:
        c, h, w = img.shape

        img = self._pad(img, [self.border_len,]*4)

        ## Color filtering ##

        chroma_img = self.chroma_filter(img) # [4, h, w]

        ## Orientation filtering ##

        grayscale_img = rgb_to_grayscale(img) # [1, h, w]
        
        orientation_img = self.orientation_filter(grayscale_img) # [h, w, n_theta*n_sigma] (e.g. 8: directions of angles, 3: sigmas = 24 maps)

        # Motion filtering

        # print("Current img", torch.max(grayscale_img), torch.min(grayscale_img))
        # print("Previous img", torch.max(rgb_to_grayscale(self.previous_image)), torch.min(rgb_to_grayscale(self.previous_image)))

        motion_img = self.motion_filter(grayscale_img, rgb_to_grayscale(self.previous_image), h, w) # [1, h, w]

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

        saliency_bank = torch.concat(
                [center_crop(_img, (h,w)) for _img in (chroma_img, orientation_img, motion_img)],
                dim=0) # [4+num_gabor, h, w]
    
        # Here add DoG fltering

        # convolve all channels with the same filter by considering channels as batch
        saliency_bank = self._pad(saliency_bank, [self.recurrent_suppression_filter.kernel_size//2,]*4)
        saliency_bank = self.recurrent_suppression_filter(saliency_bank)
    
        return saliency_bank
    
    @classmethod
    def _to_np(cls, img: torch.Tensor) -> NDArray:
        # consider batch dimension as channels
        return torch.permute(img.view((-1, *img.shape[-2:])), (1, 2, 0)).cpu().numpy()
    

    def __call__(self, img: NDArray) -> Any:
        """Return saliency map of input image after performing filtering inspired by V1HS theory.

        Args:
            img (np.ndarray): input image expected as a numpy array of shape (height, width, RGB)
        

        Filtering includes:
        - color filtering (2-channels-Difference of Gaussians, 5:1 ratio)
        - orientation filtering (Gabor filters)
        - motion filtering (time difference)

        2 additional filtered images are generated as the sum of the maps for:
        - color + orientation
        - orientation + motion

        This filtering is performed at different scales (by resizing the image).
        The responses of the same filter at different scales are then summed, and the
        maximum is computed over this average response across filter types.

        NOTE: is there a way to parallelize this downsizing operation?
            The easiest approach would be to duplicate all filters at different scales,
            but this seems rather inefficient. However, with hardware acceleration, it
            could be the fastest approach. To test.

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

        img: torch.Tensor = torch.permute(
            torch.tensor(img/255.0, device=self.device, dtype=self.dtype, requires_grad=False),
            (2, 0, 1)) # [c, h, w]
        
        c, h, w = img.shape
        
        if self.previous_image is None:
            self.previous_image = img.clone()

        # Create super image as large as the smallest downsampled image
        # to this image will be added all the filtered images, reshaped appropriately
        superimg = self._filter_image(img) # [tot_channels, h, w]

        if self.output_images:
            multiscale_img  = [self._to_np(img),]
            multiscale_bank = [self._to_np(superimg),]

        for i in range(1,self.downsample_iterations+1):
            _hd, _wd = h//(2**i), w//(2**i)

            _img = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(h//(2**i), w//(2**i)), 
                mode='bilinear', align_corners=False
            ).squeeze(0) # [1, tot_channels, h//(2**i), w//(2**i)]

            superimg = superimg.view(self._tot_channels, _hd, 2**i, _wd, 2**i).permute(2,4,0,1,3).reshape((2**(2*i), self._tot_channels, _hd, _wd))
            # each superpixel of size 2**i  x 2**i is now is represented as the 0-th dimension of the thensor (as if considering the superimg
            # as a batch of 2**(i+1) images with size [tot_channels, _hd, _wd], where every pixel in a superpixel is part of a different image in the batch)
            # due to the leadig dimension of _img, broadcasting allows to add _img to each subimage (entry in the 'batch') in parallel,
            # effectively adding each pixel of _img to all the pixels of the corresponding superpixel in superimg
            superimg += self._filter_image(_img).unsqueeze(0)
            
            # reshape superimg to its original size
            superimg = superimg.view((2**i, 2**i, self._tot_channels, _hd, _wd)).permute(2,3,0,4,1).reshape((self._tot_channels, h, w))

            if self.output_images:
                multiscale_img.append(self._to_np(_img.squeeze(0)))
                multiscale_bank.append(self._to_np(self._filter_image(_img.squeeze(0))))
            ## Reshape image to smallest size, with superpixels of size 2**i
            #  and add it to the 

        superimg = superimg / (1+self.downsample_iterations)

        self.previous_image = img.clone()

        if self.output_images:
            return multiscale_bank, multiscale_img, self._to_np(superimg)
        else:
            best_salient_values, best_salient_indexes = self.saliency_filter(superimg)
            return  best_salient_values.cpu().numpy(), best_salient_indexes.cpu().numpy(), self._to_np(superimg)

class GaussianMeta(object):
    def __init__(self, *args: Any, device: str = 'cpu', dtype: torch.dtype = torch.float32, normalized: bool = True, **kwargs: Any) -> Any:
        super().__init__(*args, **kwargs)
        self.device = torch.device(device)
        self.dtype = dtype
        self._normalized = normalized

    def _get_gaussian_kernel(self, ksize, sigma):
        """
        https://stackoverflow.com/a/75029908
        https://discuss.pytorch.org/t/is-there-anyway-to-do-gaussian-filtering-for-an-image-2d-3d-in-pytorch/12351/10
        """

        support = torch.arange(-ksize // 2 + 1, ksize // 2 + 1, device=self.device)
        support = torch.dstack(torch.meshgrid(support, support, indexing='ij'))

        kernel = torch.exp(-torch.sum(support ** 2, dim=-1) / (2 * sigma ** 2)).to(self.dtype)

        if self._normalized:
            kernel /= torch.sum(kernel)

        return kernel

class GaussianMask(GaussianMeta):
    def __init__(self, kernel_size: int, sigma: float, device: str = 'cpu', dtype: torch.dtype = torch.float32, normalized: bool = True, **kwargs: Any) -> None:
        super().__init__(device=device, dtype=dtype, normalized=normalized, **kwargs)
        self.ksize = kernel_size
        self.sigma = sigma

        self.kernel = self._get_gaussian_kernel(self.ksize, self.sigma).unsqueeze(0)

    def __call__(self, v: torch.Tensor, point: torch.Tensor | Tuple[int]) -> torch.Tensor:
        """multiply the input tensor by the gaussian around the center pixel (no convolution)"""
        x, y = point
        _t, _b, _l, _r = y-self.ksize//2, y+self.ksize//2+1, x-self.ksize//2, x+self.ksize//2+1
        _t, _l = max(_t, 0), max(_l, 0)
        _b, _r = min(_b, v.shape[-2]), min(_r, v.shape[-1])
        
        v[..., _t:_b, _l:_r] *= self.kernel[...,_t-y+self.ksize//2:_b-y+self.ksize//2, _l-x+self.ksize//2:_r-x+self.ksize//2]

        return v
    
class NegativeGaussianMask(GaussianMask):
    def __init__(self, kernel_size: int, sigma: float, device: str = 'cpu', dtype: torch.dtype = torch.float32, normalized: bool = False, **kwargs: Any) -> None:
        # NOTE: we filter the activation on all channels in parallel, effectively
        # silencing nearby neurons that relate to different features
        # it's a purely spatial-baed activation/inhibitions

        super().__init__(kernel_size, sigma, device=device, dtype=dtype, normalized=normalized, **kwargs)

        self.kernel = 1-self.kernel

class GaussianFilter(GaussianMeta, torch.nn.Conv2d):
    def __init__(self,
                *args,
                sigma = 1.0,
                device: str | torch.device = "cpu",
                dtype: torch.dtype = torch.float32,
                **kwargs
        ) -> None:

        super().__init__(*args, device=device, dtype=dtype, **kwargs, bias=False)

        kernel = self._get_gaussian_kernel(self.kernel_size[0], sigma)
        self.weight.data = kernel.unsqueeze(0).unsqueeze(0)
        self.weight.requires_grad = False

class DoGFilter_SingleOpponent_SingleChannel(GaussianMeta, torch.nn.Conv2d):
    def __init__(self,
                in_channels: int,
                kernel_size: int,
                sigma_positive: float = 1.0,
                sigma_negative: float = 5.0,
                device: str | torch.device = "cpu",
                dtype: torch.dtype = torch.float32,
                **kwargs
        ) -> None:
        """The kernel is a Difference of Gaussians with one channel"""

        super().__init__(
            in_channels, in_channels, kernel_size,
            stride=1, padding=0, padding_mode='zeros',
            dilation=1, bias=False,
            device=device, dtype=dtype, **kwargs
        )

        kernel = self._get_gaussian_kernel(self.kernel_size[0], sigma_positive)
        kernel -= self._get_gaussian_kernel(self.kernel_size[0], sigma_negative)

        self.weight.data = kernel.unsqueeze(0).unsqueeze(0)
        self.weight.requires_grad = False
    
    def forward(self, x):
        """
        e.g. 
            x:      [1,1,H,W] -> [(l), 1, H, W]
            out:    [1,1,H,W] -> [(l+ l-), 1, H, W]
        """
        return super().forward(x)

class DoGFilter_SingleOpponent_SplitChannels(GaussianMeta, torch.nn.Conv2d):
    def __init__(self,
                in_channels: int,
                kernel_size: int,
                sigma_positive: float = 1.0,
                sigma_negative: float = 5.0,
                device: str | torch.device = "cpu",
                dtype: torch.dtype = torch.float32,
                **kwargs
        ) -> None:
        """
        Positive and negative kernels are stacked in a [2c x k x k] tensor, where k is the (largest) kernel size.
        It is Difference of Gaussians with two channels, one for each opponent.

        Given an input tensor with even channels, the double opponent will be applied to each consecutive pair of channels.
        """

        super().__init__(
            in_channels, in_channels, kernel_size,
            stride=1, padding=0, padding_mode='zeros',
            dilation=1, groups=in_channels, bias=False,
            device=device, dtype=dtype, **kwargs
        )

        self.weight.data = torch.zeros(
            (self.out_channels*2, 1, self.kernel_size[0], self.kernel_size[1]),
            device=self.device, dtype=dtype,
            requires_grad=False)
        
        self.weight.requires_grad = False
        self.weight.data[0::2, :] = self._get_gaussian_kernel(self.kernel_size[0], sigma_positive)
        self.weight.data[1::2, :] = self._get_gaussian_kernel(self.kernel_size[0], sigma_negative)


        self.M = torch.zeros((self.out_channels, self.out_channels*2),
                            device=self.device, dtype=self.dtype,
                            requires_grad=False
                            )
        
        for i in range(self.out_channels):
            self.M[i, i*2] = 1
            j = (1+i//2) * self.out_channels - 2 * (i % 2) - 1 
            self.M[i, j] = -1
        

    def forward(self, x):
        """
        e.g. 
            x:      [4,1,H,W] -> [(r,g,b,y), H, W]
            out:    [4,1,H,W] -> [(r+ g-), (g+ r-), (b+ y-), (y+ b-), 1, H, W]
        """

        out = (super().forward(x) + 1) / 2 # [8,H,W]
        # stringify out to 2D, multiply by M, then reshape back to 3D
        out = torch.matmul(self.M, out.view((out.shape[-3], -1))).view((-1, out.shape[-2], out.shape[-1])) # [1,4,H,W]
        return out

def _get_kernel_bank(kernel_params: GaussParams | GaborParams, kernel_getter: Callable,
                    device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32):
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
            t = torch.tensor(
                    kernel_getter(**tp),
                    device=device, dtype=dtype, requires_grad=False
                )
            _kernel_bank.append(t / torch.sum(torch.abs(t)))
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


    return torch.stack(_kernel_bank, dim=0)

class ChromaFilter(nn.Module):
    """
    Model of V1 single opponent cells for chrominance inspired by:

    [Johnson, Elizabeth N., Michael J. Hawken, and Robert Shapley. 
    "The orientation selectivity of color-responsive neurons in macaque V1." 
    Journal of Neuroscience 28.32 (2008): 8096-8106.]
    """

    def __init__(self, 
                params: DoGParams, weight=1.0,
                device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                **kwargs):
        
        super().__init__(**kwargs)

        self._dog_filter = DoGFilter_SingleOpponent_SplitChannels(
            in_channels=4, kernel_size=params['kernel_size'],
            sigma_positive=params['inner_sigma'], sigma_negative=params['outer_sigma'],
            device=device, dtype=dtype
        )
        
        self.weight = weight
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        img: [(r,g,b), h, w]
        """

        # NOTE: do not "DoG" the image yet, as it is needed for the other filters
        # it will be DOG'd later with the rest
        #_r = img[:,:,0]
        #_g = img[:,:,1]
        #_b = img[:,:,2]
        #_y = (_r + _g) / 2
        img = torch.concatenate([img, (img[0]+img[1]).unsqueeze(0)/2], dim=0) # [1, 4, h, w]
        
        ## Single Opponent Cells
        # spatial tuning is a gaussian for every color channel
        # color channels interact with each other through a difference of gaussians 
        
        chroma_img = self.weight * 2 * self._dog_filter(img) # [4, h, w]
        # NOTE: chroma image values are in the range [-1, 1]

        return chroma_img
    
class OrientationFilter(nn.Module):
    @classmethod
    def _wrap_cv_getter(cls, foo: Callable, **kwargs):
        return foo(ksize=[kwargs.pop('kernel_size'),]*2, **kwargs)

    def __init__(self, params: GaborParams,
                weight=1.0,
                device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                **kwargs):
    
        super().__init__(**kwargs)
        
        self.kernel_bank = _get_kernel_bank(
            params, 
            partial(self._wrap_cv_getter, foo=cv.getGaborKernel),
            device=device, dtype=dtype
        ) # [num_combinations, ksize, ksize]
        #self.kernel_bank = torch.tensor(
        #    self._wrap_cv_getter(foo=cv.getGaborKernel, **params),
        #    device=device, dtype=dtype, requires_grad=False
        #).unsqueeze(0) # [1, ksize, ksize]

        #self._dog_filter = DoGFilter_SingleOpponent_SingleChannel(positive_gauss=inner_gauss_params, negative_gauss=outer_gauss_params)
        self.filter = nn.Conv2d(
            1, self.kernel_bank.shape[0], params['kernel_size'],
            padding=0, bias=False,
            device=device, dtype=dtype)
    
        self.filter.weight.data = self.kernel_bank.unsqueeze(1) # [num_combinations, 1, ksize, ksize]
        self.filter.weight.requires_grad = False

        self.weight = weight
        self.device = torch.device(device)
    
    def forward(self, img) -> Any:
        """
        img: [1, h, w,] greyscale
        """
        
        # TODO: 
        # a. convolve img with entire bank
        # b. downsample img (still pyrDown?)
        # 

        orientation_img = self.weight * 2 * self.filter(img) # [batch, num_combinations, h, w]
        # print(f"Max: {torch.amax(orientation_img.view((orientation_img.shape[0], -1)), dim=1)}", 
        #       f"Min: {torch.amin(orientation_img.view((orientation_img.shape[0], -1)), dim=1)}")

        return orientation_img
    
class RecurrentSuppressionFilter(nn.Module):
    def __init__(self, params: DoGParams, 
                device: torch.device = 'cpu', dtype: torch.dtype = torch.float32,
                **kwargs) -> None:
        super().__init__(**kwargs)

        self._dog_filter = DoGFilter_SingleOpponent_SingleChannel(
            in_channels=1, kernel_size=params['kernel_size'],
            sigma_positive=params['inner_sigma'], sigma_negative=params['outer_sigma'],
            device=device, dtype=dtype
        )

        self.kernel_size = params['kernel_size']
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return self._dog_filter(img.unsqueeze(1)).squeeze(1)

class MotionFilter(nn.Module):
    def __init__(self, weight: float,
                device: str | torch.device = "cpu",
                dtype: torch.dtype = torch.float32,
                **kwargs):
        
        super().__init__(**kwargs)

        self.weight = weight

    def forward(self, img: torch.Tensor, prev_img: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        img and prev_img are grayscale
        """
        motion_img = center_crop(img, (h,w)) - torch.nn.functional.interpolate(
            rgb_to_grayscale(prev_img).unsqueeze(0), 
            size=(h,w), mode='bilinear', align_corners=False).squeeze(0) # [1, h, w]
        
        return self.weight * motion_img
    

class SaliencyFilter(nn.Module):
    def __init__(self, params: GaussParams, threshold: float,
                donwsample_iterations: int,
                n_salient_points: int,
                sample_type: str = 'sequential',
                device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                **kwargs):
        
        super().__init__(**kwargs)

        self.device = torch.device(device)
        self.dtype = dtype
        self.downsample_iterations = donwsample_iterations
        self.threshold = threshold
        self.n_salient_points = n_salient_points
        self.mask = NegativeGaussianMask(**params, device=self.device, dtype=self.dtype, normalized=False)

        self._sample_saliency = self._get_single_best_point if self.n_salient_points == 1 else self._get_best_points_sequential

        if self.n_salient_points == 1:
            self._saliency_filter = self._get_single_best_point
        else:
            if sample_type == 'sequential':
                self._saliency_filter = self._get_best_points_sequential
            elif sample_type == 'regions':
                self._saliency_filter = self._get_best_points_regions
            elif sample_type == 'unfiltered':
                self._saliency_filter = self._get_best_points_unfiltered
            else:
                raise ValueError(f"Invalid sample_type: {sample_type}")
    
    def _upsample_indexes(self, indexes: torch.Tensor) -> torch.Tensor:
        """Given a pixel index in the downsampled image, return the corresponding index in the original image."""
        return indexes * (2**self.downsample_iterations), (indexes+1) * (2**self.downsample_iterations) - 1

    def _get_single_best_point(self, superimg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        superimg = torch.abs(superimg)
        best_salient_value, best_salient_index = torch.max(superimg.view((-1)), dim=0)
        best_salient_index = torch.unravel_index(best_salient_index, superimg.shape)[1::-1].unsqueeze(0) # skip the channel

        return best_salient_value, best_salient_index

    def _get_best_points_sequential(self, superimg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # sample n points sequentially, by masking the area around each point with a gaussian
        
        # take the abs value of each image so as to consider both maxima and minima
        superimg = torch.abs(superimg)

        best_salient_values = torch.zeros((self.n_salient_points,), device=self.device, dtype=self.dtype)
        best_salient_indexes = torch.zeros((self.n_salient_points, 2), device=self.device, dtype=torch.int64)

        i = 0
        for _ in range(self.n_salient_points):
            max_salient_value, max_salient_index = torch.max(superimg.view((-1)), dim=0)
            if max_salient_value < self.threshold:
                break
            best_salient_values[i] = max_salient_value
            c, y, x = torch.unravel_index(max_salient_index, superimg.shape)
            best_salient_indexes[i,1] = y.item()
            best_salient_indexes[i,0] = x.item()
            i += 1

            # Filter the area with a 1-gaussian
            superimg = self.mask(superimg, [x,y])
        
        return best_salient_values[:i], best_salient_indexes[:i]

    def _get_best_points_regions(self, superimg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        ## Donwsample ##
        c = superimg.shape[0]
        h, w = superimg.shape[-2]//(2**self.downsample_iterations), superimg.shape[-1]//(2**self.downsample_iterations)
        
        superimg = torch.nn.functional.interpolate(
            superimg.unsqueeze(0), 
            size=(h,w),
            mode='bilinear', align_corners=False
        ).squeeze(0)

        superimg = torch.abs(superimg)
        ## ////////// ##

        # this is a brutal way to enforce a minimum distance between maxima points,
        # but is effective
        

        # Additive saliency: Itti&Koch-like model
        # saliency = superimg.sum(0) # [h, w] # sum all saliency maps

        # Maxima saliency: V1SH-like model
        # maximum over all activations is considered
        max_salient_values, max_salient_indexes = torch.topk(
            superimg.view((-1)), self.n_salient_points, sorted=False
        )

        # Ignore values below threshold
        max_salient_indexes = max_salient_indexes[max_salient_values > self.threshold]
        max_salient_values  = max_salient_values[max_salient_values > self.threshold]

        # This indexes refer to the donwsampled image, so they need to be upscaled
        y0, y1 = self._upsample_indexes(max_salient_indexes[0])
        x0, x1 = self._upsample_indexes(max_salient_indexes[1])

        # Now I could either look again for the maxima in each of the n best regions
        # or just return its center point

        idx = torch.stack(((y0+y1)//2, (x0+x1)//2), dim=1)

        return max_salient_values, idx
    
    def _get_best_points_unfiltered(self, superimg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        # Additive saliency: Itti&Koch-like model
        # saliency = superimg.sum(0) # [h, w] # sum all saliency maps

        # Maxima saliency: V1SH-like model
        # maximum over all activations is considered
        max_salient_values, max_salient_indexes = torch.topk(
            torch.abs(superimg).view((-1)), self.n_salient_points, sorted=False
        )

        # by taking the min (negative) values, we can account for symmetric patterns in filtering
        # e.g. negative-center+positive-surround in chroma, pi+theta in orientation, abs-value in motion,
        # positive recurrence in 'recurrent suppression'
        

        # Ignore values below threshold
        max_salient_indexes = max_salient_indexes[max_salient_values > self.threshold]
        max_salient_values  = max_salient_values[max_salient_values > self.threshold]

        max_salient_indexes = torch.unravel_index(max_salient_indexes, superimg.shape)[1:] # skip the channel (aka what filter)

        # Now I could either look again for the maxima in each of the n best regions
        # or just return its center point

        idx = torch.stack((max_salient_indexes[1], max_salient_indexes[0]), dim=1)

        return max_salient_values, idx

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        best_salient_values, best_salient_indexes = self._sample_saliency(img)

        return best_salient_values, best_salient_indexes

class SoftmaxSaliencyFilter(SaliencyFilter):
    def __init__(self, params: GaussParams, threshold: float,
                donwsample_iterations: int,
                n_salient_points: int,
                sample_type: str = 'sequential',
                temperature: float = 1.0,
                device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                **kwargs):
        
        super().__init__(params, threshold, donwsample_iterations, n_salient_points, sample_type, device, dtype, **kwargs)
        self.temperature = temperature
    
    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        best_salient_values, best_salient_indexes = super().forward(img)
        if len(best_salient_indexes) <= 1:
            return best_salient_values, best_salient_indexes

        # Generate a probability distribution over the salient points
        sample_probs = torch.softmax(best_salient_values/self.temperature, dim=0)
        sample_idx = torch.multinomial(sample_probs, 1)

        return best_salient_values[sample_idx], best_salient_indexes[sample_idx]