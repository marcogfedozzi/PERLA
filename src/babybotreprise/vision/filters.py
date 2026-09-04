"""This module provides filtering functions aimed at simple visual processing
to be used during the 'phase 0' of the development process. 
"""

from typing import Any
import cv2 as cv

import torch
from torch import nn
from torchvision.transforms.functional import rgb_to_grayscale, center_crop
# import torchvision.transforms.v2 as T

from functools import partial
from typing import Callable, Tuple, List
from babybotreprise.vision.types import GaussParams, DoGParams, GaborParams, GaussParams

import math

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

        out = (super().forward(x) + 1) / 2 # [8,H,W] # [r+ r- g+ g- b+ b- y+ y-]
        # stringify out to 2D, multiply by M, then reshape back to 3D
        out = torch.matmul(self.M, out.view((out.shape[-3], -1))).view((-1, out.shape[-2], out.shape[-1])) # [1,4,H,W]
        return out
    
    def names(self):
        return "(r+ g-)", "(g+ r-)", "(b+ y-)", "(y+ b-)"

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
    
    @property
    def filter_names(self) -> Tuple[str]:
        return self._dog_filter.names()
    
    @property
    def kernel_size(self):
        return self._dog_filter.kernel_size[0]
    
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

        self.filter = nn.Conv2d(
            1, self.kernel_bank.shape[0], params['kernel_size'],
            padding=0, bias=False,
            device=device, dtype=dtype)
    
        self.filter.weight.data = self.kernel_bank.unsqueeze(1) # [num_combinations, 1, ksize, ksize]
        self.filter.weight.requires_grad = False

        self.weight = weight
        self.device = torch.device(device)

        self.thetas = params['theta']
    
    def forward(self, img) -> Any:
        """
        img: [1, h, w,] greyscale
        """
        
        orientation_img = self.weight * 2 * self.filter(img) # [batch, num_combinations, h, w]
        # print(f"Max: {torch.amax(orientation_img.view((orientation_img.shape[0], -1)), dim=1)}", 
        #       f"Min: {torch.amin(orientation_img.view((orientation_img.shape[0], -1)), dim=1)}")

        return orientation_img

    @property
    def filter_names(self) -> Tuple[str]:
        return [f"{int(x*len(self.thetas)/math.pi)}/{len(self.thetas)} pi"  for x in self.thetas]

    @property
    def kernel_size(self) -> int:
        return self.filter.kernel_size[0]

    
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

    @property
    def filter_names(self) -> Tuple[str]:
        return "t - (t-1)",
    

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
                downsample_iterations: int,
                n_salient_points: int,
                sample_type: str = 'sequential',
                temperature: float = 1.0,
                device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                **kwargs):
        
        super().__init__(params, threshold, downsample_iterations, n_salient_points, sample_type, device, dtype, **kwargs)
        self.temperature = temperature
    
    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        best_salient_values, best_salient_indexes = super().forward(img)

        if len(best_salient_indexes) <= 1:
            return best_salient_values, best_salient_indexes

        # Generate a probability distribution over the salient points
        sample_probs = torch.softmax(best_salient_values/self.temperature, dim=0)
        sample_idx = torch.multinomial(sample_probs, 1)

        return best_salient_values[sample_idx], best_salient_indexes[sample_idx]

class PeripheryMask():
    """Mask out the center of the image, leaving only the periphery.
    The mask is a linear function of the distance to the center of the image.

    This masking process can be used to force the  saliency filter to only
    (or, rather, preferentially) sample the periphery of the image, by splitting the role of the fovea
    (image understanding) from that of the periphery (attention target selection) [1].

    [1] Li, Zhaoping. Understanding vision: theory, models, and data. Oxford University Press (UK), 2014.
    """
    
    def __init__(self, img_size: int | List[int], inner_radius: float, outer_radius: float, device: str = 'cpu', dtype: torch.dtype = torch.float32) -> None:
        try:
            len(img_size)
        except ValueError:
            img_size = [img_size, img_size]

        self.kernel = torch.ones(img_size, device=device, dtype=dtype)

        if 0 < inner_radius < 1:
            inner_radius = int(inner_radius * min(img_size[0], img_size[1]))
        if 0 < outer_radius < 1:
            outer_radius = int(outer_radius * min(img_size[0], img_size[1]))

        self.inner_radius = inner_radius
        self.outer_radius = outer_radius

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        return img * self.kernel

class CartesianPeripheryMask(PeripheryMask):
    def __init__(self, img_size: int | List[int], inner_radius: float, outer_radius: float, device: str = 'cpu', dtype: torch.dtype = torch.float32) -> None:
        super().__init__(img_size, inner_radius, outer_radius, device=device, dtype=dtype)

        # For all pixels closer than inner_range, set their value to 0 in the kernel
        center = torch.tensor([img_size[0] // 2, img_size[1] // 2], device=device, dtype=dtype)
        y, x = torch.meshgrid(torch.arange(img_size[0], device=device), torch.arange(img_size[1], device=device), indexing='ij')
        distances = torch.sqrt((x - center[1])**2 + (y - center[0])**2)
        self.kernel[distances < self.inner_radius] = 0

        # For all pixels between inner and outer radius increase their value linearly
        mask = (distances < self.outer_radius) & (distances >= self.inner_radius)
        self.kernel[mask] = (distances[mask] - self.inner_radius) / (self.outer_radius - self.inner_radius)

    
class LogPolarPeripheryMask(PeripheryMask):
    def __init__(self, img_size: int | List[int], inner_radius: float, outer_radius: float, device: str = 'cpu', dtype: torch.dtype = torch.float32) -> None:
        super().__init__(img_size, inner_radius, outer_radius, device=device, dtype=dtype)

        self.kernel[:,:self.inner_radius] = 0
        self.kernel[:,self.inner_radius:self.outer_radius] = torch.linspace(0, 1, self.outer_radius-self.inner_radius, device=device, dtype=dtype).unsqueeze(0)
