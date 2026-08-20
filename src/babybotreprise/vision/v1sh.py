
__all__ = ["V1SH"]

from typing import Any

import torch
from torchvision.transforms.functional import rgb_to_grayscale, center_crop

import numpy as np
from numpy.typing import NDArray
from torch import nn

from functools import partial
from typing import Tuple
from babybotreprise.vision.filters import (
    ChromaFilter, OrientationFilter, MotionFilter, 
    RecurrentSuppressionFilter, SoftmaxSaliencyFilter, 
    SaliencyFilter, PeripheryMask
)

import logging

class V1SH(nn.Module):
    def __init__(self,
                chroma:      ChromaFilter,
                orientation: OrientationFilter,
                motion:      MotionFilter,
                recurrent_suppression: RecurrentSuppressionFilter,
                saliency_suppression: SaliencyFilter,
                periphery_mask: PeripheryMask,
                downsample_iterations: int,
                height: int, width: int,
                padding_mode=None,
                chroma_orientation_weight=1, orientation_motion_weight=1,
                output_images: bool = False,
                device: str | torch.device = "cpu",
                dtype: torch.dtype = torch.float32
                ) -> None:
        """
        
        NOTE: this class holds a representation of the previous image in order to simplify
        motion computation. Beware of this behavior if non-sequential utilization is required.
        (aka, if using this on a binocular system, a copy of this class should be instantiated for each eye)
        """

        # TODO: cleanup V1SH to be a nn.Module, removing self.device explicit passing and saving kernels as torch Buffers

        # TODO: Apply periphery mask differently for chroma and motion:
        # chroma: mask *out* the periphery
        # motion: mask *out* the fovea
        # see   [Field, G. D., & Chichilnisky, E. J. (2007). Information Processing in the Primate Retina: Circuitry and Coding. 
        #       Annual Review of Neuroscience, 30, 1–30. https://doi.org/10.1146/annurev.neuro.30.051606.094252]


        super().__init__()

        self.height = height
        self.width = width

        self.previous_image = None
        self.output_images = output_images

        self.device = torch.device(device)
        self.dtype = dtype


        # ---- Chroma filter ---- #
        self.chroma_filter: ChromaFilter = chroma(device=self.device, dtype=self.dtype)
        
        # ---- Orientation filter ---- #
        self.orientation_filter: OrientationFilter = orientation(device=self.device, dtype=self.dtype)

        # ---- Motion filter ---- #
        self.motion_filter = motion(device=self.device, dtype=self.dtype)

        self.chroma_orientation_weight = chroma_orientation_weight
        self.orientation_motion_weight = orientation_motion_weight

        # ---- Periphery Mask ---- #
        self.periphery_mask = periphery_mask(img_size=(height, width), device=self.device, dtype=self.dtype)

        # ---- Padding ---- #

        self.border_len = max([c.kernel_size for c in (self.chroma_filter, self.orientation_filter)])//2

        self.padding_mode = "const" if padding_mode is None else padding_mode
        
        assert self.padding_mode in ['constant', 'reflect', 'replicate', 'circular', 'toroidal'], \
            f"Border type {self.padding_mode} not supported. Supported types are: 'constant', 'reflect', 'replicate', 'circular', 'toroidal'"
        
        if self.padding_mode == "toroidal":
            self._pad = self._toroidal_pad

            # make sure that the downsample iterations are not too high
            # or the toroidal padding will try to wrap multiple times around
            # the image
            s = min(self.height, self.width)
            for i in range(downsample_iterations+1):
                if s < self.border_len:
                    logging.debug(f"Downsample iterations reduced to {i}")
                    break
                s = s//2

            downsample_iterations = i-1

        else: 
            self._pad = partial(
                torch.nn.functional.pad,
                #pad=[self.border_len,]*4,
                mode=self.padding_mode,
                value=0
            )

        self.downsample_iterations = downsample_iterations
        
        tot_w = 0

        for filt in (self.chroma_filter, self.orientation_filter, self.motion_filter):
            tot_w += filt.weight

        for filt in (self.chroma_filter, self.orientation_filter, self.motion_filter):
            filt.weight /= tot_w
        

        ### Out Tensor order ###

        self._chroma_len        = 4
        self._orientation_len   = self.orientation_filter.kernel_bank.shape[0]
        self._motion_len        = 1

        self._chroma_indexes        = np.arange(0, self._chroma_len)
        self._orientation_indexes   = np.arange(self._chroma_len, self._chroma_len + self._orientation_len)
        self._motion_indexes        = np.arange(self._chroma_len + self._orientation_len, self._chroma_len + self._orientation_len+self._motion_len)

        # Recurrent Suppression
        self.recurrent_suppression_filter = recurrent_suppression(device=self.device, dtype=self.dtype)
        ##

        self._tot_channels = self._chroma_len + self._orientation_len + self._motion_len


        self.saliency_filter = saliency_suppression(downsample_iterations=self.downsample_iterations, device=self.device, dtype=self.dtype)
        
        self.n_salient_points = self.saliency_filter.n_salient_points

        logging.debug(f"V1HS initialized on {self.device}")

    @property
    def chroma_names(self) -> Tuple[str]:
        return self.chroma_filter.filter_names
    @property
    def orientation_names(self) -> Tuple[str]:
        return self.orientation_filter.filter_names
    @property
    def motion_names(self) -> Tuple[str]:
        return self.motion_filter.filter_names

    @property
    def chroma_channels(self) -> int:
        return self._chroma_len
    @property
    def orientation_channels(self) -> int:
        return self._orientation_len
    @property
    def motion_channels(self) -> int:
        return self._motion_len
    
    def get_chroma(self, img: torch.Tensor | NDArray) -> torch.Tensor | NDArray:
        return img[..., self._chroma_indexes]
    def get_orientation(self, img: torch.Tensor | NDArray) -> torch.Tensor | NDArray:
        return img[..., self._orientation_indexes]
    def get_motion(self, img: torch.Tensor | NDArray) -> torch.Tensor | NDArray:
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
        
        orientation_img = self.orientation_filter(grayscale_img) # [n_theta*n_sigma, h, w] (e.g. 8: directions of angles, 3: sigmas = 24 maps)

        # Motion filtering

        # print("Current img", torch.max(grayscale_img), torch.min(grayscale_img))
        # print("Previous img", torch.max(rgb_to_grayscale(self.previous_image)), torch.min(rgb_to_grayscale(self.previous_image)))

        motion_img = self.motion_filter(grayscale_img, rgb_to_grayscale(self.previous_image), h, w) # [1, h, w]

        # Sum of color and orientation
        #...
        #chroma_orientation_img = ... # [h, w, 3*8]

        # Sum of orientation and motion
        #...
        #orientation_motion_img = ... # [h, w, 8*1]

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
    def _to_np(cls, img: torch.Tensor | NDArray) -> NDArray:

        if isinstance(img, np.ndarray):
            return img
        # consider batch dimension as channels
        return torch.permute(img.view((-1, *img.shape[-2:])), (1, 2, 0)).cpu().numpy()
    

    def __call__(self, img: torch.Tensor) -> Any:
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

        # Note assume img is already in the correct format
        img = torch.clone(img).detach().to(device=self.device, dtype=self.dtype) # [c, h, w]

        c, h, w = img.shape
        
        if self.previous_image is None:
            self.previous_image = img.clone()
            return None

        # Create super image as large as the smallest downsampled image
        # to this image will be added all the filtered images, reshaped appropriately
        superimg = self._filter_image(img) # [tot_channels, h, w]

        if self.output_images:
            multiscale_img  = [img,]
            multiscale_bank = [superimg,]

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
                multiscale_img.append(_img.squeeze(0))
                multiscale_bank.append(self._filter_image(_img.squeeze(0)))
            ## Reshape image to smallest size, with superpixels of size 2**i
            #  and add it to the 

        superimg = superimg / (1+self.downsample_iterations)

        superimg = self.periphery_mask(superimg) # potentially filter out the fovea

        self.previous_image = img.clone()

        if self.output_images:
            return multiscale_bank, multiscale_img, superimg
        else:
            best_salient_values, best_salient_indexes = self.saliency_filter(superimg)
            return  best_salient_values.cpu().numpy(), best_salient_indexes.cpu().numpy(), superimg
    
    def set_previous_image(self, img: torch.Tensor):
        
        self.previous_image= torch.clone(img).detach().to(device=self.device, dtype=self.dtype) # [c, h, w]
        

    def reset(self):
        self.previous_image = None
