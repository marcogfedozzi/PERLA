"""This module implements some base block to compose neural networks."""

import torch

from torch import nn

from typing import List, Tuple, Type

def _make_conv_blocks(channels: List[int], activation_fn: nn.Module, 
                      conv_block: nn.Module | List[nn.Module], 
                      normalization: Type[nn.Module] = nn.Identity,
                      dropout: Type[nn.Module]  = nn.Identity,
                      skip_last_norm: bool = False):
    """Generates a block of sequential convolutions given the intermediate channels.
    
    Optionally applies dropout and normalization to each intermediate convolution.
    """
    
    layers = []

    try: 
        len(conv_block)
    except:
        conv_block = [conv_block,]

    for cin, cout in zip(channels[:-1], channels[1:]):
        c = cin
        for conv in conv_block:
            block = []
            block.append(conv(c, cout))

            if normalization is not None:
                try:
                    _n = normalization(num_channels=cout)
                except ValueError: # Handle the case with channels non divisible by num_groups
                    _n = normalization(num_groups=cout, num_channels=cout)

                block.append(_n)
            
            if dropout is not None:
                block.append(dropout())
            
            if activation_fn is not None:
                block.append(activation_fn())

            layers += block

            c = cout # all conv layers except for the first one in this block have cin = cout
    if skip_last_norm:
        layers.pop(-2)

    return layers


def _make_linear_blocks(channels: List[int], activation_fn: nn.Module,
                          normalization: nn.Module = nn.Identity):
    """Generates a block of sequentials linear layers given the intermediate channels.
    
    Optionally applies Normalization.
    """
          
    layers = []

    normalization = normalization if normalization is not None else nn.Identity

    for cin, cout in zip(channels[:-1], channels[1:]):
        layers += [
            nn.LazyLinear(cout),
            normalization(cout),
            activation_fn(),
        ]

    return layers



class VisionEncoder(nn.Module):
    """A vision encoder, returning a flattened view of the output of a series of convolutions."""
    
    def __init__(self, 
                 input_channels: int, embedding_size: int, hidden_channels: List[int], 
                 activation_fn: nn.Module, conv_block: nn.Module | List[nn.Module],
                 normalization: nn.Module = nn.Identity, dropout: nn.Module = nn.Identity):
        super().__init__()

        layers = []
        # TODO: create custom padding that reflect vertically but extends horizontally
        # See: https://pytorch.org/vision/main/generated/torchvision.transforms.Pad.html

        channels = [input_channels] + hidden_channels

        layers += _make_conv_blocks(channels, activation_fn, conv_block, normalization, dropout)

        layers += [
            nn.Flatten(),
            nn.LazyLinear(embedding_size),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
        
        
class ResBlock(nn.Module):
    """Implements a convolution block with residual connections.

    Follows either 'B' or 'D' defintion of the original ResNet.
    """
    
    def __init__(self, in_channels, out_channels, stride=1, padding_mode="zeros",
                      normalization: Type[nn.Module] = nn.Identity,
                      activation_fn: nn.Module = nn.ReLU, resnet_version = "old"):
        super().__init__()
        
        # --- Main Branch ---
        # 1. First Conv (handles the stride/downsampling if needed)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False, padding_mode=padding_mode)
        def _make_norm():
            try:
                norm = normalization(num_channels=out_channels)
            except ValueError: # Handle the case with channels non divisible by num_groups
                norm = normalization(num_groups=out_channels, num_channels=out_channels)
            return norm

        self.gn1 = _make_norm()
       
        self.act1 = activation_fn()
        
        # 2. Second Conv (always stride 1, refined processing)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False, padding_mode=padding_mode)
        self.gn2 = _make_norm()
        
        # Note: No activation here yet! We add, THEN activate.
        
        # --- Skip Connection (The Downsampler) ---
        self.downsample = lambda x: x
        
        # We need a projection if:
        # 1. The spatial dimensions change (stride != 1)
        # 2. The channel dimensions change (in != out)

        if stride != 1 or in_channels != out_channels:
            if resnet_version.lower() in ("old", "b"):
                # Original ResNet-B implementation
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                            stride=stride, bias=False, padding_mode=padding_mode),
                    _make_norm()
                )
            else:
                # ResNet-D improved implementation
                self.downsample = nn.Sequential(
                    nn.AvgPool2d(kernel_size=2, stride=stride),
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                            stride=1, bias=False, padding_mode=padding_mode),
                    _make_norm()
                )
    
        self.final_act = activation_fn()

    def forward(self, x):
        # Main Branch
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.act1(out)
        
        out = self.conv2(out)
        out = self.gn2(out)
        
        # Skip Connection
        identity = self.downsample(x)
            
        # Element-wise Addition
        out += identity
        
        # Final Activation
        out = self.final_act(out)
        return out
    

class VisionDecoder(nn.Module):
    def __init__(self, output_channels: int, embedding_size: int, hidden_channels: List[int], 
                 activation_fn: nn.Module, output_activation_fn: nn.Module, 
                 conv_block: nn.Module | List[nn.Module], normalization: nn.Module = nn.Identity,
                 unflatten_size: List | Tuple = (8, 2)):
        super().__init__()

        normalization = normalization if normalization is not None else nn.Identity

        act_fn = activation_fn

        _first_c = 4*embedding_size//(unflatten_size[0]*unflatten_size[1])

        channels = hidden_channels + [output_channels]
        layers = [
            nn.LazyLinear(embedding_size*4),
            nn.Unflatten(1, (_first_c, *unflatten_size)),
            nn.Conv2d(_first_c, hidden_channels[0], kernel_size=3, stride=1, padding=1) if _first_c != hidden_channels[0] else nn.Identity(),
            normalization(num_channels=hidden_channels[0]),
            act_fn(),
        ]

        layers += _make_conv_blocks(channels, activation_fn, conv_block, normalization, skip_last_norm=True)

        layers[-1] = output_activation_fn() # overwrites the last activation function

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    
    
class ProprioEncoder(nn.Module):
    def __init__(self, hidden_channels: List[int], embedding_size: int, activation_fn: nn.Module, normalization: nn.Module = nn.Identity):
        super().__init__()

        channels = hidden_channels + [embedding_size]

        layers = _make_linear_blocks(channels, activation_fn, normalization)
        layers.append(nn.LazyLinear(embedding_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    
class ProprioDecoder(nn.Module):
    def __init__(self, hidden_channels: List[int], output_size: int, activation_fn: nn.Module, normalization: nn.Module = nn.Identity):
        super().__init__()

        channels = hidden_channels + [output_size]

        layers = _make_linear_blocks(channels, activation_fn, normalization)
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)