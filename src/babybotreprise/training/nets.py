import torch

from torch import nn

from typing import List, Tuple, Type

def _make_conv_blocks(channels: List[int], activation_fn: nn.Module, 
                      conv_block: nn.Module | List[nn.Module], 
                      normalization: Type[nn.Module] = nn.Identity,
                      dropout: Type[nn.Module]  = nn.Identity,
                      skip_last_norm: bool = False):
        
        layers = []

        normalization = normalization if normalization is not None else nn.Identity
        dropout = dropout if dropout is not None else nn.Identity

        try: 
            len(conv_block)
        except:
            conv_block = [conv_block,]

        for cin, cout in zip(channels[:-1], channels[1:]):
            c = cin
            for conv in conv_block:
                try:
                    _n = normalization(num_channels=cout)
                except ValueError: # Handle the case with channels non divisible by num_groups
                    _n = normalization(num_groups=cout, num_channels=cout)
                
                _d = dropout()

                layers += [
                    conv(c, cout),
                    _d,
                    _n,
                    activation_fn(),
                ]
                c = cout # all conv layers except for the first one in this block have cin = cout
        if skip_last_norm:
            layers.pop(-2)

        return layers


def _make_linear_blocks(channels: List[int], activation_fn: nn.Module,
                          normalization: nn.Module = nn.Identity):
          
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
    def __init__(self, 
                 input_channels: int, embedding_size: int, hidden_channels: List[int], 
                 activation_fn: nn.Module, conv_block: nn.Module | List[nn.Module],
                 normalization: nn.Module = nn.Identity, dropout: nn.Module = nn.Identity):
        super().__init__()

        layers = []
        # TODO: create custom padding that refelect vertically but extends horizontally
        # See: https://pytorch.org/vision/main/generated/torchvision.transforms.Pad.html

        # TODO: add normalization

        channels = [input_channels] + hidden_channels

        layers += _make_conv_blocks(channels, activation_fn, conv_block, normalization, dropout)

        layers += [
            nn.Flatten(),
            nn.LazyLinear(embedding_size),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
            

        return x
        # return self.layers(x)
    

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