import torch

from torch import nn

from typing import List
import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from torchrl.envs.transforms import Transform


class Encoder(nn.Module):
    def __init__(self, 
                 input_channels: int, embedding_size: int, hidden_channels: List[int], 
                 activation_fn: nn.Module, conv_fn: nn.Module | List[nn.Module]):
        super().__init__()

        act_fn = activation_fn

        layers = []
        # TODO: create custom padding that refelect vertically but extends horizontally
        # See: https://pytorch.org/vision/main/generated/torchvision.transforms.Pad.html

        # TODO: add normalization

        try: 
            len(conv_fn)
        except:
            conv_fn = [conv_fn,]

        channels = [input_channels] + hidden_channels

        for cin, cout in zip(channels[:-1], channels[1:]):
            c = cin
            for conv in conv_fn:
                layers += [
                    conv(c, cout),
                    act_fn(),
                ]
                c = cout # all conv layers except for the first one in this block have cin = cout

        layers += [
            nn.Flatten(),
            nn.LazyLinear(embedding_size),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    

class Decoder(nn.Module):
    def __init__(self, output_channels: int, embedding_size: int, hidden_channels: List[int], 
                 activation_fn: nn.Module, output_activation_fn: nn.Module, conv_fn: nn.Module | List[nn.Module]):
        super().__init__()

        act_fn = activation_fn

        _first_c = embedding_size//4

        channels = hidden_channels + [output_channels]
        layers = [
            nn.LazyLinear(embedding_size*4),
            act_fn(),
            nn.Unflatten(1, (_first_c, 8, 2)),
            nn.Conv2d(_first_c, hidden_channels[0], kernel_size=3, stride=1, padding=1) if _first_c != hidden_channels[0] else nn.Identity(),
        ]


        for cin, cout in zip(channels[:-1], channels[1:]):
            c = cin
            for conv in conv_fn:
                layers += [
                    conv(c, cout),
                    act_fn(),
                ]
                c = cout # all conv layers except for the first one in this block have cin = cout

        layers[-1] = output_activation_fn() # overwrites the last activation function

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    

class LitAutoencoder(pl.LightningModule):
    def __init__(self, 
                 encoder: nn.Module, decoder: nn.Module,
                 dominant_eye: str = 'left'):
        super().__init__()

        self.save_hyperparameters(ignore=["encoder", "decoder"])

        self.module = TensorDictSequential(

            TensorDictModule(encoder, in_keys=[("input", "eye_left")], out_keys=[("embedding", "h")]), 

            TensorDictModule(decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_left")])
        )

        self.dominant_eye = dominant_eye

    def forward(self, x: TensorDict):

        return self.module(x.reshape(-1)) # collapse the batch size
    
    def _compute_loss(self, x: TensorDict):
        loss = nn.functional.mse_loss(x[("output", "eye_left")], x[("input", "eye_left")])
        return loss

    def training_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('train_loss', loss)

        return loss
    
    def validation_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('vaid_loss', loss)

        return loss
    
    
    def test_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('test_loss', loss)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-3)
        return optimizer
    
def main():
    import matplotlib.pyplot as plt
    from functools import partial

    module = LitAutoencoder(
        encoder=Encoder(
            input_channels=3, embedding_size=32, hidden_channels=[64, 128],
            activation_fn=nn.ReLU,
            conv_fn=[
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
                partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
            ]
        ),

        decoder=Decoder(
            output_channels=3, embedding_size=32, hidden_channels=[64, 32],
            activation_fn=nn.ReLU,
            output_activation_fn=nn.Tanh,
            conv_fn=[
                partial(nn.ConvTranspose2d, kernel_size=3, stride=2, padding=1, output_padding=1),
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1),
            ]
        ),

        dominant_eye="eye_left"
    )

    data = TensorDict({
        "input" : TensorDict({
            "eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
            "eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
        }, batch_size=[2, 32])
    }, batch_size=[2, 32])

    import torchrl.envs.transforms as T

    import tensordict

    

    data = T.BatchSizeTransform(reshape_fn=lambda data: data.reshape(-1))(data) #reshape_fn=lambda data: data.reshape(-1))

    print(data.shape, data.batch_size)

    #print(module)

    out = module(data)

    print(out)

    print(out.shape, out.batch_size)


    out = out[("output", "eye_left")][0].detach().permute(1, 2, 0).cpu().numpy()
    out = (out + 1) / 2
    plt.imshow(out)
    plt.show()

if __name__ == '__main__':
    main()
