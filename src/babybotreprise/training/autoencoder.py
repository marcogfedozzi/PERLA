import torch

from torch import nn

from typing import List
import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

class Encoder(nn.Module):
    def __init__(self, ch_in: int, hidden_size: int, ch_h: List[int], activation_function: nn.GELU):
        super().__init__()

        act_fn = activation_function

        layers = []
        # TODO: create custom padding that refelect vertically but extends horizontally
        # See: https://pytorch.org/vision/main/generated/torchvision.transforms.Pad.html

        # TODO: add normalization

        layers+= [
            nn.Conv2d(ch_in, ch_h[0], kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
            act_fn(),
            nn.Conv2d(ch_h[0], ch_h[0], kernel_size=3, stride=2, padding=1, padding_mode='reflect'),
            act_fn(),
        ]

        for cin, cout in zip(ch_h[:-1], ch_h[1:]):
            layers += [
                nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1, padding_mode='reflect'),
                act_fn(),
                nn.Conv2d(cout, cout, kernel_size=3, stride=2, padding=1, padding_mode='reflect'),
                act_fn(),
            ]

        layers += [
            nn.Flatten(),
            nn.LazyLinear(hidden_size),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    

class Decoder(nn.Module):
    def __init__(self, hidden_size: int, ch_h: List[int], ch_out: int, activation_function: nn.GELU):
        super().__init__()

        act_fn = activation_function

        _first_c = hidden_size//4

        layers = [
            nn.LazyLinear(hidden_size*4),
            act_fn(),
            nn.Unflatten(1, (_first_c, 8, 2)),
            nn.Conv2d(_first_c, ch_h[0], kernel_size=3, stride=1, padding=1) if _first_c != ch_h[0] else nn.Identity(),
        ]

        for cin, cout in zip(ch_h[:-1], ch_h[1:]):
            layers += [
                nn.ConvTranspose2d(cin, cout, kernel_size=3, stride=2, padding=1, output_padding=1),
                act_fn(),
                nn.Conv2d(cout, cout, kernel_size=3, stride=1, padding=1),
                act_fn(),
            ]

        layers += [
            nn.ConvTranspose2d(ch_h[-1], ch_out, kernel_size=3, stride=1, padding=1),
            nn.Tanh() # TODO: remember to scale input images too
        ]

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    

class LitAutoencoder(pl.LightningModule):
    def __init__(self, 
                 ch_in: int, hidden_size: int, 
                 enc_ch_h: List[int], dec_ch_h: List[int], 
                 activation_function: nn.GELU, 
                 dominant_eye: str = 'left'):
        super().__init__()

        self.save_hyperparameters()

        self.module = TensorDictSequential(

            TensorDictModule(Encoder(ch_in, hidden_size, enc_ch_h, activation_function),
            in_keys=[("input", "eye_left")], out_keys=[("embedding", "h")]), 

            TensorDictModule(Decoder(hidden_size, dec_ch_h, ch_in, activation_function),
            in_keys=[("embedding", "h")], out_keys=[("output","eye_left")])
        )


        self.dominant_eye = dominant_eye

    def forward(self, x: TensorDict):
        print(x.shape, x.batch_size)
        return self.module(x)
    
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

    module = LitAutoencoder(
        ch_in=3,
        hidden_size=256,
        enc_ch_h=[32, 64, 128],
        dec_ch_h=[64, 32, 32, 16],
        activation_function=nn.GELU,
        dominant_eye='left'
    )

    data = TensorDict({
        "input" : TensorDict({
            "eye_left":     torch.randn(32, 3, 64, 16).clip(-1, 1),
            "eye_right":    torch.randn(32, 3, 64, 16).clip(-1, 1),
        }, batch_size=[32])
    }, batch_size=[32])

    print(module)

    out = module(data)

    print(out)

    out = out[("output", "eye_left")][0].detach().permute(1, 2, 0).cpu().numpy()
    out = (out + 1) / 2
    plt.imshow(out)
    plt.show()

if __name__ == '__main__':
    main()
