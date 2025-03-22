import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential

from babybotreprise.training.nets import VisionEncoder, VisionDecoder

from torchrl.envs.transforms import CatTensors

class _LitAutoencoder(pl.LightningModule):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, optimizer: torch.optim.Optimizer):
        super().__init__()

        self.module = nn.Identity()

        self.save_hyperparameters(ignore=["encoder", "decoder"])
        self._optim = optimizer

    def forward(self, x: TensorDict):

        return self.module(x.reshape(-1)) # collapse the batch size
    

    def training_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('train_loss', loss)

        return loss
    
    def validation_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('val_loss', loss)

        return loss
    
    
    def test_step(self, batch: TensorDict, batch_idx):
        loss = self._compute_loss(self(batch))
        self.log('test_loss', loss)

        return loss

    def configure_optimizers(self):
        optimizer = self._optim(self.parameters())
        return optimizer

class LitMonocularAutoencoder(_LitAutoencoder):
    def __init__(self, 
                 encoder: nn.Module, decoder: nn.Module,
                 optmizer: torch.optim.Optimizer,
                 dominant_eye: str = 'left', **kwargs):
        
        super().__init__(encoder=encoder, decoder=decoder, optimizer=optmizer)

        self.dominant_eye = dominant_eye

        self.module = TensorDictSequential(

            TensorDictModule(encoder, in_keys=[("input", "eye_"+self.dominant_eye)], out_keys=[("embedding", "h")]), 

            TensorDictModule(decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_"+self.dominant_eye)]),
        )
    

    def _compute_loss(self, x: TensorDict):
        loss = nn.functional.mse_loss(x[("output", "eye_"+self.dominant_eye)], x[("input", "eye_"+self.dominant_eye)])
        return loss


    
class LitBinocularAutoencoder(_LitAutoencoder):
    def __init__(self, encoder: nn.Module, decoder: nn.Module, optimizer: torch.optim.Optimizer, **kwargs):

        super().__init__(encoder=encoder, decoder=decoder, optimizer=optimizer)

        self.module = TensorDictSequential(

            TensorDictModule(encoder, in_keys=[("input", "eye_left")], out_keys=[("embedding", "left")]),
            TensorDictModule(encoder, in_keys=[("input", "eye_right")], out_keys=[("embedding", "right")]),
            CatTensors(in_keys=[("embedding", "left"), ("embedding", "right")], out_key=("embedding", "h")),
            TensorDictModule(decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_left")]),
            TensorDictModule(decoder, in_keys=[("embedding", "h")], out_keys=[("output","eye_right")]),
        )


    def _compute_loss(self, x: TensorDict):
        loss = 0
        for eye in ["left", "right"]:
            loss += nn.functional.mse_loss(x[("output", "eye_"+eye)], x[("input", "eye_"+eye)]) / 2

        return loss
    
def main():
    import matplotlib.pyplot as plt
    from functools import partial

    module = LitMonocularAutoencoder(
        encoder=VisionEncoder(
            input_channels=3, embedding_size=32, hidden_channels=[64, 128],
            activation_fn=nn.ReLU,
            conv_block=[
                partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
                partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
            ]
        ),

        decoder=VisionDecoder(
            output_channels=3, embedding_size=32, hidden_channels=[64, 32],
            activation_fn=nn.ReLU,
            output_activation_fn=nn.Tanh,
            conv_block=[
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
