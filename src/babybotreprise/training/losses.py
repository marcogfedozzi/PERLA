import torch
import lpips
from typing import Type

class RegLPIPSLoss(torch.nn.Module):

    def __init__(self, net: str = "vgg", regularization_weight: float = 0.01, regularization_type: Type[torch.nn.Module] = torch.nn.MSELoss):
        super().__init__()
        self.reg_t = regularization_type()
        self.reg_w = regularization_weight

        self.lpips = lpips.LPIPS(net=net)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate the LPIPS loss between the input and target images, add weighted regularization.
        """
        lpips_loss = self.lpips(input, target).mean()

        reg_loss = self.reg_t(input, target)
        return lpips_loss + self.reg_w * reg_loss