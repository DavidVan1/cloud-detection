import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class BaselineUNet(nn.Module):
    """Sentinel-2 cloud detection model with UNet architecture."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = None,
        in_channels: int = 13,
        classes: int = 4,
    ) -> None:
        super().__init__()

        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None
        )
        

    def forward(self, s2: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(s2)

