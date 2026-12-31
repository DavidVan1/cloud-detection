import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class CombinedCEDiceLoss(nn.Module):
    """Combined loss of CrossEntropyLoss and DiceLoss."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = smp.losses.DiceLoss(mode="multiclass", from_logits=True, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_weight * self.ce_loss(logits, targets) + self.dice_weight * self.dice_loss(logits, targets)