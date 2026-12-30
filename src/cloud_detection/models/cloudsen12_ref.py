from pathlib import Path
import torch
import segmentation_models_pytorch as smp
from cloud_detection.utils.config import project_root


def load_pretrained_unetmobv2(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Load the pretrained UNet model with MobileNetV2 encoder for cloud detection."""

    if checkpoint_path is None:
        checkpoint_path = project_root() / "checkpoints" / "pretrained" / "UNetMobV2_V1.pt"

    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        in_channels=13,
        classes=4,
        activation=None
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    return model
