import torch
import torch.nn as nn
from cloud_detection.models.baseline import BaselineUNet


class EarlyFusionUNet(nn.Module):
    """U-Net, ktorý spája Sentinel-2 (13 ch) a AlphaEarth embeddingy (64/65 ch) priamo na vstupe."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = None,
        s2_channels: int = 13,
        emb_channels: int = 65,
        classes: int = 4,
        modality_dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        # TODO: uložiť self.modality_dropout_p
        # TODO: vytvoriť self.net = smp.Unet(..., in_channels=s2_channels + emb_channels, classes=classes)
        raise NotImplementedError

    def forward(self, s2: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        # TODO: overiť, že emb nie je None
        # TODO: počas tréningu (self.training) aplikovať modality dropout (vynulovať emb s pravdepodobnosťou p)
        # TODO: spojiť torch.cat([s2, emb], dim=1) a poslať cez self.net
        raise NotImplementedError


class FiLMFusionBlock(nn.Module):
    """Feature-wise Linear Modulation: feat * (1 + delta_gamma) + beta z embedding príznakov."""

    def __init__(self, feat_channels: int, emb_proj_channels: int) -> None:
        super().__init__()
        # TODO: 1x1 Conv2d(emb_proj_channels, feat_channels * 2)
        # TODO: inicializovať váhy aj bias na nulu (štartuje ako identita -> stabilný tréning)
        raise NotImplementedError

    def forward(self, feat: torch.Tensor, emb_feat: torch.Tensor) -> torch.Tensor:
        # TODO: zmenšiť emb_feat na priestorový rozmer feat (F.adaptive_avg_pool2d)
        # TODO: rozdeliť výstup 1x1 konvolúcie na delta_gamma, beta (torch.chunk(..., 2, dim=1))
        # TODO: vrátiť feat * (1.0 + delta_gamma) + beta
        raise NotImplementedError


class ConcatFusionBlock(nn.Module):
    """Alternatíva k FiLM: konkatenácia feat + emb_feat a 1x1 projekcia späť na feat_channels."""

    def __init__(self, feat_channels: int, emb_proj_channels: int) -> None:
        super().__init__()
        # TODO: Sequential(Conv2d(feat_channels + emb_proj_channels, feat_channels, 1, bias=False), BN, GELU)
        raise NotImplementedError

    def forward(self, feat: torch.Tensor, emb_feat: torch.Tensor) -> torch.Tensor:
        # TODO: zmenšiť emb_feat na rozmer feat, spojiť po dim=1 a prejsť projekciou
        raise NotImplementedError


class MidFusionUNet(nn.Module):
    """Dvojvetvový U-Net: S2 encoder + ľahká vetva pre AlphaEarth + fúzia na každej škále pred dekodérom."""

    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str | None = None,
        s2_channels: int = 13,
        emb_channels: int = 65,
        emb_proj_dim: int = 32,
        classes: int = 4,
        fusion_op: str = "film",  # "film" | "concat"
        modality_dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        # TODO: vytvoriť self.unet = smp.Unet(..., in_channels=s2_channels, classes=classes)
        # TODO: vytvoriť self.emb_branch: 1x1 Conv (emb_channels -> emb_proj_dim) + BN + GELU
        #       + 3x3 Conv (emb_proj_dim -> emb_proj_dim, padding=1) + BN + GELU
        # TODO: vytvoriť ModuleList fusion blokov pre každý stage v self.unet.encoder.out_channels[1:]
        raise NotImplementedError

    def forward(self, s2: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        # TODO: overiť emb is not None a aplikovať modality dropout počas tréningu
        # TODO: vypočítať emb_feat = self.emb_branch(emb)
        # TODO: vypočítať features = self.unet.encoder(s2)
        # TODO: aplikovať fusion bloky na features[1:] (features[0] nechať pôvodný)
        # TODO: poslať fused_features cez self.unet.decoder(fused_features) a self.unet.segmentation_head(...)
        #       Poznámka: v smp 0.6.0 berie decoder list `decoder(fused_features)` (nie `*fused_features`)
        raise NotImplementedError


def build_model(cfg: dict) -> nn.Module:
    """Factory funkcia, ktorá podľa cfg['model']['type'] vráti BaselineUNet, EarlyFusionUNet alebo MidFusionUNet."""
    # TODO: vyčítať model.type, encoder_name, in_channels, num_classes, embeddings.dim / include_valid_mask
    # TODO: vrátiť príslušnú triedu (baseline | early_fusion | mid_fusion)

    if cfg["model"]["type"] == "baseline":
        return BaselineUNet(
            encoder_name=cfg["model"]["encoder_name"],
            encoder_weights=cfg["model"]["encoder_weights"],
            in_channels=cfg["model"]["in_channels"],
            num_classes=cfg["model"]["num_classes"],
        )
    raise NotImplementedError
