from __future__ import annotations
import torch


class DihedralTransform:
    """Synchronized D4 dihedral augmentations (flips + 90-deg rotation) for S2, mask, and embeddings."""

    def __init__(
        self,
        p_horizontal: float = 0.5,
        p_vertical: float = 0.5,
        p_rot90: float = 0.5,
    ) -> None:
        self.p_horizontal = p_horizontal
        self.p_vertical = p_vertical
        self.p_rot90 = p_rot90

    def __call__(
        self,
        s2: torch.Tensor,
        mask: torch.Tensor,
        embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if torch.rand(1).item() < self.p_horizontal:
            s2 = torch.flip(s2, dims=(-1,))
            mask = torch.flip(mask, dims=(-1,))
            if embedding is not None:
                embedding = torch.flip(embedding, dims=(-1,))

        if torch.rand(1).item() < self.p_vertical:
            s2 = torch.flip(s2, dims=(-2,))
            mask = torch.flip(mask, dims=(-2,))
            if embedding is not None:
                embedding = torch.flip(embedding, dims=(-2,))

        if torch.rand(1).item() < self.p_rot90:
            s2 = torch.rot90(s2, k=1, dims=(-2, -1))
            mask = torch.rot90(mask, k=1, dims=(-2, -1))
            if embedding is not None:
                embedding = torch.rot90(embedding, k=1, dims=(-2, -1))

        return s2, mask, embedding
