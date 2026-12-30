import numpy as np
import rasterio
from pathlib import Path
import torch
from torch.utils.data import Dataset

def load_s2_data(path: str | Path, reflectance_scale: float = 10000.0) -> np.ndarray:
    """
    Load Sentinel-2 data from the given path.

    Args:
        path (str): Path to the Sentinel-2 data file.

    Returns:
        np.ndarray: Loaded Sentinel-2 data as a NumPy array of shape (13, H, W) and dtype float32.
    """
    with rasterio.open(path) as src:
        image = src.read()

    image = image / reflectance_scale
    image = np.clip(image, 0.0, 1.0)

    return image.astype(np.float32)


def load_mask(path: str | Path) -> np.ndarray:
    """Load the cloud mask from the given path and return it as a NumPy array of shape (H, W) and dtype int64."""
    with rasterio.open(path) as src:
        mask = src.read(1)

    return mask.astype(np.int64)


def load_embedding_patch(
    emb_path: str | Path,
    expected_hw: tuple[int, int] | None = None,
    include_valid_mask: bool = True,
) -> np.ndarray:
    """Load 64-band AlphaEarth embedding patch and optional validity mask channel."""
    with rasterio.open(emb_path) as src:
        raw = src.read()
        dtype = src.dtypes[0]

    if dtype == "int8":
        valid = np.all(raw != -128, axis=0, keepdims=True).astype(np.float32)
        emb = raw.astype(np.float32) / 127.0
        emb = np.where(raw == -128, 0.0, emb)
    else:
        emb = raw.astype(np.float32)
        valid = np.all(np.isfinite(emb), axis=0, keepdims=True).astype(np.float32)
        # Treat all-zero ocean/nodata pixels as invalid as well
        nonzero = (np.abs(emb).sum(axis=0, keepdims=True) > 1e-6).astype(np.float32)
        valid = valid * nonzero
        emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)

    if expected_hw is not None and emb.shape[1:] != expected_hw:
        emb_t = torch.from_numpy(emb).unsqueeze(0)
        emb = torch.nn.functional.interpolate(
            emb_t, size=expected_hw, mode="bilinear", align_corners=False
        ).squeeze(0).numpy()
        valid_t = torch.from_numpy(valid).unsqueeze(0)
        valid = torch.nn.functional.interpolate(
            valid_t, size=expected_hw, mode="nearest"
        ).squeeze(0).numpy()

    if include_valid_mask:
        return np.concatenate([emb, valid], axis=0)
    return emb


def generate_random_embedding(hw: tuple[int, int], emb_dim: int = 64, include_valid_mask: bool = True, rng=None):
    """Generate a random embedding of shape (emb_dim, H, W) with values in the range [-1, 1] and optional validity mask channel."""

    embedding = np.random.randn(emb_dim, hw[0], hw[1]).astype(np.float32)
    norm = np.linalg.norm(embedding, axis=0, keepdims=True)
    embedding /= norm + 1e-8 

    if include_valid_mask:
        valid_mask = np.ones((1, hw[0], hw[1]), dtype=np.float32)
        embedding = np.concatenate([embedding, valid_mask], axis=0)

    return embedding

class CloudSen12Dataset(Dataset):
    """PyTorch Dataset for the CloudSEN12+ High-quality L1C dataset with optional AlphaEarth embeddings."""
    def __init__(
        self,
        dataframe,
        patch_size: int = 512,
        is_train: bool = False,
        reflectance_scale: float = 10000.0,
        embedding_mode: str = "none",  # "none" | "real" | "random" | "shuffled"
        emb_dim: int = 64,
        include_valid_mask: bool = True,
        transform=None,
        seed: int = 42,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.patch_size = patch_size
        self.is_train = is_train
        self.reflectance_scale = reflectance_scale
        self.embedding_mode = embedding_mode
        self.emb_dim = emb_dim
        self.include_valid_mask = include_valid_mask
        self.transform = transform
        self.seed = seed

        self._shaffled_emb_paths: list[str] | None = None
        if self.embedding_mode == "shuffled":
            self._shuffled_emb_paths = self._build_shuffled_paths()

    def _build_shuffled_paths(self) -> list[str]:
        """Build a shuffled list of embedding paths ensuring that no two samples from the same ROI get the same embedding."""

        if "emb_path" not in self.df.columns or "ml:roi_id" not in self.df.columns:
            raise ValueError("DataFrame must contain 'emb_path' and 'ml:roi_id' columns.")

        rois = self.df["ml:roi_id"].astype(str).to_list()
        emb_paths = self.df["emb_path"].astype(str).to_list()
        n = len(emb_paths)

        rng = np.random.default_rng(self.seed)
        shuffled_indices = rng.permutation(n)

        # Ensure that no two samples from the same ROI get the same embedding
        for i in range(len(shuffled_indices)):
            while rois[shuffled_indices[i]] == rois[i]:
                shuffled_indices[i] = (shuffled_indices[i] + 1) % n

        return [emb_paths[i] for i in shuffled_indices]

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""        
        return len(self.df)

    def _load_embedding(self, idx: int, row, hw: tuple[int, int]):
        """Load the embedding for the given sample index and row from the DataFrame."""

        if self.embedding_mode == "none":
            return None

        if self.embedding_mode == "real":
            emb_path = row["emb_path"]
            return load_embedding_patch(
                emb_path,
                expected_hw=hw,
                include_valid_mask=self.include_valid_mask,
            )

        if self.embedding_mode == "shuffled":
            emb_path = self._shuffled_emb_paths[idx]
            return load_embedding_patch(
                emb_path,
                expected_hw=hw,
                include_valid_mask=self.include_valid_mask,
            )

        if self.embedding_mode == "random":
            return generate_random_embedding(hw, self.emb_dim, self.include_valid_mask, rng=np.random.default_rng(self.seed + idx))

        raise ValueError(f"Unknown embedding mode: {self.embedding_mode}")

    def __getitem__(self, idx: int) -> dict:
        """Return a sample from the dataset at the given index."""
        row = self.df.iloc[idx]
        s2 = load_s2_data(row["s2_path"], reflectance_scale=self.reflectance_scale)
        mask = load_mask(row["label_path"])

        # Check spatial dimensions
        if s2.shape[1:] != mask.shape:
            raise ValueError(f"Spatial dimensions of s2 {s2.shape[1:]} and mask {mask.shape} do not match.")

        emb = self._load_embedding(idx, row, hw=mask.shape)

        h, w = mask.shape
        ps = self.patch_size
        if h < ps or w < ps:
            raise ValueError(f"Image dimensions (H={h}, W={w}) are smaller than patch_size={ps}.")

        # Crop
        if h > ps or w > ps:
            if self.is_train:
                top = np.random.randint(0, h - ps + 1)
                left = np.random.randint(0, w - ps + 1)
            else:
                top = (h - ps) // 2
                left = (w - ps) // 2

            s2 = s2[:, top:top + ps, left:left + ps]
            mask = mask[top:top + ps, left:left + ps]

            if emb is not None:
                emb = emb[:, top:top + ps, left:left + ps]

        if self.transform is not None:
            s2, mask, emb = self.transform(s2, mask, emb)

        sample = {"s2": torch.from_numpy(np.ascontiguousarray(s2)).float(), 
                  "mask": torch.from_numpy(np.ascontiguousarray(mask)).long(), 
                  "idx": idx}
        
        if emb is not None:
            sample["emb"] = torch.from_numpy(np.ascontiguousarray(emb)).float()
        

        return sample