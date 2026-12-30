from pathlib import Path
from huggingface_hub import snapshot_download

from cloud_detection.utils.config import project_root

DEFAULT_REPO_ID = "isp-uv-es/cloudsen12plus-l1c-high-taco"


def download_cloudsen12(
    save_dir: str | Path | None = None,
    repo_id: str = DEFAULT_REPO_ID,
    max_workers: int = 4,
) -> Path:
    """Download the CloudSEN12+ High-quality L1C dataset from Hugging Face."""
    target = Path(save_dir) if save_dir else project_root() / "data" / "raw" / "CloudSEN12_High"
    target.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {repo_id} into {target} ...")
    downloaded_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        max_workers=max_workers,
    )
    print(f"Download completed: {downloaded_path}")
    return Path(downloaded_path)
