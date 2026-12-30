from pathlib import Path
import pandas as pd

from cloud_detection.utils.config import project_root


def resolve_sample_dir(raw_root: Path, src_file: str, relative_path: str) -> Path:
    """Return the resolved path to the sample directory based on the src_file."""
    if "0000" in src_file:
        return raw_root / "part_0000" / "DATA" /relative_path
    elif "0001" in src_file:
        return raw_root / "part_0001" / "DATA" /relative_path
    raise ValueError(f"Unexpected src_file: {src_file}")

def build_dataset_index(
    raw_root: str | Path | None = None,
    alphaearth_dir: str | Path | None = None,
    out_path: str | Path | None = None,
    year_offset: int = -1,
    min_emb_year: int = 2017,
) -> pd.DataFrame:
    """Build a dataset index DataFrame from the CloudSEN12+ High-quality L1C dataset.
    The index includes paths to the sample directories, S2 images, labels, and AlphaEarth embeddings, 
    along with additional metadata.
    """
    
    root = project_root()
    raw_dir = Path(raw_root) if raw_root else root / "data" / "raw" / "CloudSEN12_High"
    alphaearth_dir = Path(alphaearth_dir) if alphaearth_dir else root / "data" / "raw" / "alphaearth"
    out_path = Path(out_path) if out_path else root / "data" / "processed" / "dataset_index.parquet"

    metadata_path = raw_dir / ".tacocat" / "sample.parquet"

    df = pd.read_parquet(metadata_path).copy()

    sample_dir = [
        resolve_sample_dir(raw_dir, str(src_file), str(relative_path)) 
        for src_file, relative_path in zip(df["internal:source_file"], df["internal:relative_path"])
    ]

    df["resolved_path"] = [str(path) for path in sample_dir]
    df["s2_path"] = [str(path / "s2.tif") for path in sample_dir]
    df["label_path"] = [str(path / "label.tif") for path in sample_dir]

    dt = pd.to_datetime(df["ml:datetime"], utc=True)
    df["year"] = dt.dt.year.astype(int)
    df["emb_year"] = (df["year"] + year_offset).astype(int)
    df["emb_year_clamped"] = df["emb_year"].clip(lower=min_emb_year).astype(int)
    df["has_strict_historical_emb"] = df["emb_year"] >= min_emb_year

    emb_dir = [
        alphaearth_dir / str(emb_year) / f"{roi_id}.tif"
        for emb_year, roi_id in zip(df["emb_year_clamped"], df["ml:roi_id"])
    ]

    df["emb_path"] = [str(path) for path in emb_dir]
    df["emb_exists"] = [path.exists() for path in emb_dir]

    df.to_parquet(out_path, index=False)
    print(f"Dataset index saved to {out_path}")
    print(f"Unique (roi_id, emb_year_clamped) pairs: {df[['ml:roi_id', 'emb_year_clamped']].drop_duplicates().shape[0]}")
    print(f"Existing AlphaEarth files matched: {int(df['emb_exists'].sum())}/{len(df)}")

    return df
