from __future__ import annotations

import argparse
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from affine import Affine
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from tqdm import tqdm

from cloud_detection.utils.config import project_root

ALPHAEARTH_COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
ALPHAEARTH_BANDS = [f"A{i:02d}" for i in range(64)]
GEE_HIGH_VOLUME_URL = "https://earthengine-highvolume.googleapis.com"

# GEE getDownloadURL enforces a 50,331,648-byte (48 MiB) uncompressed limit.
# Keep a conservative safety margin to account for GeoTIFF/projection overhead.
_GEE_MAX_REQUEST_BYTES = 32_000_000


def quantize_int8(arr: np.ndarray) -> np.ndarray:
    """Kvantizuje float embeddingy z [-1, 1] do int8 (-127..127), nodata = -128."""
    arr = np.asarray(arr, dtype=np.float32)
    invalid = ~np.isfinite(arr)
    scaled = np.rint(arr * 127.0)
    clipped = np.clip(scaled, -127.0, 127.0)
    out = np.where(invalid, -128, clipped).astype(np.int8)
    return out


def _read_geotiff_bytes(content: bytes) -> np.ndarray:
    """Read a GeoTIFF (raw or ZIP-wrapped) from HTTP response bytes."""
    tif_bytes = content
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            tif_names = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff"))]
            if not tif_names:
                raise ValueError(f"ZIP archive from GEE contains no GeoTIFF: {zf.namelist()}")
            tif_bytes = zf.read(tif_names[0])

    with MemoryFile(tif_bytes) as mem:
        with mem.open() as ds:
            return ds.read()


def _fetch_gee_array(
    img,
    params: dict,
    timeout: int = 180,
    max_retries: int = 3,
) -> np.ndarray:
    """Download a GEE image via getDownloadURL with simple exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            url = img.getDownloadURL(params)
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            return _read_geotiff_bytes(resp.content)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    assert last_err is not None
    raise last_err


def download_single_patch(
    ee_module,
    s2_path: str | Path,
    year: int,
    out_path: str | Path,
    dtype: str = "int8",
    scale_override: int | None = None,
    timeout: int = 180,
    max_retries: int = 3,
) -> Path:
    """Stiahne 64-pásmový AlphaEarth patch z GEE presne zarovnaný na mriežku s2.tif."""
    if dtype not in {"int8", "float32"}:
        raise ValueError(f"Unsupported dtype={dtype!r}. Expected 'int8' or 'float32'.")

    s2_path = Path(s2_path)
    out_path = Path(out_path)

    with rasterio.open(s2_path) as src:
        crs = src.crs
        transform = src.transform
        width = src.width
        height = src.height
        bounds = src.bounds
        bounds_4326 = transform_bounds(crs, "EPSG:4326", *bounds)

    if scale_override is not None:
        if scale_override <= 0:
            raise ValueError(f"scale_override must be positive, got {scale_override}")
        width = max(1, int(round((bounds.right - bounds.left) / scale_override)))
        height = max(1, int(round((bounds.top - bounds.bottom) / scale_override)))
        transform = Affine(
            float(scale_override),
            0.0,
            bounds.left,
            0.0,
            -float(scale_override),
            bounds.top,
        )

    roi = ee_module.Geometry.Rectangle(list(bounds_4326))
    col = (
        ee_module.ImageCollection(ALPHAEARTH_COLLECTION)
        .filterDate(f"{int(year)}-01-01", f"{int(year) + 1}-01-01")
        .filterBounds(roi)
    )

    base_img = col.mosaic().select(ALPHAEARTH_BANDS)
    params = {
        "format": "GEO_TIFF",
        "crs": crs.to_string(),
        "crs_transform": [
            transform.a,
            transform.b,
            transform.c,
            transform.d,
            transform.e,
            transform.f,
        ],
        "dimensions": [width, height],
    }

    if dtype == "int8":
        # Quantize server-side so 64 x 512 x 512 (16 MiB) fits in a single GEE request.
        # Note: GEE may encode int8 as int16 in the response GeoTIFF, so cast to np.int8 below.
        bytes_per_px = 1
        chunk_bands = max(1, min(len(ALPHAEARTH_BANDS), _GEE_MAX_REQUEST_BYTES // (width * height * bytes_per_px)))
        chunks = []
        for start in range(0, len(ALPHAEARTH_BANDS), chunk_bands):
            band_slice = ALPHAEARTH_BANDS[start : start + chunk_bands]
            img_chunk = (
                base_img.select(band_slice)
                .multiply(127.0)
                .round()
                .clamp(-127, 127)
                .unmask(-128)
                .toInt8()
            )
            arr_chunk = _fetch_gee_array(img_chunk, params, timeout=timeout, max_retries=max_retries)
            chunks.append(arr_chunk.astype(np.int8))
        arr = np.concatenate(chunks, axis=0).astype(np.int8)
        nodata = -128
    else:
        bytes_per_px = 4
        chunk_bands = max(1, min(len(ALPHAEARTH_BANDS), _GEE_MAX_REQUEST_BYTES // (width * height * bytes_per_px)))
        chunks = []
        for start in range(0, len(ALPHAEARTH_BANDS), chunk_bands):
            band_slice = ALPHAEARTH_BANDS[start : start + chunk_bands]
            img_chunk = base_img.select(band_slice).toFloat()
            arr_chunk = _fetch_gee_array(img_chunk, params, timeout=timeout, max_retries=max_retries)
            chunks.append(arr_chunk.astype(np.float32))
        arr = np.concatenate(chunks, axis=0).astype(np.float32)
        nodata = np.nan

    if arr.shape != (len(ALPHAEARTH_BANDS), height, width):
        raise RuntimeError(
            f"Unexpected downloaded shape {arr.shape}, expected {(len(ALPHAEARTH_BANDS), height, width)}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(ALPHAEARTH_BANDS),
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "compress": "zstd",
        "tiled": True,
        "nodata": nodata,
    }
    try:
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(arr)
            dst.descriptions = tuple(ALPHAEARTH_BANDS)
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return out_path


def download_alphaearth_for_df(
    df: pd.DataFrame,
    out_dir: str | Path | None = None,
    gee_project: str = "alphaearth-remote-sensing",
    dtype: str = "int8",
    skip_existing: bool = True,
    scale_override: int | None = None,
    failures_path: str | Path | None = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Download AlphaEarth embeddings for all unique (ml:roi_id, emb_year_clamped) pairs in the DataFrame."""
    import ee

    ee.Initialize(project=gee_project, opt_url=GEE_HIGH_VOLUME_URL)

    required_cols = {"s2_path", "ml:roi_id", "emb_year_clamped"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {sorted(missing)}")

    unique_df = df.drop_duplicates(subset=["ml:roi_id", "emb_year_clamped"]).reset_index(drop=True)
    default_root = Path(project_root()) / "data" / "raw" / "alphaearth"

    tasks: list[tuple[str, int, Path, Path]] = []
    skipped = 0

    for _, row in unique_df.iterrows():
        roi_id = str(row["ml:roi_id"])
        year = int(row["emb_year_clamped"])
        s2_path = Path(row["s2_path"])

        if out_dir is not None:
            out_path = Path(out_dir) / str(year) / f"{roi_id}.tif"
        elif "emb_path" in row and pd.notna(row["emb_path"]):
            out_path = Path(row["emb_path"])
        else:
            out_path = default_root / str(year) / f"{roi_id}.tif"

        if skip_existing and out_path.exists():
            skipped += 1
            continue

        tasks.append((roi_id, year, s2_path, out_path))

    failures: list[dict] = []
    downloaded = 0

    def _run_one(task: tuple[str, int, Path, Path]) -> dict | None:
        roi_id, year, s2_path, out_path = task
        try:
            download_single_patch(
                ee_module=ee,
                s2_path=s2_path,
                year=year,
                out_path=out_path,
                dtype=dtype,
                scale_override=scale_override,
            )
            return None
        except Exception as exc:
            return {
                "ml:roi_id": roi_id,
                "emb_year_clamped": year,
                "s2_path": str(s2_path),
                "out_path": str(out_path),
                "error": repr(exc),
            }

    if max_workers <= 1:
        for task in tqdm(tasks, desc="Downloading AlphaEarth"):
            err = _run_one(task)
            if err is None:
                downloaded += 1
            else:
                failures.append(err)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_run_one, task) for task in tasks]
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"Downloading AlphaEarth (w={max_workers})",
            ):
                err = fut.result()
                if err is None:
                    downloaded += 1
                else:
                    failures.append(err)

    failures_df = pd.DataFrame(failures)
    if failures:
        target_failures = (
            Path(failures_path)
            if failures_path is not None
            else (Path(out_dir) if out_dir is not None else default_root) / "download_failures.csv"
        )
        target_failures.parent.mkdir(parents=True, exist_ok=True)
        failures_df.to_csv(target_failures, index=False)
        print(f"Saved {len(failures)} failures to {target_failures}", flush=True)

    print(
        f"Done: downloaded={downloaded}, skipped={skipped}, failed={len(failures)} (total unique={len(unique_df)})",
        flush=True,
    )
    return failures_df


def download_alphaearth_embeddings(
    index_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    gee_project: str = "alphaearth-remote-sensing",
    dtype: str = "int8",
    splits: list[str] | None = None,
    limit: int | None = None,
    skip_existing: bool = True,
    scale_override: int | None = None,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Download AlphaEarth embeddings for all unique (ml:roi_id, emb_year_clamped) pairs in the dataset index."""
    idx_path = (
        Path(index_path)
        if index_path is not None
        else Path(project_root()) / "data" / "processed" / "dataset_index.parquet"
    )
    df = pd.read_parquet(idx_path)

    if splits is not None:
        df = df[df["ml:split"].isin(splits)]

    df = df.drop_duplicates(subset=["ml:roi_id", "emb_year_clamped"])
    if limit is not None:
        df = df.head(limit)

    return download_alphaearth_for_df(
        df=df,
        out_dir=out_dir,
        gee_project=gee_project,
        dtype=dtype,
        skip_existing=skip_existing,
        scale_override=scale_override,
        max_workers=max_workers,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download AlphaEarth embeddings for CloudSEN12+.")
    parser.add_argument("--index-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--gee-project", type=str, default="alphaearth-remote-sensing")
    parser.add_argument("--dtype", choices=["int8", "float32"], default="int8")
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--scale-override", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    download_alphaearth_embeddings(
        index_path=args.index_path,
        out_dir=args.out_dir,
        gee_project=args.gee_project,
        dtype=args.dtype,
        splits=args.splits,
        limit=args.limit,
        skip_existing=not args.overwrite,
        scale_override=args.scale_override,
        max_workers=args.max_workers,
    )
