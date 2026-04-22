from __future__ import annotations

import io
from functools import lru_cache

from PIL import Image

from experiments.probe.schemas import IndexedFrame


def _load_pyarrow_parquet():
    """Import pyarrow lazily so directory-backed runs stay lightweight."""
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Probe parquet media loading requires `pyarrow`. Please install the "
            "repo requirements before reading `co3d_parquet`."
        ) from error

    return pq


def _resolve_directory_path(frame: IndexedFrame, variant: str):
    if variant == "image":
        return frame.image_path
    if variant == "object_only":
        return frame.object_only_path
    raise ValueError(f"Unsupported image variant: {variant}")


def _resolve_parquet_column(frame: IndexedFrame, variant: str) -> str:
    if frame.parquet_frame_slot is None:
        raise ValueError(f"Frame {frame.frame_id} is missing parquet_frame_slot")
    if variant == "image":
        return f"image_{frame.parquet_frame_slot}"
    if variant == "object_only":
        return f"object_only_{frame.parquet_frame_slot}"
    raise ValueError(f"Unsupported image variant: {variant}")


@lru_cache(maxsize=1024)
def _load_parquet_cell(
    parquet_path: str,
    row_group_index: int,
    row_index_in_group: int,
    column_name: str,
):
    """Read one cell from a parquet row group and cache the embedded payload."""
    pq = _load_pyarrow_parquet()
    parquet_file = pq.ParquetFile(parquet_path)
    # Reading one media column at a time keeps the cache granular and avoids
    # materializing the full sequence row when only one image is needed.
    table = parquet_file.read_row_group(row_group_index, columns=[column_name])
    return table[column_name][row_index_in_group].as_py()


def open_frame_image(frame: IndexedFrame, variant: str) -> Image.Image:
    """Load a PIL image for either directory-backed or parquet-backed frames."""
    if frame.backend == "co3d":
        path = _resolve_directory_path(frame, variant)
        if path is None:
            raise ValueError(f"Frame {frame.frame_id} is missing path metadata for variant={variant}")
        return Image.open(path).convert("RGB")

    if frame.backend == "co3d_parquet":
        if frame.parquet_path is None:
            raise ValueError(f"Frame {frame.frame_id} is missing parquet_path")
        if frame.parquet_row_group is None or frame.parquet_row_index_in_group is None:
            raise ValueError(
                f"Frame {frame.frame_id} is missing parquet row-group coordinates"
            )
        payload = _load_parquet_cell(
            str(frame.parquet_path),
            int(frame.parquet_row_group),
            int(frame.parquet_row_index_in_group),
            _resolve_parquet_column(frame, variant),
        )
        if payload is None:
            raise ValueError(f"Missing parquet payload for {frame.frame_id} variant={variant}")
        image_bytes = payload.get("bytes") if isinstance(payload, dict) else payload
        if image_bytes is None:
            raise ValueError(f"Missing image bytes for {frame.frame_id} variant={variant}")
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")

    raise ValueError(f"Unsupported frame backend: {frame.backend}")
