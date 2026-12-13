"""Image loading, validation, resizing, normalisation and preview generation."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image

import config
from src import geospatial
from src.geospatial import GeoInfo


class ImageValidationError(ValueError):
    """Raised for unsupported, corrupt or unreasonable images."""


@dataclass
class ImageData:
    rgb: np.ndarray                      # uint8, H x W x 3
    name: str
    source_format: str
    geo: Optional[GeoInfo] = None
    notes: list[str] = field(default_factory=list)

    @property
    def size(self) -> tuple[int, int]:   # (height, width)
        return self.rgb.shape[0], self.rgb.shape[1]


def validate_upload(name: str, data: bytes) -> str:
    """Validate file name/size; return the lower-case extension."""
    ext = Path(name).suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '{ext or name}'. Supported: "
            f"{', '.join(sorted(config.SUPPORTED_EXTENSIONS))}")
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise ImageValidationError(f"File exceeds the {config.MAX_FILE_MB} MB limit.")
    return ext


def check_dimensions(arr: np.ndarray) -> None:
    h, w = arr.shape[:2]
    if min(h, w) < config.MIN_SIDE:
        raise ImageValidationError(f"Image is too small ({w}x{h}); minimum side is {config.MIN_SIDE}px.")
    if h * w > config.MAX_PIXELS:
        raise ImageValidationError(f"Image has {h * w:,} pixels; the limit is {config.MAX_PIXELS:,}.")


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode PNG/JPG/TIFF bytes with Pillow (no georeferencing)."""
    Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if im.mode in ("I;16", "I;16B", "I;16L", "I", "F", "RGB", "L"):
                return np.array(im)
            return np.array(im.convert("RGB"))
    except Exception as exc:  # noqa: BLE001
        raise ImageValidationError(f"File is not a readable image: {exc}") from exc


def ensure_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert any channel layout (gray, 2-band, RGBA, multispectral) to 3 channels."""
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ImageValidationError(f"Unsupported array shape {arr.shape}.")
    c = arr.shape[2]
    if c == 1:
        return np.repeat(arr, 3, axis=2)
    if c == 2:
        return np.concatenate([arr, arr[..., :1]], axis=2)
    return arr[..., :3]


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """uint8 passthrough; other dtypes are stretched per channel (2-98 percentile)."""
    if arr.dtype == np.uint8:
        return arr
    out = np.empty(arr.shape, dtype=np.uint8)
    for i in range(arr.shape[2]):
        band = arr[..., i].astype(np.float32)
        lo, hi = np.percentile(band, (2, 98))
        if hi <= lo:
            hi = lo + 1.0
        out[..., i] = (np.clip((band - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return out


def load_image(name: str, data: bytes) -> ImageData:
    """Load and validate an uploaded image; GeoTIFF georeferencing is used when rasterio works."""
    ext = validate_upload(name, data)
    notes: list[str] = []
    geo: Optional[GeoInfo] = None
    raw: Optional[np.ndarray] = None
    if ext in (".tif", ".tiff"):
        if geospatial.RASTERIO_AVAILABLE:
            try:
                raw, geo = geospatial.read_geotiff_bytes(data)
            except geospatial.GeospatialError as exc:
                notes.append(f"GeoTIFF reader failed, falling back to plain image decoding: {exc}")
        else:
            notes.append("Rasterio is unavailable, so GeoTIFF georeferencing is disabled. "
                         + (geospatial.RASTERIO_ERROR or ""))
    if raw is None:
        raw = decode_image_bytes(data)
    rgb = to_uint8(ensure_rgb(raw))
    check_dimensions(rgb)
    if geo is None and ext in (".tif", ".tiff"):
        notes.append("No usable georeferencing – analysis runs in image space only.")
    return ImageData(rgb=np.ascontiguousarray(rgb), name=name, source_format=ext.lstrip(".").upper(),
                     geo=geo, notes=notes)


def resize_image(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side <= max_side (never upscales). Returns (image, scale)."""
    if max_side < 1:
        raise ValueError("max_side must be positive.")
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return rgb, 1.0
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA), new_size[0] / w


def normalize_image(rgb: np.ndarray, mean: Optional[Sequence[float]] = None,
                    std: Optional[Sequence[float]] = None) -> np.ndarray:
    """uint8 -> float32 in [0,1], optionally standardised with mean/std."""
    out = rgb.astype(np.float32) / 255.0
    if mean is not None and std is not None:
        out = (out - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return out


def make_preview(rgb: np.ndarray, max_side: int = 1024) -> np.ndarray:
    return resize_image(rgb, max_side)[0]


def encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ImageValidationError("PNG encoding failed.")
    return buf.tobytes()


def create_sample_image(size: int = 768, seed: int = 7) -> np.ndarray:
    """Synthetic aerial-style scene (fields, river, roads, roofs, cars) for pipeline demos.

    This is an artificial image, NOT real satellite data.
    """
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = (88, 130, 70)
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    cv2.polylines(img, [np.array([[0, size // 5], [size // 3, size // 4], [size // 2, size // 2],
                                  [size, size * 3 // 5]], np.int32)], False, (40, 80, 150), size // 14)
    cv2.line(img, (0, size * 3 // 4), (size, size * 3 // 4), (110, 110, 115), 14)
    cv2.line(img, (size // 4, 0), (size // 4, size), (110, 110, 115), 10)
    for _ in range(18):
        x, y = rng.integers(20, size - 60, 2)
        w, h = rng.integers(18, 44, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)),
                      tuple(int(v) for v in rng.integers(130, 220, 3)), -1)
    for _ in range(10):
        x = int(rng.integers(20, size - 20))
        cv2.rectangle(img, (x, size * 3 // 4 - 4), (x + 9, size * 3 // 4 + 3),
                      tuple(int(v) for v in rng.integers(40, 255, 3)), -1)
    return img
