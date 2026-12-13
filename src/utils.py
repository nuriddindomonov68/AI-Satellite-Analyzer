"""Shared helpers: logging, timing, colours and dependency diagnostics."""
from __future__ import annotations

import importlib
import logging
import time
from contextlib import contextmanager
from typing import Iterator

import config

_BLOCK_MARKERS = ("application control", "dll load failed", "blocked this file", "winerror 4551")


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def timer() -> Iterator[dict]:
    """Context manager; the yielded dict receives ``seconds`` on exit."""
    result = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def diagnose_exception(exc: BaseException, package: str) -> str:
    """Return a clear, actionable message for a failed import."""
    msg = f"{type(exc).__name__}: {exc}"
    if any(marker in msg.lower() for marker in _BLOCK_MARKERS):
        return (
            f"'{package}' could not be loaded because Windows blocked one of its native DLLs "
            f"({msg}). This is typically an Application Control / Smart App Control / WDAC policy. "
            "This application does NOT bypass it. Options: ask your administrator to allow the "
            "file, use a Python installation that your policy permits, or continue without this "
            "package (the related feature is disabled; PNG/JPG analysis keeps working)."
        )
    return f"'{package}' failed to import: {msg}"


def color_for(label: str) -> str:
    """Stable hex colour for a label."""
    if label in config.CLASS_COLORS:
        return config.CLASS_COLORS[label]
    return config.DETECTION_PALETTE[sum(map(ord, label)) % len(config.DETECTION_PALETTE)]


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def dependency_report() -> list[dict]:
    """Try importing every dependency and report status (never raises)."""
    items = [
        ("numpy", "numpy", True), ("pandas", "pandas", True), ("cv2", "opencv", True),
        ("PIL", "pillow", True), ("shapely", "shapely", True), ("pyproj", "pyproj", True),
        ("geopandas", "geopandas", True), ("folium", "folium", True),
        ("streamlit_folium", "streamlit-folium", True), ("plotly", "plotly", True),
        ("torch", "torch", False), ("ultralytics", "ultralytics", False),
        ("rasterio", "rasterio", False),
    ]
    rows = []
    for module, label, required in items:
        try:
            mod = importlib.import_module(module)
            rows.append({"package": label, "status": "OK", "required": required,
                         "version": getattr(mod, "__version__", "?"), "details": ""})
        except Exception as exc:  # ImportError, OSError (blocked DLL), ...
            rows.append({"package": label, "status": "UNAVAILABLE", "required": required,
                         "version": "-", "details": diagnose_exception(exc, label)})
    return rows
