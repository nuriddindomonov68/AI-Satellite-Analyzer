"""YOLOv8 object detection (Ultralytics). Heavy imports are lazy so the app starts without them."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

import config
from src.utils import color_for, diagnose_exception, get_logger, hex_to_rgb

log = get_logger(__name__)


class DetectorUnavailable(RuntimeError):
    """Raised when YOLO weights or the ultralytics package cannot be used."""


@dataclass(frozen=True)
class Detection:
    label: str
    class_id: int
    confidence: float
    polygon: tuple[tuple[float, float], ...]   # pixel coordinates (4 corners)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs, ys = zip(*self.polygon)
        return min(xs), min(ys), max(xs), max(ys)

    def to_record(self, scale: float = 1.0) -> dict:
        """Record in ORIGINAL image pixels (``scale`` = processed/original size ratio)."""
        pts = [(x / scale, y / scale) for x, y in self.polygon]
        x0, y0, x1, y1 = (v / scale for v in self.bbox)
        return {"label": self.label, "class_id": self.class_id,
                "confidence": round(self.confidence, 4), "polygon_px": pts,
                "bbox_px": [x0, y0, x1, y1]}


def resolve_weights(model: str) -> Path:
    """Resolve a local file, a cached allow-listed model, or download an allow-listed model.

    Unknown names are never downloaded. Only load .pt files you trust (they are pickles).
    """
    local = Path(model).expanduser()
    if local.is_file():
        return local
    name = Path(model).name
    if name not in config.YOLO_MODELS:
        raise DetectorUnavailable(
            f"Model '{model}' was not found locally and is not on the allow-list "
            f"({', '.join(config.YOLO_MODELS)}). Unknown files are never downloaded.")
    target = config.MODELS_DIR / name
    if target.is_file():
        return target
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = Path(str(attempt_download_asset(str(target))))
    except Exception as exc:  # noqa: BLE001
        raise DetectorUnavailable(
            f"Could not download {name} ({exc}). Check your internet connection or download it "
            f"manually from the official Ultralytics releases and place it in '{config.MODELS_DIR}'.") from exc
    if not path.is_file():
        raise DetectorUnavailable(f"Download of {name} did not produce a file.")
    return path


_MODEL_CACHE: dict[str, object] = {}


def load_detector(model: str):
    path = resolve_weights(model)
    key = str(path.resolve())
    if key not in _MODEL_CACHE:
        try:
            from ultralytics import YOLO
        except Exception as exc:  # noqa: BLE001
            raise DetectorUnavailable(diagnose_exception(exc, "ultralytics/torch")) from exc
        try:
            _MODEL_CACHE[key] = YOLO(str(path))
        except Exception as exc:  # noqa: BLE001
            raise DetectorUnavailable(f"Failed to load YOLO weights '{path}': {exc}") from exc
    return _MODEL_CACHE[key]


def run_detection(rgb: np.ndarray, model: str = config.DEFAULT_YOLO, conf: float = 0.25,
                  imgsz: int = 1024, iou: float = 0.5, max_det: int = 1000) -> list[Detection]:
    """Run YOLO on an RGB uint8 image; supports oriented (OBB) and axis-aligned models."""
    yolo = load_detector(model)
    try:
        res = yolo.predict(source=np.ascontiguousarray(rgb[:, :, ::-1]),  # ultralytics expects BGR
                           conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, verbose=False)[0]
    except Exception as exc:  # noqa: BLE001
        raise DetectorUnavailable(f"Inference failed: {exc}") from exc
    names = res.names
    dets: list[Detection] = []
    obb = getattr(res, "obb", None)
    if obb is not None and len(obb):
        for poly, c, s in zip(obb.xyxyxyxy.cpu().numpy(), obb.cls.cpu().numpy().astype(int),
                              obb.conf.cpu().numpy()):
            dets.append(Detection(names[int(c)], int(c), float(s),
                                  tuple((float(x), float(y)) for x, y in poly)))
    elif res.boxes is not None and len(res.boxes):
        for (x0, y0, x1, y1), c, s in zip(res.boxes.xyxy.cpu().numpy(),
                                          res.boxes.cls.cpu().numpy().astype(int),
                                          res.boxes.conf.cpu().numpy()):
            dets.append(Detection(names[int(c)], int(c), float(s),
                                  ((float(x0), float(y0)), (float(x1), float(y0)),
                                   (float(x1), float(y1)), (float(x0), float(y1)))))
    return dets


def filter_by_confidence(dets: Iterable[Detection], threshold: float) -> list[Detection]:
    return [d for d in dets if d.confidence >= threshold]


def draw_detections(rgb: np.ndarray, dets: Iterable[Detection]) -> np.ndarray:
    """Return a copy with boxes, class names and confidence scores drawn."""
    out = rgb.copy()
    thick = max(1, round(max(out.shape[:2]) / 800))
    font_scale = 0.35 + 0.15 * thick
    for d in dets:
        color = hex_to_rgb(color_for(d.label))
        pts = np.array(d.polygon, np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, color, thick, cv2.LINE_AA)
        text = f"{d.label} {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        x, y = int(pts[0, 0, 0]), max(th + 4, int(pts[0, 0, 1]))
        cv2.rectangle(out, (x, y - th - 4), (x + tw + 4, y), color, -1)
        cv2.putText(out, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return out
