"""Central configuration for the AI Satellite Image Analyzer."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
INPUT_DIR = BASE_DIR / "data" / "input"
OUTPUT_DIR = BASE_DIR / "data" / "output"
SAMPLE_DIR = BASE_DIR / "data" / "sample"

# --- Image validation -------------------------------------------------------
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MAX_FILE_MB = 200
MAX_PIXELS = 100_000_000
MIN_SIDE = 32

# --- Detection --------------------------------------------------------------
# Allow-list: only these names are ever auto-downloaded (official Ultralytics assets).
YOLO_MODELS = {
    "yolov8n-obb.pt": "YOLOv8n-OBB · DOTAv1 aerial (fast, recommended)",
    "yolov8s-obb.pt": "YOLOv8s-OBB · DOTAv1 aerial (more accurate)",
    "yolov8n.pt": "YOLOv8n · COCO ground-level (weak on aerial imagery)",
}
DEFAULT_YOLO = "yolov8n-obb.pt"
VEHICLE_LABELS = {"small vehicle", "large vehicle", "car", "truck", "bus", "motorcycle"}

# --- Segmentation -----------------------------------------------------------
LANDCOVER_CLASSES = ["other", "building", "road", "vegetation", "water", "bare_soil"]
CLASS_COLORS = {
    "other": "#6b7280", "building": "#ef4444", "road": "#f59e0b",
    "vegetation": "#22c55e", "water": "#3b82f6", "bare_soil": "#a16207",
}
DETECTION_PALETTE = ["#00e5ff", "#ff4081", "#ffea00", "#76ff03", "#ff9100",
                     "#d500f9", "#1de9b6", "#ff1744"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
