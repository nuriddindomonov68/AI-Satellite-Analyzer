"""Semantic segmentation / land cover.

Three clearly separated model kinds (reported as ``status``):
  * "heuristic"     – colour rules (Excess-Green vegetation, blue-dominant water). Not machine learning.
  * "trained"       – a U-Net checkpoint produced by ``train_unet`` (quality depends on YOUR data).
  * "demonstration" – randomly initialised U-Net. Output is meaningless; only tests the pipeline.
No pretrained satellite U-Net weights are bundled; none are claimed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

import config
from src import image_processor as ip
from src.utils import diagnose_exception, hex_to_rgb


class SegmentationUnavailable(RuntimeError):
    """Raised when torch or a checkpoint cannot be used."""


def _torch():
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except Exception as exc:  # noqa: BLE001
        raise SegmentationUnavailable(diagnose_exception(exc, "torch")) from exc


# --------------------------------------------------------------- heuristic
def heuristic_landcover(rgb: np.ndarray) -> np.ndarray:
    """Rule-based vegetation / water mask (class ids follow config.LANDCOVER_CLASSES).

    Only 'vegetation' and 'water' are produced; buildings and roads need a trained model.
    """
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    brightness = f.mean(axis=2)
    veg = ((2 * g - r - b) > 15) & (g >= r) & (g >= b * 0.9)
    water = (b > g + 3) & (b > r + 15) & (brightness < 160) & ~veg
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[veg] = config.LANDCOVER_CLASSES.index("vegetation")
    mask[water] = config.LANDCOVER_CLASSES.index("water")
    return cv2.medianBlur(mask, 5)


# -------------------------------------------------------------------- U-Net
def build_unet(n_classes: int, base: int = 32):
    """4-level U-Net. Input height/width must be divisible by 16."""
    torch, nn = _torch()

    def block(i: int, o: int):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            ch = [base, base * 2, base * 4, base * 8]
            self.encs, prev = nn.ModuleList(), 3
            for c in ch:
                self.encs.append(block(prev, c))
                prev = c
            self.pool = nn.MaxPool2d(2)
            self.bott = block(ch[-1], ch[-1] * 2)
            self.ups, self.decs, prev = nn.ModuleList(), nn.ModuleList(), ch[-1] * 2
            for c in reversed(ch):
                self.ups.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
                self.decs.append(block(c * 2, c))
                prev = c
            self.head = nn.Conv2d(base, n_classes, 1)

        def forward(self, x):
            skips = []
            for enc in self.encs:
                x = enc(x)
                skips.append(x)
                x = self.pool(x)
            x = self.bott(x)
            for up, dec, skip in zip(self.ups, self.decs, reversed(skips)):
                x = dec(torch.cat([skip, up(x)], dim=1))
            return self.head(x)

    return UNet()


def build_demo_model(classes: Optional[Sequence[str]] = None, base: int = 16):
    """Randomly initialised U-Net – FOR PIPELINE TESTING ONLY."""
    classes = list(classes or config.LANDCOVER_CLASSES)
    model = build_unet(len(classes), base)
    return model, {"status": "demonstration", "classes": classes, "base": base}


def load_unet(path: str | Path):
    """Load a checkpoint written by ``train_unet`` (state_dict + metadata, weights_only load)."""
    torch, _ = _torch()
    p = Path(path)
    if not p.is_file():
        raise SegmentationUnavailable(f"Checkpoint not found: {p}")
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SegmentationUnavailable(f"Could not safely load '{p.name}' (weights_only): {exc}") from exc
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise SegmentationUnavailable("Checkpoint must be a dict with a 'state_dict' entry.")
    classes = list(ckpt.get("classes", config.LANDCOVER_CLASSES))
    base = int(ckpt.get("base", 32))
    model = build_unet(len(classes), base)
    try:
        model.load_state_dict(ckpt["state_dict"])
    except Exception as exc:  # noqa: BLE001
        raise SegmentationUnavailable(f"Checkpoint does not match the U-Net architecture: {exc}") from exc
    status = "trained" if ckpt.get("status") == "trained" else "unverified"
    return model, {"status": status, "classes": classes, "base": base,
                   "epochs": ckpt.get("epochs"), "final_loss": ckpt.get("final_loss")}


def predict_unet(model, rgb: np.ndarray, tile: int = 512) -> np.ndarray:
    """Tiled inference -> uint8 class-id mask with the same H x W as ``rgb``."""
    torch, _ = _torch()
    model.eval()
    norm = ip.normalize_image(rgb, config.IMAGENET_MEAN, config.IMAGENET_STD)
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                patch = norm[y:y + tile, x:x + tile]
                ph, pw = patch.shape[:2]
                patch = np.pad(patch, ((0, (-ph) % 16), (0, (-pw) % 16), (0, 0)), mode="edge")
                tensor = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).unsqueeze(0)
                pred = model(tensor).argmax(1)[0].numpy().astype(np.uint8)
                mask[y:y + ph, x:x + pw] = pred[:ph, :pw]
    return mask


def train_unet(images_dir: str | Path, masks_dir: str | Path, out_path: str | Path, epochs: int = 20,
               batch_size: int = 4, lr: float = 1e-3, crop: int = 256, base: int = 32,
               classes: Optional[Sequence[str]] = None,
               progress: Optional[Callable[[int, float], None]] = None) -> dict:
    """Train a U-Net on image/mask pairs.

    Masks are single-channel PNGs whose pixel values are class ids (0..n_classes-1) and share the
    file stem with their image. Returns metadata of the saved checkpoint.
    """
    torch, nn = _torch()
    classes = list(classes or config.LANDCOVER_CLASSES)
    masks = {p.stem: p for p in Path(masks_dir).glob("*.png")}
    pairs = [(p, masks[p.stem]) for p in sorted(Path(images_dir).iterdir())
             if p.suffix.lower() in config.SUPPORTED_EXTENSIONS - {".tif", ".tiff"} and p.stem in masks]
    if not pairs:
        raise ValueError("No image/mask pairs found (matching file stems; PNG masks).")
    mean, std = config.IMAGENET_MEAN, config.IMAGENET_STD

    class PairDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(pairs)

        def __getitem__(self, i: int):
            img = cv2.cvtColor(cv2.imread(str(pairs[i][0])), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(str(pairs[i][1]), cv2.IMREAD_GRAYSCALE)
            if img.shape[:2] != msk.shape[:2]:
                raise ValueError(f"Image/mask size mismatch for {pairs[i][0].name}")
            if int(msk.max()) >= len(classes):
                raise ValueError(f"Mask {pairs[i][1].name} has class id >= {len(classes)}")
            ph, pw = max(0, crop - img.shape[0]), max(0, crop - img.shape[1])
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge")
            msk = np.pad(msk, ((0, ph), (0, pw)), mode="edge")
            y = np.random.randint(0, img.shape[0] - crop + 1)
            x = np.random.randint(0, img.shape[1] - crop + 1)
            img, msk = img[y:y + crop, x:x + crop], msk[y:y + crop, x:x + crop]
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            tensor = ip.normalize_image(np.ascontiguousarray(img), mean, std).transpose(2, 0, 1)
            return torch.from_numpy(np.ascontiguousarray(tensor)), torch.from_numpy(np.ascontiguousarray(msk)).long()

    loader = torch.utils.data.DataLoader(PairDataset(), batch_size=batch_size, shuffle=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet(len(classes), base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    loss_val = float("nan")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss) * xb.size(0)
        loss_val = total / len(pairs)
        if progress:
            progress(epoch, loss_val)
    meta = {"status": "trained", "classes": classes, "base": base, "epochs": epochs,
            "final_loss": loss_val, "n_samples": len(pairs)}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, **meta}, out)
    return meta


# ------------------------------------------------------------ mask helpers
def colorize_mask(mask: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    palette = np.array([hex_to_rgb(config.CLASS_COLORS.get(c, "#888888")) for c in classes], np.uint8)
    return palette[np.clip(mask, 0, len(classes) - 1)]


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, classes: Sequence[str], alpha: float = 0.45,
                 skip: Sequence[int] = (0,)) -> np.ndarray:
    """Blend the class colours over the image (class ids in ``skip`` stay transparent)."""
    colored = colorize_mask(mask, classes)
    visible = ~np.isin(mask, list(skip))
    out = rgb.copy()
    out[visible] = (rgb[visible] * (1 - alpha) + colored[visible] * alpha).astype(np.uint8)
    return out


def mask_to_polygons(mask: np.ndarray, classes: Sequence[str], scale: float = 1.0, min_area_px: float = 64,
                     max_per_class: int = 1500, skip: Sequence[int] = (0,)) -> list[dict]:
    """Vectorise class regions to polygon records in ORIGINAL image pixels (``scale`` = work/original)."""
    records: list[dict] = []
    for cid, name in enumerate(classes):
        if cid in skip:
            continue
        binary = (mask == cid).astype(np.uint8)
        if not binary.any():
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cand = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area_px or len(c) < 3:
                continue
            approx = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True)
            if len(approx) >= 3:
                cand.append((area, approx[:, 0, :]))
        cand.sort(key=lambda t: -t[0])
        for area, pts in cand[:max_per_class]:
            records.append({"label": name, "class_id": cid, "area_px": float(area / scale ** 2),
                            "polygon_px": [(float(x / scale), float(y / scale)) for x, y in pts]})
    return records
