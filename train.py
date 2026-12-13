"""CLI to train the U-Net segmentation model on your own labelled data.

Usage:  python train.py --images data/train/images --masks data/train/masks --epochs 30
Masks: single-channel PNG, pixel value = class id (see config.LANDCOVER_CLASSES), same stem as image.
Output: models/unet_landcover.pth  (select it in the app's Segmentation settings).
"""
from __future__ import annotations

import argparse

import config
from src import segmentation


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", default=str(config.MODELS_DIR / "unet_landcover.pth"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop", type=int, default=256)
    args = ap.parse_args()
    meta = segmentation.train_unet(args.images, args.masks, args.out, args.epochs, args.batch_size, args.lr,
                                   args.crop, progress=lambda e, l: print(f"epoch {e}/{args.epochs}  loss={l:.4f}"))
    print("Saved:", args.out, meta)


if __name__ == "__main__":
    main()
