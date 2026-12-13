# Models

Weights are **not** stored in Git.

| File | Origin | Status |
|---|---|---|
| `yolov8n-obb.pt`, `yolov8s-obb.pt`, `yolov8n.pt` | Auto-downloaded (allow-list only) from official Ultralytics assets on first use | Pretrained (DOTAv1 / COCO) |
| `*.pth` / `*.ckpt` | Produced by `python train.py ...` | Trained **by you**, on your data |

* Only the three names above are ever downloaded. Any other name is rejected.
* You can point the app at a local `.pt` file; `.pt` files are Python pickles – use only files you trust.
* U-Net checkpoints are loaded with `torch.load(..., weights_only=True)`.
* No pretrained satellite U-Net is bundled. Without a checkpoint, only the colour-rule heuristic
  (vegetation/water) or an explicitly labelled *demonstration* (random weights) model is available.
