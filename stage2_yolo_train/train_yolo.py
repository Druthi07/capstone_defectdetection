"""
Stage 2: YOLOv8-S Training — MVTec Defect Detection
======================================================
Prompt 5 constraints enforced:
  - Model     : YOLOv8-S (small, NOT nano)
  - imgsz     : 640
  - epochs    : 100
  - batch     : 16
  - mosaic    : 1.0 for epochs 0-19, disabled (0.0) from epoch 20 onward
  - label_smoothing: 0.0
  - Augmentation: moderate (no extreme distortions)
  - No mask input
  - No category leakage (class names are category__defect_type only)
  - Loss: box + cls + dfl (standard YOLOv8 detection losses)
  - Saves: best.pt and last.pt
"""

import os
import random
import shutil
import yaml
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO
from ultralytics import settings as yolo_settings

# ─────────────────────────────────────────────
# GLOBAL SEED
# ─────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR    = Path(r"F:\Capstone_DefectDetection")
DATA_YAML   = BASE_DIR / "data" / "mvtec_yolo" / "data.yaml"
RESULTS_DIR = BASE_DIR / "results" / "yolo_train"
WEIGHTS_DIR = BASE_DIR / "results" / "yolo_weights"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# MOSAIC DISABLE CALLBACK
# Mosaic ON  → epochs  0 – 19
# Mosaic OFF → epochs 20 – 99
# ─────────────────────────────────────────────
MOSAIC_DISABLE_EPOCH = 20

def on_train_epoch_start(trainer):
    """Callback: disable mosaic augmentation from epoch 20 onward."""
    current_epoch = trainer.epoch          # 0-indexed
    if current_epoch == MOSAIC_DISABLE_EPOCH:
        trainer.train_loader.dataset.mosaic = 0.0
        print(f"\n  [Callback] Epoch {current_epoch}: Mosaic augmentation DISABLED")

# ─────────────────────────────────────────────
# TRAINING CONFIG
# ─────────────────────────────────────────────
TRAIN_ARGS = dict(
    # ── Data ──────────────────────────────────
    data         = str(DATA_YAML),
    imgsz        = 640,

    # ── Schedule ──────────────────────────────
    epochs       = 100,
    batch        = 16,
    workers      = 4,

    # ── Optimiser ─────────────────────────────
    optimizer    = "AdamW",
    lr0          = 0.001,
    lrf          = 0.01,
    momentum     = 0.937,
    weight_decay = 0.0005,
    warmup_epochs= 3,
    warmup_momentum = 0.8,
    warmup_bias_lr  = 0.1,

    # ── Loss (box + cls + dfl) ────────────────
    box          = 7.5,    # box regression gain
    cls          = 0.5,    # classification gain
    dfl          = 1.5,    # distribution focal loss gain
    label_smoothing = 0.0, # PROMPT 5: explicitly zero, no smoothing

    # ── Augmentation (moderate) ───────────────
    mosaic       = 1.0,    # ON initially; callback disables at epoch 20
    augment      = True,
    hsv_h        = 0.015,  # hue
    hsv_s        = 0.5,    # saturation (moderate)
    hsv_v        = 0.3,    # value (moderate)
    degrees      = 5.0,    # rotation (mild)
    translate    = 0.1,
    scale        = 0.4,
    shear        = 1.0,    # mild shear
    perspective  = 0.0,    # no perspective warp
    flipud       = 0.3,
    fliplr       = 0.5,
    mixup        = 0.0,    # disabled — prevents class mixing
    copy_paste   = 0.0,    # disabled — no synthetic overlap
    erasing      = 0.0,    # no random erasing

    # ── No masks ──────────────────────────────
    # Detection task only — no segment/pose heads
    task         = "detect",

    # ── Output ────────────────────────────────
    project      = str(RESULTS_DIR),
    name         = "mvtec_yolov8s_100ep",
    exist_ok     = True,
    save         = True,
    save_period  = 10,      # checkpoint every 10 epochs
    plots        = True,
    verbose      = True,

    # ── Reproducibility ───────────────────────
    seed         = SEED,
    deterministic= True,

    # ── Device ────────────────────────────────
    device       = 0 if torch.cuda.is_available() else "cpu",
    amp          = True,    # mixed precision — RTX 4070 Laptop
)

# ─────────────────────────────────────────────
# SANITY CHECK
# ─────────────────────────────────────────────
def sanity_check():
    print("=" * 65)
    print("  Stage 2: YOLOv8-S Training — Prompt 5 Configuration")
    print("=" * 65)

    assert DATA_YAML.exists(), f"data.yaml not found: {DATA_YAML}"

    with open(DATA_YAML) as f:
        cfg = yaml.safe_load(f)

    nc    = cfg.get("nc", 0)
    names = cfg.get("names", [])
    assert nc == len(names) == 73, f"Expected 73 classes, got nc={nc}, names={len(names)}"

    device_str = ("GPU — " + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU"

    print(f"  data.yaml      : {DATA_YAML}")
    print(f"  Classes (nc)   : {nc}")
    print(f"  Device         : {device_str}")
    print(f"  Model          : YOLOv8-S (small)")
    print(f"  Image size     : {TRAIN_ARGS['imgsz']}")
    print(f"  Epochs         : {TRAIN_ARGS['epochs']}")
    print(f"  Batch          : {TRAIN_ARGS['batch']}")
    print(f"  Label smoothing: {TRAIN_ARGS['label_smoothing']} (disabled)")
    print(f"  Mosaic         : ON for epochs 0–19 → OFF from epoch 20")
    print(f"  Loss weights   : box={TRAIN_ARGS['box']}  cls={TRAIN_ARGS['cls']}  dfl={TRAIN_ARGS['dfl']}")
    print(f"  AMP            : {TRAIN_ARGS['amp']}")
    print(f"  Seed           : {SEED}")
    print(f"  Results dir    : {RESULTS_DIR}")
    print(f"  Weights dir    : {WEIGHTS_DIR}")
    print("=" * 65)

    # Anti-leakage guard: no class name should be just a category name
    for name in names:
        assert "__" in name, f"Class name '{name}' violates category__defect_type format!"
    print("  [PASS] No category leakage — all names in category__defect_type format\n")

# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
def train():
    sanity_check()

    print("  Initialising YOLOv8-S model...")
    model = YOLO("yolov8s.pt")

    # Register mosaic-disable callback
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    print("  [Callback] Mosaic disable callback registered (epoch 20)\n")
    print("  Starting training...\n")

    results = model.train(**TRAIN_ARGS)

    # ── Copy weights to stable location ───────────────────────────
    run_dir = Path(results.save_dir)
    for weight_name in ["best.pt", "last.pt"]:
        src = run_dir / "weights" / weight_name
        dst = WEIGHTS_DIR / weight_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  Saved → {dst}")

    # ── Final metrics ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  TRAINING COMPLETE")
    print("=" * 65)

    m = results.results_dict
    print(f"  mAP50        : {m.get('metrics/mAP50(B)',     0):.4f}")
    print(f"  mAP50-95     : {m.get('metrics/mAP50-95(B)',  0):.4f}")
    print(f"  Precision(B) : {m.get('metrics/precision(B)', 0):.4f}")
    print(f"  Recall(B)    : {m.get('metrics/recall(B)',    0):.4f}")
    print(f"\n  Training dir : {run_dir}")
    print(f"  best.pt      : {WEIGHTS_DIR / 'best.pt'}")
    print(f"  last.pt      : {WEIGHTS_DIR / 'last.pt'}")
    print("=" * 65)


if __name__ == "__main__":
    train()
