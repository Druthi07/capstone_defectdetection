"""
Stage 3: YOLO Inference → Defect Metadata CSV
===============================================
Prompt 6 constraints enforced:
  - Runs on ALL images (normal + defective) across all 15 categories
  - Extracts per-detection: image_id, category, defect_type, bbox, area,
    confidence, image_width, image_height
  - One row = one defect instance
  - Output: data/mvtec_csv/detections.csv
  - Uses best.pt from Stage 2
  - No labels used as features (detections only from model output)
"""

import csv
import yaml
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR     = Path(r"F:\Capstone_DefectDetection")
MVTEC_ROOT   = BASE_DIR / "mvtec_anomaly_detection"
WEIGHTS_PATH = BASE_DIR / "results" / "yolo_weights" / "best.pt"
DATA_YAML    = BASE_DIR / "data" / "mvtec_yolo" / "data.yaml"
OUTPUT_CSV   = BASE_DIR / "data" / "mvtec_csv" / "detections.csv"

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

# Inference settings
CONF_THRESHOLD = 0.25    # minimum confidence to record a detection
IOU_THRESHOLD  = 0.45    # NMS IoU threshold
IMGSZ          = 640

# ─────────────────────────────────────────────
# LOAD CLASS NAMES FROM data.yaml
# ─────────────────────────────────────────────
def load_class_names() -> list[str]:
    with open(DATA_YAML) as f:
        cfg = yaml.safe_load(f)
    return cfg["names"]   # list of 73 "category__defect_type" strings


# ─────────────────────────────────────────────
# COLLECT ALL IMAGES
# ─────────────────────────────────────────────
def collect_images() -> list[dict]:
    """
    Walk all 15 categories, both train/ and test/ splits,
    including normal/ (good) subdirs.
    Returns list of dicts with keys: path, category, split, subfolder
    """
    IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
    records = []

    for cat in CATEGORIES:
        for split in ["train", "test"]:
            split_dir = MVTEC_ROOT / cat / split
            if not split_dir.exists():
                continue
            for subfolder in sorted(split_dir.iterdir()):
                if not subfolder.is_dir():
                    continue
                for img_path in sorted(subfolder.iterdir()):
                    if img_path.suffix.lower() in IMAGE_EXTS:
                        records.append({
                            "path"     : img_path,
                            "category" : cat,
                            "split"    : split,
                            "subfolder": subfolder.name,   # "good" or defect type
                        })

    return records


# ─────────────────────────────────────────────
# MAIN INFERENCE
# ─────────────────────────────────────────────
def run_inference():
    print("=" * 65)
    print("  Stage 3: YOLO Inference → detections.csv")
    print("=" * 65)

    # Validate weights
    assert WEIGHTS_PATH.exists(), f"Weights not found: {WEIGHTS_PATH}"

    # Load model
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"  Weights   : {WEIGHTS_PATH}")
    print(f"  Device    : {'GPU — ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  Conf thr  : {CONF_THRESHOLD}")
    print(f"  IoU thr   : {IOU_THRESHOLD}")
    print(f"  Output    : {OUTPUT_CSV}")
    print("=" * 65)

    model      = YOLO(str(WEIGHTS_PATH))
    class_names = load_class_names()

    # Collect all images
    image_records = collect_images()
    print(f"\n  Total images to process: {len(image_records)}\n")

    # CSV columns
    FIELDS = [
        "image_id",
        "category",
        "split",
        "true_subfolder",     # ground truth subfolder (good / defect_type) — NOT used as feature
        "defect_type",        # predicted by YOLO
        "class_id",
        "x_center", "y_center", "width", "height",
        "bbox_area",
        "confidence",
        "image_width",
        "image_height",
    ]

    stats = {
        "total_images"    : 0,
        "images_with_det" : 0,
        "total_detections": 0,
        "no_detection"    : 0,
    }

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FIELDS)
        writer.writeheader()

        for rec in tqdm(image_records, desc="Inference", unit="img"):
            img_path  = rec["path"]
            category  = rec["category"]
            split     = rec["split"]
            subfolder = rec["subfolder"]

            # Unique image ID: category__split__subfolder__stem
            image_id = f"{category}__{split}__{subfolder}__{img_path.stem}"

            # Run inference (batch=1)
            result = model.predict(
                source    = str(img_path),
                conf      = CONF_THRESHOLD,
                iou       = IOU_THRESHOLD,
                imgsz     = IMGSZ,
                device    = device,
                verbose   = False,
                save      = False,
                save_txt  = False,
            )[0]

            stats["total_images"] += 1

            img_h, img_w = result.orig_shape   # (H, W)
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                stats["no_detection"] += 1
                continue

            stats["images_with_det"] += 1

            for box in boxes:
                cls_id   = int(box.cls.item())
                conf     = float(box.conf.item())
                # xywhn = normalised [x_center, y_center, w, h]
                xywhn    = box.xywhn[0].tolist()
                x_c, y_c, bw, bh = xywhn
                area     = bw * bh

                # Decode predicted class name
                full_cls   = class_names[cls_id]          # e.g. "bottle__broken_large"
                parts      = full_cls.split("__", 1)
                pred_defect = parts[1] if len(parts) == 2 else full_cls

                writer.writerow({
                    "image_id"      : image_id,
                    "category"      : category,
                    "split"         : split,
                    "true_subfolder": subfolder,
                    "defect_type"   : pred_defect,
                    "class_id"      : cls_id,
                    "x_center"      : round(x_c,  6),
                    "y_center"      : round(y_c,  6),
                    "width"         : round(bw,   6),
                    "height"        : round(bh,   6),
                    "bbox_area"     : round(area, 8),
                    "confidence"    : round(conf, 4),
                    "image_width"   : img_w,
                    "image_height"  : img_h,
                })

                stats["total_detections"] += 1

    # ── Summary ───────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  INFERENCE COMPLETE")
    print("=" * 65)
    print(f"  Total images processed : {stats['total_images']}")
    print(f"  Images with detections : {stats['images_with_det']}")
    print(f"  Images with no det.    : {stats['no_detection']}")
    print(f"  Total detections (rows): {stats['total_detections']}")
    print(f"\n  CSV saved → {OUTPUT_CSV}")
    print("=" * 65)

    # ── Quick preview ─────────────────────────────────────────────
    print("\n  First 5 rows preview:")
    print(f"  {'image_id':<50} {'defect_type':<25} {'conf':>6}  {'area':>8}")
    print("  " + "-" * 95)

    import pandas as pd
    df = pd.read_csv(OUTPUT_CSV)
    for _, row in df.head(5).iterrows():
        print(f"  {str(row['image_id']):<50} {str(row['defect_type']):<25} "
              f"{row['confidence']:>6.4f}  {row['bbox_area']:>8.6f}")

    print(f"\n  Total rows in CSV: {len(df)}")
    print(f"  Unique categories: {df['category'].nunique()}")
    print(f"  Unique defect types detected: {df['defect_type'].nunique()}")


if __name__ == "__main__":
    run_inference()
