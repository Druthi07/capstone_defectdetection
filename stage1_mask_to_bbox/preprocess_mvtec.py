"""
Stage 1: MVTec AD Dataset Preprocessing
Converts pixel-level segmentation masks to YOLO-format bounding boxes.

Pipeline constraints enforced:
- Ground truth masks used ONLY to derive bounding boxes (never as features)
- Normal images are SKIPPED entirely
- Each defect type within a category gets a unique class ID
- Multiple bounding boxes per image supported (one per connected component)
"""

import os
import cv2
import numpy as np
import shutil
import yaml
from pathlib import Path
from skimage import measure
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MVTEC_ROOT   = Path(r"F:\Capstone_DefectDetection\mvtec_anomaly_detection")
YOLO_ROOT    = Path(r"F:\Capstone_DefectDetection\data\mvtec_yolo")
CONFIGS_DIR  = Path(r"F:\Capstone_DefectDetection\configs")

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

SEED = 42
TRAIN_RATIO = 0.8   # 80% train, 20% val

# Minimum bbox area (normalised) to filter noise
MIN_BBOX_AREA = 1e-5

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def get_defect_types(category: str) -> list[str]:
    """Return sorted list of defect sub-folders (excludes 'good')."""
    gt_dir = MVTEC_ROOT / category / "ground_truth"
    if not gt_dir.exists():
        return []
    return sorted([d.name for d in gt_dir.iterdir() if d.is_dir()])


def build_class_map(categories: list[str]) -> tuple[dict, list[str]]:
    """
    Build a global class-ID map across all categories.
    Key  : (category, defect_type)
    Value: integer class ID
    Also returns flat list of class names.
    """
    class_map = {}
    class_names = []
    cid = 0
    for cat in sorted(categories):
        for defect in get_defect_types(cat):
            key = (cat, defect)
            class_map[key] = cid
            class_names.append(f"{cat}__{defect}")
            cid += 1
    return class_map, class_names


def mask_to_bboxes(mask_path: Path) -> list[list[float]]:
    """
    Load a binary mask and return YOLO-normalised bounding boxes
    for each connected component.
    Returns list of [x_center, y_center, width, height] (all 0-1).
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []

    # Binarise (some masks are 0/255, some use other values)
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)

    H, W = binary.shape
    bboxes = []

    # Label connected components
    labeled = measure.label(binary, connectivity=2)
    regions = measure.regionprops(labeled)

    for region in regions:
        # region.bbox → (min_row, min_col, max_row, max_col)
        min_r, min_c, max_r, max_c = region.bbox

        x_center = ((min_c + max_c) / 2) / W
        y_center = ((min_r + max_r) / 2) / H
        width    = (max_c - min_c) / W
        height   = (max_r - min_r) / H

        area = width * height
        if area < MIN_BBOX_AREA:
            continue  # skip noise

        bboxes.append([x_center, y_center, width, height])

    return bboxes


def save_label(label_path: Path, class_id: int, bboxes: list[list[float]]):
    """Write YOLO label file: one line per bbox."""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w") as f:
        for bbox in bboxes:
            x, y, w, h = bbox
            f.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


# ─────────────────────────────────────────────
# MAIN PREPROCESSING
# ─────────────────────────────────────────────

def preprocess():
    np.random.seed(SEED)

    print("=" * 60)
    print("  Stage 1: MVTec AD → YOLO Format")
    print("=" * 60)

    # Build global class map
    class_map, class_names = build_class_map(CATEGORIES)
    print(f"\n  Total defect classes : {len(class_names)}")
    for name in class_names:
        print(f"    [{class_map[tuple(name.split('__'))]:>3d}]  {name}")

    # Create output dirs
    for split in ["train", "val"]:
        (YOLO_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "total_images": 0,
        "total_bboxes": 0,
        "skipped_no_mask": 0,
        "skipped_no_bbox": 0,
        "per_category": {}
    }

    # ── Process each category ──────────────────────────────────────
    for category in tqdm(CATEGORIES, desc="Categories", unit="cat"):
        test_dir = MVTEC_ROOT / category / "test"
        gt_dir   = MVTEC_ROOT / category / "ground_truth"

        if not test_dir.exists():
            print(f"  [WARN] Missing test dir for {category}")
            continue

        defect_types = get_defect_types(category)
        cat_stats = {"images": 0, "bboxes": 0}

        for defect_type in tqdm(defect_types, desc=f"  {category}", leave=False):
            img_dir  = test_dir  / defect_type
            mask_dir = gt_dir    / defect_type
            class_id = class_map[(category, defect_type)]

            if not img_dir.exists():
                continue

            image_files = sorted(list(img_dir.glob("*.png")) + 
                                  list(img_dir.glob("*.jpg")) +
                                  list(img_dir.glob("*.bmp")))

            # Deterministic train/val split
            np.random.shuffle(image_files)
            n_train = max(1, int(len(image_files) * TRAIN_RATIO))
            splits = {"train": image_files[:n_train],
                      "val":   image_files[n_train:]}

            for split, files in splits.items():
                for img_path in files:
                    stem = img_path.stem

                    # Find corresponding mask
                    # MVTec mask naming: <stem>_mask.png
                    mask_path = mask_dir / f"{stem}_mask.png"
                    if not mask_path.exists():
                        # Some categories use raw stem
                        mask_path = mask_dir / f"{stem}.png"
                    if not mask_path.exists():
                        stats["skipped_no_mask"] += 1
                        continue

                    bboxes = mask_to_bboxes(mask_path)

                    if not bboxes:
                        stats["skipped_no_bbox"] += 1
                        continue

                    # Unique filename: category__defect__stem
                    unique_stem = f"{category}__{defect_type}__{stem}"
                    ext = img_path.suffix

                    # Copy image
                    dst_img = YOLO_ROOT / "images" / split / f"{unique_stem}{ext}"
                    shutil.copy2(img_path, dst_img)

                    # Save label
                    dst_lbl = YOLO_ROOT / "labels" / split / f"{unique_stem}.txt"
                    save_label(dst_lbl, class_id, bboxes)

                    cat_stats["images"] += 1
                    cat_stats["bboxes"] += len(bboxes)
                    stats["total_images"] += 1
                    stats["total_bboxes"] += len(bboxes)

        stats["per_category"][category] = cat_stats

    # ── Save data.yaml ─────────────────────────────────────────────
    data_yaml = {
        "path":  str(YOLO_ROOT),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(class_names),
        "names": class_names
    }
    yaml_path = YOLO_ROOT / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)

    # Also save a copy in configs/
    with open(CONFIGS_DIR / "yolo.yaml", "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)

    # ── Print summary ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"  Total images processed : {stats['total_images']}")
    print(f"  Total bounding boxes   : {stats['total_bboxes']}")
    print(f"  Skipped (no mask)      : {stats['skipped_no_mask']}")
    print(f"  Skipped (empty mask)   : {stats['skipped_no_bbox']}")
    print(f"\n  data.yaml saved to     : {yaml_path}")
    print(f"  yolo.yaml saved to     : {CONFIGS_DIR / 'yolo.yaml'}")
    print("\n  Per-category breakdown:")
    for cat, s in stats["per_category"].items():
        print(f"    {cat:<15s}  images={s['images']:>4d}  bboxes={s['bboxes']:>5d}")
    print("=" * 60)


if __name__ == "__main__":
    preprocess()
