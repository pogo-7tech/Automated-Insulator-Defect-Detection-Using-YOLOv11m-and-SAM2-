"""
yolov11m_insulator_defect.py
============================
Complete pipeline for insulator defect detection using YOLOv11m.

Pipeline stages:
  1. Dataset preparation  — copy & sanitise raw images
  2. YOLO training (Stage 1) — insulator-level detector (class: insulator)
  3. SAM-assisted dataset creation — crop insulators, refine bboxes with SAM2
  4. YOLO training (Stage 2) — defect-level detector (Broken / Contamination / Missing Disk)
  5. Evaluation  — mAP, Precision, Recall, F1, FPS across all models
  6. Inference   — two-stage pipeline: detect insulators then detect defects inside each crop

Usage:
    python yolov11m_insulator_defect.py              # run full pipeline
    python yolov11m_insulator_defect.py --mode infer --image /path/to/image.jpg

Dependencies:
    pip install ultralytics opencv-python-headless pillow tqdm numpy \
                matplotlib seaborn pandas optuna pyyaml
"""

# =============================================================================
# 0. Imports
# =============================================================================
import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns          # noqa: F401
import torch
import yaml
from PIL import Image          # noqa: F401  (kept for dataset utilities)
from tqdm import tqdm
from ultralytics import YOLO, SAM
from ultralytics import settings  # noqa: F401  (kept for completeness)

# =============================================================================
# 1. Configuration  — update these paths before running
# =============================================================================

# ---- Dataset paths ----------------------------------------------------------
DATASET_SRC_PATH   = "./data/all-defect"           # raw dataset root
DATASET_COPY_PATH  = "./data/all-defect-copy"       # working copy
DATASET_CLEAN_PATH = "./data/all-defect-clean"      # sanitised images/labels
DATASET_OPTIMIZED_PATH = "./data/insulator_defects_dataset_optimized"  # SAM crops

# ---- Model weights ----------------------------------------------------------
#   Stage-1: insulator-level detector (trained in train_insulator_detector())
INSULATOR_WEIGHTS = "./runs/detect/yolo_insulator_detector/weights/best.pt"
#   Stage-2: defect-level detector (trained in train_defect_detector())
DEFECT_WEIGHTS    = "./runs/detect/yolo11_paper_params/weights/best.pt"
#   SAM2 model (downloaded automatically by ultralytics on first use)
SAM_WEIGHTS       = "sam2.1_l.pt"
#   Base pretrained YOLO backbone
BASE_MODEL        = "yolo11m.pt"

# ---- Evaluation output ------------------------------------------------------
EVAL_OUTPUT_PATH  = "./model_evaluation"

# ---- Inference output -------------------------------------------------------
INFERENCE_OUTPUT_PATH = "./pipeline_results"

# ---- Class definitions ------------------------------------------------------
#   Stage-1 dataset: 4 classes
INSULATOR_CLASSES  = ["Broken", "Contamination layer", "Missing Disk", "insulator"]
INSULATOR_CLASS_ID = 3                # index of the 'insulator' class in stage-1

#   Stage-2 dataset: 3 defect classes only
DEFECT_CLASSES = ["Broken", "Contamination layer", "Missing Disk"]

# =============================================================================
# 2. Utility helpers
# =============================================================================

def yolo_xywh_to_xyxy(xc, yc, w, h, img_w, img_h):
    """Convert YOLO (x_center, y_center, w, h) to pixel (x1, y1, x2, y2)."""
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return int(x1), int(y1), int(x2), int(y2)


def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """Convert pixel bbox to YOLO normalised (xc, yc, w, h)."""
    if img_w <= 0 or img_h <= 0:
        return 0, 0, 0, 0
    xc = (x1 + x2) / 2 / img_w
    yc = (y1 + y2) / 2 / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return xc, yc, bw, bh


def ensure_dir(path, clear=False):
    """Create directory; optionally wipe existing content first."""
    p = Path(path)
    if clear and p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_data_yaml(path, train_rel, val_rel, test_rel, nc, names):
    """Write a YOLO-compatible data.yaml file."""
    root = Path(path).parent
    content = {
        "path": str(root.resolve()),
        "train": train_rel,
        "val":   val_rel,
        "test":  test_rel,
        "nc":    nc,
        "names": names,
    }
    with open(path, "w") as f:
        yaml.dump(content, f, allow_unicode=True, default_flow_style=False)
    print(f"data.yaml written -> {path}")


# =============================================================================
# 3. Dataset Preparation
# =============================================================================

def copy_dataset():
    """Copy raw dataset to a working directory (preserves originals)."""
    src, dst = Path(DATASET_SRC_PATH), Path(DATASET_COPY_PATH)
    if dst.exists():
        print(f"Dataset copy already exists at {dst}")
        return
    print(f"Copying dataset: {src} -> {dst}")
    shutil.copytree(src, dst)
    print(f"Dataset ready at {dst}")


def clean_image_dir(src_dir, dst_dir):
    """Re-encode images via OpenCV to strip corrupt / non-standard files."""
    os.makedirs(dst_dir, exist_ok=True)
    img_files = list(Path(src_dir).glob("*"))
    copied = 0
    for img_path in tqdm(img_files, desc=f"Cleaning {src_dir}"):
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            out_path = Path(dst_dir) / img_path.name
            cv2.imwrite(str(out_path), img)
            copied += 1
        except Exception:
            continue
    print(f"Cleaned {copied}/{len(img_files)} images -> {dst_dir}")


def prepare_clean_dataset():
    """Sanitise all images and copy label files to a clean directory."""
    src_base = Path(DATASET_COPY_PATH)
    dst_base = Path(DATASET_CLEAN_PATH)

    for split in ["train", "valid", "test"]:
        for sub in ["images", "labels"]:
            src = src_base / split / sub
            dst = dst_base / split / sub
            if not src.exists():
                continue
            dst.mkdir(parents=True, exist_ok=True)
            if sub == "images":
                clean_image_dir(str(src), str(dst))
            else:
                for f in src.glob("*.txt"):
                    shutil.copy(f, dst)

    # Write data.yaml for stage-1 training
    yaml_path = Path(DATASET_CLEAN_PATH) / "data.yaml"
    write_data_yaml(
        yaml_path,
        train_rel="train/images",
        val_rel="valid/images",
        test_rel="test/images",
        nc=4,
        names=INSULATOR_CLASSES,
    )
    print(f"Dataset fully cleaned -> {dst_base}")


# =============================================================================
# 4. Model Setup & Training
# =============================================================================

def _setup_cuda():
    """Optimise CUDA memory allocator and clear cache."""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    return device


def train_insulator_detector():
    """
    Stage-1 Training: YOLO11m fine-tuned to detect the 'insulator' class
    from the 4-class dataset.
    """
    device = _setup_cuda()

    data_yaml_path = str(Path(DATASET_CLEAN_PATH) / "data.yaml")
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(
            f"Stage-1 data.yaml not found at {data_yaml_path}. "
            "Run prepare_clean_dataset() first."
        )

    print("Loading YOLO11m pretrained backbone...")
    model = YOLO(BASE_MODEL)

    train_args = dict(
        data=data_yaml_path,
        epochs=50,
        imgsz=416,          # reduced from 640 for memory efficiency
        batch=32,
        name="yolo_insulator_detector",
        classes=[INSULATOR_CLASS_ID],   # train on 'insulator' class only
        amp=True,                       # automatic mixed precision
        device="cuda" if device == "cuda" else "cpu",
        exist_ok=True,
        patience=20,
    )

    print("Starting Stage-1 training (insulator detector)...")
    results = model.train(**train_args)
    print(f"Stage-1 training complete -> best weights: {INSULATOR_WEIGHTS}")
    return results


def train_defect_detector():
    """
    Stage-2 Training: YOLO11m trained on the SAM-augmented insulator crops
    to detect defect sub-types (Broken / Contamination / Missing Disk).

    Uses the paper's exact hyperparameters.
    """
    _setup_cuda()

    data_yaml_path = str(Path(DATASET_OPTIMIZED_PATH) / "data.yaml")
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(
            f"Stage-2 data.yaml not found at {data_yaml_path}. "
            "Run build_sam_augmented_dataset() first."
        )

    print("Loading YOLO11m pretrained backbone for defect training...")
    model = YOLO(BASE_MODEL)

    model.train(
        data=data_yaml_path,
        epochs=60,
        imgsz=640,
        batch=12,   # T4 GPU can handle 12 with YOLO11m
        device="cuda",
        workers=4,
        amp=True,
        verbose=True,
        # Paper hyperparameters
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        box=0.05,
        cls=0.3,
        fliplr=0.5,
        mosaic=1.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        # Output
        name="yolo11_paper_params",
        project="./runs/detect",
        exist_ok=True,
    )

    metrics = model.val()
    print(f"Stage-2 Results: mAP@50 = {metrics.box.map50:.4f}")
    print(f"Stage-2 training complete -> {DEFECT_WEIGHTS}")
    return metrics


# =============================================================================
# 5. SAM-Assisted Dataset Creation
# =============================================================================

def preprocess_for_sam(img):
    """Apply CLAHE (contrast-limited adaptive histogram equalisation) before SAM."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def sam_prompt_strategies(crop):
    """Return three prompting strategies (bbox, mixed, points) for SAM2."""
    h, w = crop.shape[:2]
    cx, cy = w // 2, h // 2
    return [
        {
            "type": "bbox",
            "bboxes": [[0, 0, w - 1, h - 1]],
            "strategy": "full_bbox",
        },
        {
            "type": "mixed",
            "bboxes": [[0, 0, w - 1, h - 1]],
            "points": [[cx, cy]],
            "labels": [1],
            "strategy": "center_point",
        },
        {
            "type": "points",
            "points": [[cx, cy], [w // 4, h // 4], [3 * w // 4, 3 * h // 4]],
            "labels": [1, 1, 1],
            "strategy": "multi_point",
        },
    ]


def select_mask_from_results(sam_results):
    """
    Pick the best SAM mask using a composite score:
        centrality x 0.4 + aspect_ratio x 0.3 + area_score x 0.3
    """
    if not sam_results:
        return None
    if not hasattr(sam_results[0], "masks") or sam_results[0].masks is None:
        return None

    masks = sam_results[0].masks.data
    if masks is None or len(masks) == 0:
        return None

    best, best_score = None, -1
    for m in masks:
        m_np = m.cpu().numpy()
        area = (m_np > 0).sum()
        if area < 100:
            continue
        h, w = m_np.shape
        ys, xs = np.where(m_np > 0)
        if len(xs) == 0 or len(ys) == 0:
            continue

        cx_ratio = xs.mean() / w
        cy_ratio = ys.mean() / h
        central = 1 - (abs(cx_ratio - 0.5) + abs(cy_ratio - 0.5))

        mw = xs.max() - xs.min()
        mh = ys.max() - ys.min()
        aspect = (min(mw, mh) / max(mw, mh)) if max(mw, mh) > 0 else 0

        area_ratio = area / (h * w)
        area_score = 1 - abs(area_ratio - 0.5)

        score = central * 0.4 + aspect * 0.3 + area_score * 0.3
        if score > best_score:
            best_score = score
            best = m_np

    return best


def _process_split_with_sam(split, yolo, sam, root_in, root_out):
    """
    For every image in `split`:
      1. Detect insulators via YOLO.
      2. Crop + enhance each insulator region.
      3. Refine crop boundaries with SAM2.
      4. Save cropped image and re-mapped defect labels.
    """
    in_images  = root_in  / split / "images"
    in_labels  = root_in  / split / "labels"
    out_images = root_out / split / "images"
    out_labels = root_out / split / "labels"

    if not in_images.exists():
        print(f"Skipping {split}: images folder not found.")
        return 0, 0.0

    files = sorted(list(in_images.glob("*")))
    print(f"\n{split}: found {len(files)} images.")

    total_crops = 0
    sam_success = 0

    for img_path in tqdm(files, desc=f"Processing {split}"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        # --- YOLO inference ---
        try:
            results = yolo.predict(
                source=str(img_path),
                imgsz=640,
                conf=0.35,
                iou=0.6,
                classes=[INSULATOR_CLASS_ID],
                verbose=False,
            )
        except Exception:
            continue

        if len(results) == 0 or len(results[0].boxes) == 0:
            continue

        for box in results[0].boxes:
            try:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            except Exception:
                continue

            # Dynamic padding around bbox
            bw_px = max(1, x2 - x1)
            bh_px = max(1, y2 - y1)
            pad_w = max(15, int(bw_px * 0.15))
            pad_h = max(15, int(bh_px * 0.15))
            X1 = max(0, x1 - pad_w)
            Y1 = max(0, y1 - pad_h)
            X2 = min(W - 1, x2 + pad_w)
            Y2 = min(H - 1, y2 + pad_h)

            crop = img[Y1 : Y2 + 1, X1 : X2 + 1]
            if crop.size == 0:
                continue

            enhanced = preprocess_for_sam(crop)

            # --- SAM segmentation (try multiple prompt strategies) ---
            best_mask = None
            for strat in sam_prompt_strategies(enhanced):
                try:
                    if strat["type"] == "bbox":
                        res = sam.predict(
                            source=enhanced, bboxes=strat["bboxes"], verbose=False
                        )
                    elif strat["type"] == "points":
                        res = sam.predict(
                            source=enhanced,
                            points=strat["points"],
                            labels=strat["labels"],
                            verbose=False,
                        )
                    else:  # mixed
                        res = sam.predict(
                            source=enhanced,
                            bboxes=strat.get("bboxes"),
                            points=strat.get("points"),
                            labels=strat.get("labels"),
                            verbose=False,
                        )
                    m = select_mask_from_results(res)
                    if m is not None:
                        if best_mask is None:
                            best_mask = m
                        elif (m > 0).sum() > (best_mask > 0).sum() * 1.1:
                            best_mask = m   # prefer larger mask (10% threshold)
                except Exception:
                    continue

            # --- Refine bbox from mask ---
            if best_mask is not None:
                ys, xs = np.where(best_mask > 0)
                if len(xs) > 0 and len(ys) > 0:
                    fx1 = X1 + int(xs.min())
                    fy1 = Y1 + int(ys.min())
                    fx2 = X1 + int(xs.max())
                    fy2 = Y1 + int(ys.max())
                    sam_success += 1
                else:
                    fx1, fy1, fx2, fy2 = X1, Y1, X2, Y2
            else:
                fx1, fy1, fx2, fy2 = X1, Y1, X2, Y2

            # Clamp to image boundaries
            fx1, fy1 = max(0, fx1), max(0, fy1)
            fx2, fy2 = min(W - 1, fx2), min(H - 1, fy2)
            if fx2 <= fx1 or fy2 <= fy1:
                continue

            final_crop = img[fy1 : fy2 + 1, fx1 : fx2 + 1]
            if final_crop.size == 0:
                continue

            # --- Save crop ---
            out_name = f"{img_path.stem}_ins_{total_crops}.jpg"
            cv2.imwrite(str(out_images / out_name), final_crop)

            # --- Re-map defect labels to crop coordinates ---
            label_lines = []
            label_file  = in_labels / f"{img_path.stem}.txt"

            if label_file.exists():
                for line in label_file.read_text().splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        cid = int(parts[0])
                    except ValueError:
                        continue

                    # Skip the insulator class; keep only defect classes 0-2
                    if cid == INSULATOR_CLASS_ID:
                        continue

                    try:
                        xc, yc, bw_n, bh_n = map(float, parts[1:5])
                    except ValueError:
                        continue

                    ox1 = int((xc - bw_n / 2) * W)
                    oy1 = int((yc - bh_n / 2) * H)
                    ox2 = int((xc + bw_n / 2) * W)
                    oy2 = int((yc + bh_n / 2) * H)

                    # Keep only labels that fall entirely inside the insulator crop
                    if (
                        fx1 <= ox1 <= fx2
                        and fy1 <= oy1 <= fy2
                        and fx1 <= ox2 <= fx2
                        and fy1 <= oy2 <= fy2
                    ):
                        cx1 = ox1 - fx1
                        cy1 = oy1 - fy1
                        cx2 = ox2 - fx1
                        cy2 = oy2 - fy1
                        crop_w = fx2 - fx1 + 1
                        crop_h = fy2 - fy1 + 1
                        if crop_w <= 0 or crop_h <= 0:
                            continue
                        yx, yy, yw, yh = xyxy_to_yolo(cx1, cy1, cx2, cy2, crop_w, crop_h)
                        if 0 <= yx <= 1 and 0 <= yy <= 1 and 0 < yw <= 1 and 0 < yh <= 1:
                            label_lines.append(
                                f"{cid} {yx:.6f} {yy:.6f} {yw:.6f} {yh:.6f}"
                            )

            with open(out_labels / f"{Path(out_name).stem}.txt", "w") as f:
                f.write("\n".join(label_lines))

            total_crops += 1

            # Periodic memory cleanup
            if total_crops % 50 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    rate = sam_success / total_crops if total_crops > 0 else 0.0
    print(f"{split}: total crops = {total_crops}, SAM success = {rate:.2%}")
    return total_crops, rate


def build_sam_augmented_dataset():
    """
    Use the trained insulator detector + SAM2 to:
      1. Detect and crop individual insulators from each image.
      2. Refine crop boundaries using SAM2 segmentation masks.
      3. Re-map ground-truth defect labels to cropped coordinates.
      4. Write a new data.yaml for the resulting dataset.
    """
    device = _setup_cuda()

    root_in  = Path(DATASET_SRC_PATH)
    root_out = Path(DATASET_OPTIMIZED_PATH)

    for split in ["train", "valid", "test"]:
        ensure_dir(root_out / split / "images")
        ensure_dir(root_out / split / "labels")

    # Load models
    yolo_weights = Path(INSULATOR_WEIGHTS)
    if not yolo_weights.exists():
        alt = yolo_weights.parent / "last.pt"
        if alt.exists():
            yolo_weights = alt

    print(f"Loading YOLO insulator detector: {yolo_weights}")
    yolo = YOLO(str(yolo_weights))

    print(f"Loading SAM2 model: {SAM_WEIGHTS}")
    sam = SAM(SAM_WEIGHTS).to(device)

    grand_total = 0
    rates = []

    for split in ["train", "valid", "test"]:
        c, r = _process_split_with_sam(split, yolo, sam, root_in, root_out)
        grand_total += c
        rates.append(r)

    avg_rate = float(np.mean(rates)) if rates else 0.0
    print(f"\nTotal crops: {grand_total}")
    print(f"Avg SAM success rate: {avg_rate:.2%}")

    # Write data.yaml for stage-2
    yaml_path = root_out / "data.yaml"
    write_data_yaml(
        yaml_path,
        train_rel="train/images",
        val_rel="valid/images",
        test_rel="test/images",
        nc=3,
        names=DEFECT_CLASSES,
    )


# =============================================================================
# 6. Evaluation
# =============================================================================

#   Configurable model registry used during evaluation
EVAL_MODEL_PATHS = {
    "YOLO_Insulator_Detector": INSULATOR_WEIGHTS,
    "YOLO11_Defect_Detector":  DEFECT_WEIGHTS,
    "YOLO11_Base":             "yolo11n.pt",   # untrained baseline for reference
}

EVAL_DATASET_PATHS = {
    "insulator_detection": str(Path(DATASET_CLEAN_PATH) / "data.yaml"),
    "defect_detection":    str(Path(DATASET_OPTIMIZED_PATH) / "data.yaml"),
}


def _load_model_for_eval(model_name, model_path):
    """Load a YOLO model with fallback paths."""
    try:
        if model_name == "YOLO11_Base" or os.path.exists(model_path):
            model = YOLO(model_path)
            print(f"Loaded {model_name}: {model_path}")
            return model

        print(f"Model not found: {model_path}")

        fallback_map = {
            "Insulator": ["./runs/detect/yolo_insulator_detector/weights/last.pt"],
            "Defect": [
                "./runs/detect/yolo11l_insulator_defects_safe/weights/last.pt",
                "./runs/detect/yolo11_insulator_defects/weights/best.pt",
            ],
        }
        for key, paths in fallback_map.items():
            if key in model_name:
                for alt in paths:
                    if os.path.exists(alt):
                        model = YOLO(alt)
                        print(f"Loaded fallback {model_name}: {alt}")
                        return model
        return None
    except Exception as e:
        print(f"Error loading {model_name}: {e}")
        return None


def _run_validation(model, dataset_yaml, task_name):
    """Run YOLO val() and return a dict of standard metrics."""
    print(f"\nValidating {task_name}...")
    try:
        if "Base" in task_name:
            print("Base model: validation skipped (not fine-tuned on custom data)")
            return {
                "mAP50": 0.0,
                "mAP50_95": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "note": "Base model - no custom training",
            }

        metrics = model.val(
            data=dataset_yaml,
            split="val",
            plots=True,
            save_json=True,
            verbose=False,
        )

        p     = getattr(metrics.box, "mp",    0.0)
        r     = getattr(metrics.box, "mr",    0.0)
        m50   = getattr(metrics.box, "map50", 0.0)
        m5095 = getattr(metrics.box, "map",   0.0)
        f1    = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        result = {
            "mAP50":     m50,
            "mAP50_95":  m5095,
            "precision": p,
            "recall":    r,
            "f1_score":  f1,
        }
        if hasattr(metrics.box, "maps"):
            result["per_class_mAP"] = (
                metrics.box.maps.tolist()
                if hasattr(metrics.box.maps, "tolist")
                else list(metrics.box.maps)
            )

        print(f"{task_name}: mAP50={m50:.4f}  P={p:.4f}  R={r:.4f}  F1={f1:.4f}")
        return result
    except Exception as e:
        print(f"Validation failed for {task_name}: {e}")
        return None


def _measure_inference_speed(model, model_name, num_tests=10):
    """Warmup then benchmark inference latency and FPS on one validation image."""
    print(f"Measuring speed for {model_name}...")

    candidate_dirs = [
        Path(DATASET_CLEAN_PATH) / "valid" / "images",
        Path(DATASET_OPTIMIZED_PATH) / "valid" / "images",
        Path(DATASET_SRC_PATH) / "valid" / "images",
    ]
    test_image = None
    for d in candidate_dirs:
        if d.exists():
            imgs = list(d.glob("*"))
            if imgs:
                test_image = str(imgs[0])
                break

    if not test_image:
        print("No image found for speed benchmark")
        return 0.0, 0.0

    try:
        for _ in range(3):                         # warm-up runs
            model.predict(test_image, verbose=False)

        times = []
        for _ in range(num_tests):
            t0 = time.time()
            model.predict(source=test_image, conf=0.25, imgsz=640, verbose=False)
            times.append((time.time() - t0) * 1000.0)

        avg = float(np.mean(times))
        fps = 1000.0 / avg if avg > 0 else 0.0
        print(f"  {model_name}: {avg:.2f} +/- {float(np.std(times)):.2f} ms  ({fps:.1f} FPS)")
        return avg, fps
    except Exception as e:
        print(f"Speed benchmark failed for {model_name}: {e}")
        return 0.0, 0.0


def _create_comparison_plots(all_metrics, model_properties, out_dir):
    """Generate bar charts and radar chart; save to out_dir."""
    print("\nCreating comparison plots...")
    if not all_metrics:
        return

    metrics_df = pd.DataFrame(all_metrics).T
    for mname, props in model_properties.items():
        if mname in metrics_df.index:
            for k, v in props.items():
                metrics_df.loc[mname, k] = v

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")

    bar_specs = [
        ("mAP50",                "mAP50",             "skyblue",     (0, 0)),
        ("mAP50_95",             "mAP50-95",           "lightcoral",  (0, 2)),
        ("model_size_mb",        "Model Size (MB)",    "orange",      (1, 0)),
        ("avg_inference_time_ms","Inference Time (ms)","lightgreen",  (1, 1)),
        ("fps",                  "FPS",                "purple",      (1, 2)),
    ]
    for col, title, color, (row, col_idx) in bar_specs:
        if col in metrics_df.columns:
            metrics_df[col].plot(
                kind="bar", ax=axes[row][col_idx], color=color, edgecolor="black"
            )
            axes[row][col_idx].set_title(title)
            axes[row][col_idx].tick_params(axis="x", rotation=45)

    prf = [x for x in ["precision", "recall", "f1_score"] if x in metrics_df.columns]
    if prf:
        metrics_df[prf].plot(
            kind="bar", ax=axes[0][1],
            color=["lightcoral", "lightgreen", "gold"], edgecolor="black"
        )
        axes[0][1].set_title("Precision / Recall / F1")
        axes[0][1].tick_params(axis="x", rotation=45)
        axes[0][1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plot_path = out_dir / "model_comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Comparison plot saved -> {plot_path}")

    # Radar chart
    radar_cols = [
        m for m in ["mAP50", "mAP50_95", "precision", "recall", "f1_score"]
        if m in metrics_df.columns
    ]
    if len(radar_cols) >= 3:
        radar_data = metrics_df[radar_cols].fillna(0)
        denom = (radar_data.max() - radar_data.min()).replace(0, 1)
        radar_norm = (radar_data - radar_data.min()) / denom

        angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection="polar"))
        for mname in radar_norm.index:
            vals = radar_norm.loc[mname].tolist() + [radar_norm.loc[mname].tolist()[0]]
            ax.plot(angles, vals, "o-", linewidth=2, label=mname)
            ax.fill(angles, vals, alpha=0.1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(radar_cols)
        ax.set_ylim(0, 1)
        ax.set_title("Performance Radar Chart", size=16, fontweight="bold")
        ax.legend(bbox_to_anchor=(1.1, 1), loc="upper left")

        radar_path = out_dir / "performance_radar_chart.png"
        plt.savefig(radar_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Radar chart saved -> {radar_path}")


def evaluate():
    """
    Comprehensive evaluation of all models:
      - Runs YOLO val() on the validation split.
      - Measures inference speed / FPS.
      - Generates comparison bar charts and radar chart.
      - Saves a detailed JSON report.
    """
    print("\nComprehensive Model Evaluation")
    print("=" * 50)

    out_dir = Path(EVAL_OUTPUT_PATH)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics:      dict = {}
    model_properties: dict = {}

    for model_name, model_path in EVAL_MODEL_PATHS.items():
        print(f"\n{'='*50}\nEvaluating: {model_name}\n{'='*50}")
        model = _load_model_for_eval(model_name, model_path)
        if model is None:
            continue

        # Select evaluation dataset based on model role
        if "Insulator" in model_name:
            dataset_yaml = EVAL_DATASET_PATHS["insulator_detection"]
            task_name    = f"{model_name} - Insulator Detection"
        elif "Defect" in model_name:
            dataset_yaml = EVAL_DATASET_PATHS["defect_detection"]
            task_name    = f"{model_name} - Defect Detection"
        else:
            dataset_yaml = EVAL_DATASET_PATHS["insulator_detection"]
            task_name    = f"{model_name} - General Detection"

        if "Base" not in model_name:
            metrics = _run_validation(model, dataset_yaml, task_name)
            if metrics:
                all_metrics[model_name] = metrics
        else:
            all_metrics[model_name] = {
                "mAP50": 0.0, "mAP50_95": 0.0,
                "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
                "note": "Base YOLO model (no custom training)",
            }

        # Speed benchmark
        avg_time, fps = _measure_inference_speed(model, model_name)
        size_mb = (
            os.path.getsize(model_path) / (1024 * 1024)
            if os.path.exists(model_path) else 6.0
        )
        model_properties[model_name] = {
            "model_size_mb":        round(size_mb, 2),
            "avg_inference_time_ms": round(avg_time, 2),
            "fps":                  round(fps, 2),
        }

    # Save model properties
    with open(out_dir / "model_properties.json", "w") as f:
        json.dump(model_properties, f, indent=2)

    if not all_metrics:
        print("No models were successfully evaluated.")
        return

    # Plots
    _create_comparison_plots(all_metrics, model_properties, out_dir)

    # Summary table
    summary_df = pd.DataFrame(
        {
            m: {
                "mAP50":     v.get("mAP50", 0),
                "mAP50-95":  v.get("mAP50_95", 0),
                "Precision": v.get("precision", 0),
                "Recall":    v.get("recall", 0),
                "F1":        v.get("f1_score", 0),
            }
            for m, v in all_metrics.items()
        }
    ).T.round(4)

    print("\n" + "=" * 80)
    print("MODEL EVALUATION SUMMARY")
    print("=" * 80)
    print(summary_df.to_string())

    # Detailed JSON report
    report = {
        "model_performance":  all_metrics,
        "model_properties":   model_properties,
    }
    custom = {k: v for k, v in all_metrics.items() if "Base" not in k}
    if custom:
        mdf = pd.DataFrame(custom).T
        best_models = {}
        for metric in ["mAP50", "mAP50_95", "f1_score"]:
            if metric in mdf.columns:
                best = mdf[metric].idxmax()
                best_models[metric] = {
                    "model": best,
                    "score": float(mdf.loc[best, metric]),
                }
        report["best_models"] = best_models

    report_path = out_dir / "detailed_evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nEvaluation complete. Results saved -> {out_dir}")


# =============================================================================
# 7. Inference  — two-stage pipeline
# =============================================================================

class InsulatorDefectPipeline:
    """
    Two-stage detection pipeline:
      Stage 1: Detect insulators in the full image.
      Stage 2: For each insulator crop, detect defects.
    """

    COLORS = {
        "insulator":            (0, 255, 0),        # green
        "broken":               (255, 0, 0),        # red
        "contamination_layer":  (0, 255, 255),      # cyan
        "missing_disk":         (255, 0, 255),      # magenta
    }

    def __init__(
        self,
        insulator_weights: str = INSULATOR_WEIGHTS,
        defect_weights:    str = DEFECT_WEIGHTS,
    ):
        self.insulator_detector = None
        self.defect_detector    = None
        self._load_models(insulator_weights, defect_weights)

    def _load_models(self, insulator_weights, defect_weights):
        print("Loading models...")

        insulator_fallbacks = [
            insulator_weights,
            "./runs/detect/yolo_insulator_detector/weights/last.pt",
        ]
        for path in insulator_fallbacks:
            if os.path.exists(path):
                try:
                    self.insulator_detector = YOLO(path)
                    print(f"Insulator detector loaded: {path}")
                    break
                except Exception as e:
                    print(f"  Failed {path}: {e}")

        defect_fallbacks = [
            defect_weights,
            "./runs/detect/yolo11_paper_params/weights/last.pt",
            "./runs/detect/yolo11l_insulator_defects_safe/weights/last.pt",
        ]
        for path in defect_fallbacks:
            if os.path.exists(path):
                try:
                    self.defect_detector = YOLO(path)
                    print(f"Defect detector loaded: {path}")
                    break
                except Exception as e:
                    print(f"  Failed {path}: {e}")

        loaded = []
        if self.insulator_detector:
            loaded.append("Insulator Detector")
        if self.defect_detector:
            loaded.append("Defect Detector")
        if loaded:
            print(f"Models loaded: {', '.join(loaded)}")
        else:
            print("ERROR: No models loaded. Check weight paths in configuration.")

    # ---- Detection helpers --------------------------------------------------

    def detect_insulators(self, image):
        """Detect insulators in a BGR image; return list of detection dicts."""
        if not self.insulator_detector:
            return []
        results = self.insulator_detector.predict(
            source=image, conf=0.25, iou=0.45, imgsz=640, verbose=False
        )
        detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if cls == INSULATOR_CLASS_ID:
                    detections.append({
                        "bbox":       list(map(int, box.xyxy[0].cpu().numpy())),
                        "confidence": float(box.conf[0]),
                        "class":      "insulator",
                        "class_id":   cls,
                    })
        return detections

    def detect_defects(self, image, insulator_bbox):
        """Crop insulator region and detect defects within it."""
        if not self.defect_detector:
            return []
        x1, y1, x2, y2 = insulator_bbox
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        results = self.defect_detector.predict(
            source=crop, conf=0.3, iou=0.4, imgsz=640, verbose=False
        )
        detections = []
        for r in results:
            for box in r.boxes:
                dx1, dy1, dx2, dy2 = map(int, box.xyxy[0].cpu().numpy())
                cls = int(box.cls[0])
                defect_type = (
                    DEFECT_CLASSES[cls] if cls < len(DEFECT_CLASSES) else f"Class_{cls}"
                )
                detections.append({
                    "bbox":       [x1 + dx1, y1 + dy1, x1 + dx2, y1 + dy2],
                    "confidence": float(box.conf[0]),
                    "class":      defect_type,
                    "class_id":   cls,
                })
        return detections

    # ---- Visualisation ------------------------------------------------------

    def _draw_box(self, image, bbox, color, label):
        x1, y1, x2, y2 = bbox
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - th - bl - 5), (x1 + tw, y1), color, -1)
        cv2.putText(image, label, (x1, y1 - bl - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return image

    # ---- Public API ---------------------------------------------------------

    def process_image(self, image_path_or_array):
        """
        Run the two-stage pipeline on an image.

        Parameters
        ----------
        image_path_or_array : str or np.ndarray
            Path to an image file or a BGR numpy array.

        Returns
        -------
        result_image : np.ndarray (RGB)
            Annotated image with bounding boxes drawn.
        detections : dict
            {"insulators": [...], "defects": [...]}
        source_name : str
        """
        if isinstance(image_path_or_array, (str, Path)):
            img_bgr = cv2.imread(str(image_path_or_array))
            if img_bgr is None:
                print(f"Could not read image: {image_path_or_array}")
                return None, None, str(image_path_or_array)
            source_name = str(image_path_or_array)
        else:
            img_bgr     = image_path_or_array.copy()
            source_name = "array"

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        canvas  = img_rgb.copy()

        # Stage 1: detect insulators
        print("1. Detecting insulators...")
        insulators = self.detect_insulators(img_bgr)
        print(f"   -> {len(insulators)} insulator(s)")
        for ins in insulators:
            canvas = self._draw_box(
                canvas, ins["bbox"], self.COLORS["insulator"],
                f"Insulator {ins['confidence']:.2f}"
            )

        # Stage 2: detect defects inside each insulator crop
        print("2. Detecting defects...")
        all_defects = []
        for i, ins in enumerate(insulators):
            defects = self.detect_defects(img_bgr, ins["bbox"])
            all_defects.extend(defects)
            for d in defects:
                color_key = d["class"].lower().replace(" ", "_")
                color = self.COLORS.get(color_key, self.COLORS["broken"])
                canvas = self._draw_box(
                    canvas, d["bbox"], color,
                    f"{d['class']} {d['confidence']:.2f}"
                )
                d["insulator_id"] = i

        print(
            f"   -> {len(all_defects)} defect(s) across "
            f"{len(insulators)} insulator(s)"
        )
        return canvas, {"insulators": insulators, "defects": all_defects}, source_name

    def print_report(self, source_name, detections):
        """Print a formatted detection summary to stdout."""
        print("\n DETECTION REPORT")
        print("=" * 50)
        name = Path(source_name).name if source_name != "array" else "array"
        print(f"Source     : {name}")
        print(f"Insulators : {len(detections['insulators'])}")
        print(f"Defects    : {len(detections['defects'])}")
        if detections["defects"]:
            tally: dict = {}
            for d in detections["defects"]:
                tally[d["class"]] = tally.get(d["class"], 0) + 1
            for cls_name, cnt in tally.items():
                print(f"  {cls_name}: {cnt}")
        if detections["insulators"]:
            confs = [d["confidence"] for d in detections["insulators"]]
            print(f"Insulator conf: {np.mean(confs):.3f} +/- {np.std(confs):.3f}")
        if detections["defects"]:
            confs = [d["confidence"] for d in detections["defects"]]
            print(f"Defect conf   : {np.mean(confs):.3f} +/- {np.std(confs):.3f}")


def predict(image_path: str, save: bool = True, show: bool = False):
    """
    Run the full two-stage inference pipeline on a single image.

    Parameters
    ----------
    image_path : str
        Path to the input image.
    save : bool
        Save annotated image and JSON detections to INFERENCE_OUTPUT_PATH.
    show : bool
        Display the result interactively (requires a display).

    Returns
    -------
    result_image : np.ndarray (RGB) or None
    detections   : dict or None
    """
    pipeline = InsulatorDefectPipeline()
    result_image, detections, source_name = pipeline.process_image(image_path)

    if result_image is None:
        return None, None

    pipeline.print_report(source_name, detections)

    if show:
        plt.figure(figsize=(15, 10))
        plt.imshow(result_image)
        plt.title(
            f"Detections: {Path(source_name).name}", fontsize=14, fontweight="bold"
        )
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    if save:
        out_dir = Path(INFERENCE_OUTPUT_PATH)
        out_dir.mkdir(parents=True, exist_ok=True)

        stem     = Path(source_name).stem if source_name != "array" else "result"
        img_out  = out_dir / f"result_{stem}.jpg"
        json_out = out_dir / f"detections_{stem}.json"

        cv2.imwrite(str(img_out), cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
        with open(json_out, "w") as f:
            json.dump(detections, f, indent=2, default=str)

        print(f"Result image    -> {img_out}")
        print(f"Detections JSON -> {json_out}")

    return result_image, detections


# =============================================================================
# 8. Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="YOLOv11m Insulator Defect Detection Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["full", "prepare", "train1", "sam", "train2", "evaluate", "infer"],
        default="full",
        help=(
            "Pipeline stage to run:\n"
            "  full      - run all stages end-to-end\n"
            "  prepare   - copy & clean the dataset only\n"
            "  train1    - train the insulator detector (Stage 1)\n"
            "  sam       - build SAM-augmented dataset\n"
            "  train2    - train the defect detector (Stage 2)\n"
            "  evaluate  - evaluate all models\n"
            "  infer     - run inference on an image (requires --image)\n"
        ),
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to input image for inference (used with --mode infer)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the inference result interactively (requires a display/GUI)",
    )
    args = parser.parse_args()

    if args.mode in ("prepare", "full"):
        print("\n[1/5] Dataset Preparation")
        copy_dataset()
        prepare_clean_dataset()

    if args.mode in ("train1", "full"):
        print("\n[2/5] Stage-1 Training - Insulator Detector")
        train_insulator_detector()

    if args.mode in ("sam", "full"):
        print("\n[3/5] SAM-Augmented Dataset Creation")
        build_sam_augmented_dataset()

    if args.mode in ("train2", "full"):
        print("\n[4/5] Stage-2 Training - Defect Detector")
        train_defect_detector()

    if args.mode in ("evaluate", "full"):
        print("\n[5/5] Evaluation")
        evaluate()

    if args.mode == "infer":
        if args.image is None:
            parser.error("--image is required when --mode is 'infer'")
        print(f"\nRunning inference on: {args.image}")
        predict(args.image, save=True, show=args.show)


if __name__ == "__main__":
    main()
