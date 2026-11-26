from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from tvs.anpr.localizer_v6f import PlateLocalizerV6F

IMAGE_DIR = ROOT / "data" / "iurs_npd" / "test"
ANNOTATION_FILE = ROOT / "data" / "processed_npds" / "test" / "_annotations.coco.json"
OUTPUT_DIR = ROOT / "evaluation" / "pretrained_detector_test"

# Public pretrained YOLOv8n plate detector. Its model card declares MIT.
HF_REPO = "Koushim/yolov8-license-plate-detection"
HF_FILENAME = "best.pt"
MODEL_CARD = "https://huggingface.co/Koushim/yolov8-license-plate-detection"

IOU_THRESHOLDS = (0.25, 0.50, 0.75)
CONFIDENCE_THRESHOLDS = (0.40,)


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def calculate_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def maximum_matching(ground_truth, predictions, threshold):
    # Maximum-cardinality one-to-one matching (same evaluation rule as V6-F).
    adjacency = []
    for gt in ground_truth:
        adjacency.append([
            index for index, pred in enumerate(predictions)
            if calculate_iou(gt, pred) >= threshold
        ])

    pred_to_gt = {}

    def assign(gt_index, visited):
        for pred_index in adjacency[gt_index]:
            if pred_index in visited:
                continue
            visited.add(pred_index)
            if pred_index not in pred_to_gt or assign(pred_to_gt[pred_index], visited):
                pred_to_gt[pred_index] = gt_index
                return True
        return False

    for gt_index in range(len(ground_truth)):
        assign(gt_index, set())
    return len(pred_to_gt)


def load_dataset():
    with ANNOTATION_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data["images"]
    ground_truth = defaultdict(list)
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        ground_truth[ann["image_id"]].append(xywh_to_xyxy((x, y, w, h)))
    return images, ground_truth


def load_pretrained_model():
    try:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency. Install with: pip install ultralytics huggingface_hub"
        ) from exc

    print(f"Downloading/loading pretrained weights: {HF_REPO}/{HF_FILENAME}")
    weights_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)
    return YOLO(weights_path)


def choose_device(requested):
    if requested != "auto":
        return requested
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def evaluate(args):
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Validation images not found: {IMAGE_DIR}")
    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(f"COCO annotations not found: {ANNOTATION_FILE}")

    images, ground_truth = load_dataset()
    if args.max_images:
        images = images[:args.max_images]

    device = choose_device(args.device)
    print(f"Held-out test images: {len(images)}")
    print(f"Device: {device}")
    print(f"Ground-truth plates in selected images: "
          f"{sum(len(ground_truth[item['id']]) for item in images)}")

    # Load the neural detector once. Run at a low confidence floor once per
    # image, then evaluate three confidence operating points without rerunning.
    model = load_pretrained_model()
    v6f = PlateLocalizerV6F()

    records = []
    per_image = []
    totals = {
        "V6-F": {t: {"tp": 0, "pred": 0, "gt": 0} for t in IOU_THRESHOLDS},
    }
    for conf in CONFIDENCE_THRESHOLDS:
        totals[f"YOLOv8n_conf_{conf:.2f}"] = {
            t: {"tp": 0, "pred": 0, "gt": 0} for t in IOU_THRESHOLDS
        }

    v6f_time = 0.0
    yolo_time = 0.0
    processed = 0
    unreadable = 0
    failed = []

    for position, metadata in enumerate(images, start=1):
        image_path = IMAGE_DIR / Path(metadata["file_name"])
        image = cv2.imread(str(image_path))
        if image is None:
            unreadable += 1
            continue

        image_id = metadata["id"]
        gt_boxes = ground_truth[image_id]

        # Existing baseline.
        start = time.perf_counter()
        v6f_candidates = v6f.localize(image)
        v6f_time += time.perf_counter() - start
        v6f_boxes = [
            xywh_to_xyxy(candidate.bbox)
            for candidate in v6f_candidates
        ]

        # New pretrained model. One inference per image at confidence floor .05.
        start = time.perf_counter()
        try:
            result = model.predict(
                source=image,
                imgsz=args.imgsz,
                conf=0.05,
                iou=0.50,
                device=device,
                verbose=False,
                max_det=300,
            )[0]
            yolo_time += time.perf_counter() - start
            if result.boxes is None or len(result.boxes) == 0:
                yolo_boxes = []
                yolo_scores = []
            else:
                yolo_boxes = result.boxes.xyxy.cpu().numpy().astype(float).tolist()
                yolo_scores = result.boxes.conf.cpu().numpy().astype(float).tolist()
        except Exception as exc:
            failed.append({"image_id": image_id, "file_name": metadata["file_name"],
                           "error": repr(exc)})
            continue

        processed += 1
        for name, boxes, scores in [
            ("V6-F", v6f_boxes, None),
        ]:
            for threshold in IOU_THRESHOLDS:
                tp = maximum_matching(gt_boxes, boxes, threshold)
                totals[name][threshold]["tp"] += tp
                totals[name][threshold]["pred"] += len(boxes)
                totals[name][threshold]["gt"] += len(gt_boxes)

        for conf in CONFIDENCE_THRESHOLDS:
            selected = [box for box, score in zip(yolo_boxes, yolo_scores) if score >= conf]
            name = f"YOLOv8n_conf_{conf:.2f}"
            for threshold in IOU_THRESHOLDS:
                tp = maximum_matching(gt_boxes, selected, threshold)
                totals[name][threshold]["tp"] += tp
                totals[name][threshold]["pred"] += len(selected)
                totals[name][threshold]["gt"] += len(gt_boxes)

        per_image.append({
            "image_id": image_id,
            "file_name": metadata["file_name"],
            "ground_truth": len(gt_boxes),
            "v6f_predictions": len(v6f_boxes),
            "yolo_raw_predictions_conf_0_05": len(yolo_boxes),
            "yolo_confidences": ";".join(f"{s:.4f}" for s in yolo_scores),
        })

        if position % 100 == 0 or position == len(images):
            print(f"[{position}/{len(images)}] processed={processed}, "
                  f"unreadable={unreadable}, failed={len(failed)}")

    if processed == 0:
        raise RuntimeError("No images were successfully evaluated by the detector.")

    summary = []
    for name, thresholds in totals.items():
        for threshold, values in thresholds.items():
            tp = values["tp"]
            fp = values["pred"] - tp
            fn = values["gt"] - tp
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall else 0.0)
            summary.append({
                "method": name,
                "iou_threshold": threshold,
                "images_processed": processed,
                "ground_truth": values["gt"],
                "predictions": values["pred"],
                "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall, "f1": f1,
                "mean_inference_ms_per_image": (
                    (v6f_time if name == "V6-F" else yolo_time) / processed * 1000
                ),
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    with (OUTPUT_DIR / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    report = {
        "model_repo": HF_REPO,
        "model_card": MODEL_CARD,
        "model_file": HF_FILENAME,
        "model_card_license": "MIT (verify upstream model/data provenance before redistribution)",
        "device": device,
        "imgsz": args.imgsz,
        "confidence_thresholds": list(CONFIDENCE_THRESHOLDS),
        "iou_thresholds": list(IOU_THRESHOLDS),
        "images_available": len(images),
        "images_processed": processed,
        "unreadable_images": unreadable,
        "inference_failed_images": len(failed),
        "v6f_total_inference_seconds": round(v6f_time, 3),
        "yolo_total_inference_seconds": round(yolo_time, 3),
        "failed_images": failed,
        "results": summary,
        "important_note": (
            "The pretrained model card does not document a sufficiently detailed "
            "training-data breakdown or independent NPDS result. These are this "
            "project's measured results; do not quote the model card as benchmark proof."
        ),
    }
    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nCOMPARISON SUMMARY")
    print("-" * 96)
    print(f"{'Method':24s} {'IoU':>5s} {'P':>8s} {'R':>8s} {'F1':>8s} "
          f"{'Pred':>7s} {'ms/img':>9s}")
    for row in summary:
        print(f"{row['method']:24s} {row['iou_threshold']:5.2f} "
              f"{row['precision']*100:7.2f}% {row['recall']*100:7.2f}% "
              f"{row['f1']*100:7.2f}% {row['predictions']:7d} "
              f"{row['mean_inference_ms_per_image']:9.2f}")

    print("\nSaved:")
    print(OUTPUT_DIR / "summary.csv")
    print(OUTPUT_DIR / "summary.json")
    print(OUTPUT_DIR / "per_image.csv")
    if failed:
        print(f"Warning: {len(failed)} images failed inference; see summary.json.")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pretrained YOLOv8n at the validation-selected 0.40 confidence threshold on the held-out test split, against V6-F."
    )
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, 0, or another Ultralytics device string")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-images", type=int, default=0,
                        help="Optional smoke test limit; 0 evaluates the full validation split.")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
