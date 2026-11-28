#!/usr/bin/env python
"""Evaluate the existing ANPR plate detector on the IURS_NPD TEST split.

By default, loads the same pretrained detector configured in anpr.py:
Koushim/yolov8-license-plate-detection / best.pt

Custom project protocol: aggregate precision/recall/F1 at IoU 0.25, 0.50,
and 0.75 using greedy one-to-one matching per image. This is not claimed
to be the dataset owner's official metric protocol.
"""
from __future__ import annotations

import argparse
import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "Koushim/yolov8-license-plate-detection"
MODEL_FILE = "best.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def greedy_matches(preds, gts, threshold):
    pairs = sorted(
        (
            (iou(pred, gt), pred_index, gt_index)
            for pred_index, pred in enumerate(preds)
            for gt_index, gt in enumerate(gts)
        ),
        reverse=True,
    )
    used_predictions, used_ground_truth = set(), set()
    for score, pred_index, gt_index in pairs:
        if score < threshold:
            break
        if pred_index not in used_predictions and gt_index not in used_ground_truth:
            used_predictions.add(pred_index)
            used_ground_truth.add(gt_index)
    tp = len(used_predictions)
    return tp, len(preds) - tp, len(gts) - len(used_ground_truth)


def load_model(weights: Path | None):
    from ultralytics import YOLO

    if weights is not None:
        if not weights.is_file():
            raise FileNotFoundError(f"Local model weights not found: {weights}")
        model_path = str(weights)
        model_source = {"type": "local_weights", "path": str(weights.resolve())}
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to load the configured pretrained "
                "detector. Install it with: pip install huggingface_hub"
            ) from exc

        print(f"Downloading/loading detector from Hugging Face: {MODEL_REPO}/{MODEL_FILE}")
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
        model_source = {
            "type": "huggingface",
            "repo": MODEL_REPO,
            "filename": MODEL_FILE,
            "cached_weights_path": str(Path(model_path).resolve()),
        }

    return YOLO(model_path), model_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data/iurs_npd/test")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / "data/processed_npds/test/_annotations.coco.json",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional local .pt checkpoint. If omitted, uses the pretrained model from anpr.py.",
    )
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--device",
        default="cpu",
        help="CPU by default to avoid GPU VRAM contention; use 0 for GPU 0.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test image limit.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "benchmark_evaluation/iurs_npd",
    )
    args = parser.parse_args()

    for required_path in (args.images, args.annotations):
        if not required_path.exists():
            raise FileNotFoundError(f"Required path not found: {required_path}")
    if not args.images.is_dir():
        raise NotADirectoryError(f"Images path is not a directory: {args.images}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1")

    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    image_records = {image["id"]: image for image in coco["images"]}
    gt_by_name = {}
    for annotation in coco.get("annotations", []):
        image_record = image_records.get(annotation["image_id"])
        if image_record is None:
            continue
        x, y, width, height = annotation["bbox"]
        box = [x, y, x + width, y + height]
        file_name = image_record["file_name"]
        gt_by_name.setdefault(file_name, []).append(box)
        # Allow annotation filenames with a directory prefix while images are
        # stored directly in the --images directory.
        basename = Path(file_name).name
        if basename != file_name:
            gt_by_name.setdefault(basename, []).append(box)

    image_paths = sorted(
        path
        for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise RuntimeError(f"No supported image files found in: {args.images}")

    model, model_source = load_model(args.weights)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output_dir = args.output_root / f"run_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)

    thresholds = (0.25, 0.50, 0.75)
    totals = {threshold: {"tp": 0, "fp": 0, "fn": 0} for threshold in thresholds}
    rows = []

    for index, image_path in enumerate(image_paths, start=1):
        result = model.predict(
            source=str(image_path),
            conf=args.confidence,
            iou=args.nms_iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
            max_det=100,  # Match detect_plates() in anpr.py.
        )[0]

        predictions = []
        if result.boxes is not None and len(result.boxes) > 0:
            predictions = result.boxes.xyxy.cpu().tolist()

        ground_truth = gt_by_name.get(image_path.name, [])
        row = {
            "image": image_path.name,
            "predictions": len(predictions),
            "ground_truth": len(ground_truth),
        }

        for threshold in thresholds:
            tp, fp, fn = greedy_matches(predictions, ground_truth, threshold)
            totals[threshold]["tp"] += tp
            totals[threshold]["fp"] += fp
            totals[threshold]["fn"] += fn
            row[f"tp_iou_{threshold}"] = tp
            row[f"fp_iou_{threshold}"] = fp
            row[f"fn_iou_{threshold}"] = fn

        rows.append(row)
        if index % 100 == 0 or index == len(image_paths):
            print(f"Processed {index}/{len(image_paths)} images")

    csv_path = output_dir / "per_image_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics = {}
    for threshold, values in totals.items():
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[str(threshold)] = {
            "iou_threshold": threshold,
            **values,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    metadata = {
        "dataset": "IURS_NPD",
        "split": "test",
        "images_evaluated": len(image_paths),
        "images_directory": str(args.images.resolve()),
        "annotations": str(args.annotations.resolve()),
        "model": model_source,
        "confidence_threshold": args.confidence,
        "nms_iou": args.nms_iou,
        "image_size": args.imgsz,
        "max_detections_per_image": 100,
        "device": args.device,
        "protocol": (
            "Custom project protocol: aggregate precision/recall/F1 at IoU "
            "0.25, 0.50, 0.75; greedy one-to-one matching per image. "
            "Not asserted as dataset-owner official protocol."
        ),
        "metrics": metrics,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Results saved to: {output_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
