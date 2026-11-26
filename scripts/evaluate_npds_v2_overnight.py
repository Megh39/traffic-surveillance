from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HF_REPO = "Koushim/yolov8-license-plate-detection"
HF_FILENAME = "best.pt"
IOU_THRESHOLDS = (0.25, 0.50, 0.75)


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def maximum_matching(gt_boxes, pred_boxes, threshold):
    adjacency = [
        [j for j, pred in enumerate(pred_boxes) if iou(gt, pred) >= threshold]
        for gt in gt_boxes
    ]
    pred_to_gt = {}

    def assign(gt_idx, visited):
        for pred_idx in adjacency[gt_idx]:
            if pred_idx in visited:
                continue
            visited.add(pred_idx)
            if pred_idx not in pred_to_gt or assign(pred_to_gt[pred_idx], visited):
                pred_to_gt[pred_idx] = gt_idx
                return True
        return False

    for gt_idx in range(len(gt_boxes)):
        assign(gt_idx, set())
    return len(pred_to_gt)


def load_ocr():
    # Work around the PaddlePaddle 3.x CPU oneDNN/PIR conversion issue seen in this project.
    os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
    from paddleocr import PaddleOCR

    try:
        return (
            PaddleOCR(
                lang="en",
                device="cpu",
                enable_mkldnn=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            ),
            "v3",
        )
    except (TypeError, ValueError):
        return (
            PaddleOCR(use_angle_cls=False, lang="en", use_gpu=False, show_log=False),
            "v2",
        )


def parse_ocr_v2(result):
    found = []

    def visit(node):
        if isinstance(node, (list, tuple)):
            if (
                len(node) == 2
                and isinstance(node[1], (list, tuple))
                and len(node[1]) >= 2
                and isinstance(node[1][0], str)
            ):
                try:
                    found.append((node[1][0], float(node[1][1])))
                    return
                except (TypeError, ValueError):
                    pass
            for child in node:
                visit(child)

    if result:
        visit(result)
    return found


def parse_ocr_v3(result):
    found = []
    if not isinstance(result, (list, tuple)):
        return found
    for item in result:
        payload = None
        if isinstance(item, dict):
            payload = item
        elif hasattr(item, "json"):
            try:
                payload = item.json
                if callable(payload):
                    payload = payload()
                if isinstance(payload, str):
                    payload = json.loads(payload)
                if isinstance(payload, dict):
                    payload = payload.get("res", payload)
            except Exception:
                payload = None
        if isinstance(payload, dict):
            for text, score in zip(
                payload.get("rec_texts", []), payload.get("rec_scores", [])
            ):
                try:
                    found.append((str(text), float(score)))
                except (TypeError, ValueError):
                    pass
    return found


def recognize(ocr, version, crop):
    if crop.size == 0:
        return "", 0.0
    readings = (
        parse_ocr_v3(ocr.predict(input=crop))
        if version == "v3"
        else parse_ocr_v2(ocr.ocr(crop, cls=False))
    )
    text = "".join(
        ch
        for item, _ in readings
        for ch in item.upper()
        if ch.isascii() and ch.isalnum()
    )
    score = float(np.mean([score for _, score in readings])) if readings else 0.0
    return text, score


def main():
    parser = argparse.ArgumentParser(
        description="Full NPDS-v2 held-out test evaluation: YOLOv8n localization + PaddleOCR inference."
    )
    parser.add_argument(
        "--dataset-root",
        default="data/iurs_npd/test",
        help="NPDS-v2 test image directory",
    )
    parser.add_argument(
        "--annotations",
        default="data/processed_npds/test/_annotations.coco.json",
        help="COCO annotations JSON",
    )
    parser.add_argument(
        "--output-dir", default="evaluation/npds_v2_overnight", help="Output directory"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu recommended for GTX 1650 4GB; alternatively 0",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.40)
    parser.add_argument(
        "--ocr-every",
        type=int,
        default=1,
        help="OCR every Nth detected plate; default 1 = all",
    )
    parser.add_argument("--max-images", type=int, default=0, help="0 = full test split")
    args = parser.parse_args()

    root = Path.cwd()
    image_dir = (root / args.dataset_root).resolve()
    annotation_file = (root / args.annotations).resolve()
    output_dir = (root / args.output_dir).resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not annotation_file.is_file():
        raise FileNotFoundError(f"COCO annotation file not found: {annotation_file}")
    if args.ocr_every < 1:
        raise ValueError("--ocr-every must be at least 1")

    with annotation_file.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    images = coco["images"]
    gt_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        gt_by_image[ann["image_id"]].append(xywh_to_xyxy(ann["bbox"]))
    if args.max_images:
        images = images[: args.max_images]

    try:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies: pip install ultralytics huggingface_hub paddleocr"
        ) from exc

    print(f"Loading {HF_REPO}/{HF_FILENAME}", flush=True)
    weights = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)
    detector = YOLO(weights)
    print("Initializing PaddleOCR on CPU...", flush=True)
    ocr, ocr_version = load_ocr()
    print(
        f"Images: {len(images)} | device={args.device} | confidence={args.confidence:.2f} | OCR API={ocr_version}",
        flush=True,
    )

    totals = {t: {"tp": 0, "pred": 0, "gt": 0} for t in IOU_THRESHOLDS}
    image_rows, detection_rows, failures = [], [], []
    detector_seconds = ocr_seconds = 0.0
    processed = unreadable = ocr_calls = 0
    for pos, meta in enumerate(images, 1):
        path = image_dir / Path(meta["file_name"])
        image = cv2.imread(str(path))
        if image is None:
            unreadable += 1
            failures.append(
                {
                    "image_id": meta["id"],
                    "file_name": meta["file_name"],
                    "stage": "read",
                    "error": "cv2.imread returned None",
                }
            )
            continue
        gt_boxes = gt_by_image[meta["id"]]
        start = time.perf_counter()
        try:
            result = detector.predict(
                source=image,
                imgsz=args.imgsz,
                conf=0.05,
                iou=0.50,
                device=args.device,
                verbose=False,
                max_det=300,
            )[0]
            detector_seconds += time.perf_counter() - start
        except Exception as exc:
            failures.append(
                {
                    "image_id": meta["id"],
                    "file_name": meta["file_name"],
                    "stage": "detection",
                    "error": repr(exc),
                }
            )
            continue
        boxes, scores = [], []
        if result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xyxy.cpu().numpy().astype(float).tolist()
            scores = result.boxes.conf.cpu().numpy().astype(float).tolist()
        selected = [(b, s) for b, s in zip(boxes, scores) if s >= args.confidence]
        pred_xyxy = [b for b, _ in selected]
        for threshold in IOU_THRESHOLDS:
            tp = maximum_matching(gt_boxes, pred_xyxy, threshold)
            totals[threshold]["tp"] += tp
            totals[threshold]["pred"] += len(pred_xyxy)
            totals[threshold]["gt"] += len(gt_boxes)

        ocr_success = 0
        for det_idx, (box, score) in enumerate(selected):
            x1, y1, x2, y2 = box
            h, w = image.shape[:2]
            left, top = max(0, int(x1)), max(0, int(y1))
            right, bottom = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
            crop = image[top:bottom, left:right]
            text, ocr_score = "", 0.0
            ocr_status = "skipped"
            if det_idx % args.ocr_every == 0 and crop.size:
                start = time.perf_counter()
                try:
                    text, ocr_score = recognize(ocr, ocr_version, crop)
                    ocr_seconds += time.perf_counter() - start
                    ocr_calls += 1
                    ocr_status = "ok" if text else "empty"
                    if text:
                        ocr_success += 1
                except Exception as exc:
                    ocr_status = "failed"
                    failures.append(
                        {
                            "image_id": meta["id"],
                            "file_name": meta["file_name"],
                            "stage": "ocr",
                            "detection_index": det_idx,
                            "error": repr(exc),
                        }
                    )
            detection_rows.append(
                {
                    "image_id": meta["id"],
                    "file_name": meta["file_name"],
                    "detection_index": det_idx,
                    "x1": round(left, 2),
                    "y1": round(top, 2),
                    "x2": round(right, 2),
                    "y2": round(bottom, 2),
                    "detector_confidence": round(float(score), 6),
                    "ocr_text": text,
                    "ocr_confidence": round(ocr_score, 6),
                    "ocr_status": ocr_status,
                }
            )
        processed += 1
        image_rows.append(
            {
                "image_id": meta["id"],
                "file_name": meta["file_name"],
                "ground_truth_plates": len(gt_boxes),
                "predicted_plates": len(selected),
                "ocr_nonempty": ocr_success,
            }
        )
        if pos % 25 == 0 or pos == len(images):
            print(
                f"[{pos}/{len(images)}] processed={processed}, detections={len(detection_rows)}, OCR nonempty={sum(r['ocr_text'] != '' for r in detection_rows)}, failures={len(failures)}",
                flush=True,
            )

    if processed == 0:
        raise RuntimeError("No images were successfully processed.")
    metrics = []
    for threshold, values in totals.items():
        tp, pred, gt = values["tp"], values["pred"], values["gt"]
        fp, fn = pred - tp, gt - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        metrics.append(
            {
                "iou_threshold": threshold,
                "images_processed": processed,
                "ground_truth": gt,
                "predictions": pred,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(name, rows):
        if not rows:
            return
        with (output_dir / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("localization_metrics.csv", metrics)
    write_csv("per_image_results.csv", image_rows)
    write_csv("plate_ocr_results.csv", detection_rows)
    write_csv("failures.csv", failures)
    report = {
        "dataset": "NPDS-v2",
        "split": "test",
        "model_repo": HF_REPO,
        "model_file": HF_FILENAME,
        "device": args.device,
        "imgsz": args.imgsz,
        "confidence_threshold": args.confidence,
        "ocr_engine": "PaddleOCR",
        "ocr_api": ocr_version,
        "ocr_every": args.ocr_every,
        "images_in_split_or_limit": len(images),
        "images_processed": processed,
        "unreadable_images": unreadable,
        "failed_operations": len(failures),
        "detections_after_confidence_filter": len(detection_rows),
        "ocr_calls": ocr_calls,
        "nonempty_ocr_results": sum(bool(r["ocr_text"]) for r in detection_rows),
        "detector_seconds": round(detector_seconds, 3),
        "ocr_seconds": round(ocr_seconds, 3),
        "metrics": metrics,
        "ocr_accuracy_note": "NPDS-v2 COCO bounding-box annotations do not provide plate transcription ground truth in this evaluation. OCR outputs are predictions only; OCR accuracy/CER/WER are not measured.",
        "data_provenance_note": "The pretrained model card does not provide a sufficiently detailed training-data breakdown to rule out overlap with NPDS-v2.",
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nLOCALIZATION METRICS", flush=True)
    for row in metrics:
        print(
            f"IoU {row['iou_threshold']:.2f}: P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} TP={row['tp']} FP={row['fp']} FN={row['fn']}",
            flush=True,
        )
    print(f"\nSaved reports to: {output_dir}", flush=True)
    print(
        "OCR accuracy is NOT measured because transcription ground truth is not available in these annotations.",
        flush=True,
    )


if __name__ == "__main__":
    main()
