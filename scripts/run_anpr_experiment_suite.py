from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tvs.anpr.localizer_v6c import PlateLocalizerV6C
from tvs.anpr.localizer_v6d import PlateLocalizerV6D
from tvs.anpr.localizer_v6e import PlateLocalizerV6E
from tvs.anpr.localizer_v6f import PlateLocalizerV6F
from tvs.anpr.localizer_v6h import PlateLocalizerV6H

IMAGE_DIR = ROOT / "data" / "iurs_npd" / "valid"
ANNOTATIONS = ROOT / "data" / "processed_npds" / "valid" / "_annotations.coco.json"
DEFAULT_OUTPUT = ROOT / "evaluation" / "anpr_experiment_suite"
THRESHOLDS = (0.25, 0.50, 0.75)


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_count(gt, pred, threshold):
    graph = [[j for j, p in enumerate(pred) if iou(g, p) >= threshold] for g in gt]
    assigned = {}

    def augment(i, seen):
        for j in graph[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in range(len(gt)):
        augment(i, set())
    return len(assigned)


def load_data():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Missing validation images: {IMAGE_DIR}")
    if not ANNOTATIONS.is_file():
        raise FileNotFoundError(f"Missing prepared COCO annotations: {ANNOTATIONS}")
    data = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    gt = {int(im["id"]): [] for im in data["images"]}
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        gt[int(ann["image_id"])].append((float(x), float(y), float(w), float(h)))
    return sorted(data["images"], key=lambda x: int(x["id"])), gt


def run_experiment(name, cls, images, gt):
    localizer = cls()
    totals = {t: [0, 0, 0] for t in THRESHOLDS}
    predictions_total = 0
    unreadable = 0
    rows = []
    started = time.perf_counter()

    for index, meta in enumerate(images, 1):
        image = cv2.imread(str(IMAGE_DIR / meta["file_name"]))
        if image is None:
            unreadable += 1
            continue
        truth = gt[int(meta["id"])]
        candidates = localizer.localize(image)
        boxes = [tuple(float(v) for v in c.bbox) for c in candidates]
        predictions_total += len(boxes)
        row = {
            "experiment": name, "image_id": meta["id"],
            "file_name": meta["file_name"], "ground_truth": len(truth),
            "predictions": len(boxes),
        }
        for t in THRESHOLDS:
            tp = match_count(truth, boxes, t)
            fp, fn = len(boxes) - tp, len(truth) - tp
            totals[t][0] += tp
            totals[t][1] += fp
            totals[t][2] += fn
            key = str(t).replace(".", "_")
            row[f"tp_{key}"], row[f"fp_{key}"], row[f"fn_{key}"] = tp, fp, fn
        rows.append(row)
        if index % 200 == 0 or index == len(images):
            print(f"  {name}: {index}/{len(images)} images", flush=True)

    result = {
        "experiment": name, "status": "completed",
        "images_processed": len(rows), "unreadable_images": unreadable,
        "predictions": predictions_total,
        "duration_seconds": round(time.perf_counter() - started, 2),
    }
    for t in THRESHOLDS:
        tp, fp, fn = totals[t]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        key = str(t).replace(".", "_")
        result.update({
            f"tp_iou_{key}": tp, f"fp_iou_{key}": fp, f"fn_iou_{key}": fn,
            f"precision_iou_{key}": precision,
            f"recall_iou_{key}": recall, f"f1_iou_{key}": f1,
        })
    return result, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=None,
                        help="Run a quick smoke test on the first N validation images.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be >= 1")

    images, gt = load_data()
    if args.max_images:
        images = images[:args.max_images]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    experiments = [
        ("V6-C", PlateLocalizerV6C),
        ("V6-D", PlateLocalizerV6D),
        ("V6-E", PlateLocalizerV6E),
        ("V6-F (baseline)", PlateLocalizerV6F),
        ("V6-H", PlateLocalizerV6H),
    ]
    results, all_rows = [], []
    print(f"NPDS-v2 validation images: {len(images)}")
    print("Each experiment runs independently; failures do not stop the batch.")

    for name, cls in experiments:
        print(f"\n[{name}] starting", flush=True)
        try:
            result, rows = run_experiment(name, cls, images, gt)
            results.append(result)
            all_rows.extend(rows)
            print(f"[{name}] complete; F1@0.50={result['f1_iou_0_5']:.4f}")
        except Exception as exc:
            results.append({
                "experiment": name, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            print(f"[{name}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()

    (output / "experiment_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    summary_fields = sorted({k for r in results for k in r if k != "traceback"})
    with (output / "experiment_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows({k: v for k, v in r.items() if k != "traceback"} for r in results)

    if all_rows:
        with (output / "per_image_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)

    completed = [r for r in results if r["status"] == "completed"]
    completed.sort(key=lambda r: r["f1_iou_0_5"], reverse=True)
    print("\nFINAL RANKING — F1 @ IoU 0.50")
    print(f"{'Experiment':<22} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Predictions':>12} {'Seconds':>9}")
    for r in completed:
        print(f"{r['experiment']:<22} {r['precision_iou_0_5']:>10.4f} "
              f"{r['recall_iou_0_5']:>10.4f} {r['f1_iou_0_5']:>10.4f} "
              f"{r['predictions']:>12} {r['duration_seconds']:>9.2f}")
    print(f"\nCompleted: {len(completed)}; failed: {len(results) - len(completed)}")
    print(f"Reports: {output}")
    if completed:
        print(f"Best in this run: {completed[0]['experiment']}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
