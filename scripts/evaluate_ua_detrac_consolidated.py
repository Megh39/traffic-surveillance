#!/usr/bin/env python
"""Sequential, output-isolated UA-DETRAC tracking + detection evaluation.

The existing tracking evaluator is run first in a separate process. Then the
existing detection evaluation logic is executed with a CPU-only detector and
its report is written directly into this run's unique directory. Dataset
images and annotations are read only.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/ua_detrac"
IMAGE_ROOT = DATA_ROOT / "DETRAC-Images/DETRAC-Images"
ANNOTATION_ROOTS = {
    "train": DATA_ROOT / "DETRAC-Train-Annotations-XML/DETRAC-Train-Annotations-XML",
    "test": DATA_ROOT / "DETRAC-Test-Annotations-XML/DETRAC-Test-Annotations-XML",
}


def make_run_dir() -> Path:
    base = ROOT / "benchmark_evaluation" / "ua_detrac"
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = base / f"run_{stamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(exist_ok=False)
    return path


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def annotated_frames(frames, annotated_ids):
    for frame in frames:
        if frame.frame_id in annotated_ids:
            yield frame


def run_detection_evaluation(run_dir: Path, split: str, limit: int | None,
                             confidence: float, nms_iou: float,
                             cpu_config_path: Path) -> dict:
    # Import only after repository root is available on sys.path.
    # Direct script execution places scripts/ on sys.path; explicitly add
    # the repository root so the top-level evaluation package is importable.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from dataclasses import asdict
    from evaluation.detection.annotations import load_detrac_annotations
    from evaluation.detection.evaluator import evaluate_sequence
    from src.tvs.ingestion.image_sequence import ImageSequenceSource
    from src.tvs.perception.detector import DetectorConfig, VehicleDetector

    annotation_root = ANNOTATION_ROOTS[split]
    annotation_paths = sorted(annotation_root.glob("*.xml"))
    if not annotation_paths:
        raise FileNotFoundError(f"No annotations found: {annotation_root}")
    sequence_names = [p.stem for p in annotation_paths]
    if limit is not None:
        sequence_names = sequence_names[:limit]

    camera_path = ROOT / "config/camera_mvi20011.yaml"
    camera_config = yaml.safe_load(camera_path.read_text(encoding="utf-8"))
    base_config = DetectorConfig.from_yaml(cpu_config_path, ROOT)
    detector_config = replace(
        base_config,
        confidence_threshold=confidence,
        iou_threshold=nms_iou,
    )
    if detector_config.device != "cpu":
        raise RuntimeError("Safety check failed: UA-DETRAC detector must be CPU-only.")
    detector = VehicleDetector(detector_config)

    reports = []
    totals = {
        "frames_processed": 0,
        "total_detections": 0,
        "inference_failures": 0,
        "discarded_non_vehicle_count": 0,
        "clipped_box_count": 0,
        "degenerate_box_count": 0,
    }
    count_by_iou = {
        threshold: {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
        for threshold in (0.5, 0.7)
    }

    for index, sequence in enumerate(sequence_names, 1):
        image_dir = IMAGE_ROOT / sequence
        annotation_path = annotation_root / f"{sequence}.xml"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing image sequence: {image_dir}")

        annotations = load_detrac_annotations(annotation_path)
        source = ImageSequenceSource(
            source_dir=image_dir,
            fps=camera_config["fps"],
            max_skip_ratio=camera_config["ingestion"]["max_skip_ratio"],
        )
        print(f"[Detection {index}/{len(sequence_names)}] {sequence}")
        result = evaluate_sequence(
            frames=annotated_frames(source.frames(), annotations.frames),
            detector=detector,
            annotations=annotations,
            iou_thresholds=(0.5, 0.7),
            warmup_frames=1,
        )

        reports.append({
            "sequence": sequence,
            "frames_processed": result.frames_processed,
            "total_detections": result.total_detections,
            "ground_truth_detections": annotations.retained_annotations,
            "metrics_by_iou": {
                str(t): asdict(m) for t, m in result.metrics_by_iou.items()
            },
            "inference_latency_p50_ms": result.inference_latency_p50_ms,
            "inference_latency_p95_ms": result.inference_latency_p95_ms,
            "inference_failures": result.inference_failures,
        })
        totals["frames_processed"] += result.frames_processed
        totals["total_detections"] += result.total_detections
        totals["inference_failures"] += result.inference_failures
        totals["discarded_non_vehicle_count"] += result.discarded_non_vehicle_count
        totals["clipped_box_count"] += result.clipped_box_count
        totals["degenerate_box_count"] += result.degenerate_box_count
        for t, m in result.metrics_by_iou.items():
            count_by_iou[t]["true_positives"] += m.true_positive_count
            count_by_iou[t]["false_positives"] += m.false_positive_count
            count_by_iou[t]["false_negatives"] += m.false_negative_count

    aggregate_metrics = {}
    for t, counts in count_by_iou.items():
        tp, fp, fn = counts["true_positives"], counts["false_positives"], counts["false_negatives"]
        aggregate_metrics[str(t)] = {
            **counts,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
        }

    report = {
        "dataset": "UA-DETRAC",
        "split": split,
        "sequences_evaluated": len(reports),
        "model": detector_config.weights_path.name,
        "device": "cpu",
        "confidence_threshold": confidence,
        "nms_iou_threshold": nms_iou,
        "matching_iou_thresholds": [0.5, 0.7],
        "image_size": detector.effective_image_size,
        "totals": totals,
        "aggregate_metrics": aggregate_metrics,
        "sequence_reports": reports,
        "protocol_note": (
            "This is the repository's diagnostic fixed-confidence precision/recall "
            "evaluation, not a claimed official UA-DETRAC AP/PR benchmark score."
        ),
    }
    out = run_dir / "detection" / f"detection_{split}_report.json"
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"report": str(out), "sequences": len(reports), "metrics": aggregate_metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "train"), default="test",
                        help="Default test only; train is excluded unless explicitly requested.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--matching-iou", type=float, default=0.5)
    parser.add_argument("--skip-tracking", action="store_true",
                        help="Run detection only in an existing run directory.")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="Existing run directory; requires --skip-tracking.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if not 0 <= args.confidence <= 1 or not 0 <= args.nms_iou <= 1:
        parser.error("Confidence and NMS IoU must be in [0, 1].")
    if not 0 < args.matching_iou <= 1:
        parser.error("Matching IoU must be in (0, 1].")

    if args.run_dir is not None and not args.skip_tracking:
        parser.error("--run-dir can only be used with --skip-tracking")
    if args.skip_tracking:
        if args.run_dir is None or not args.run_dir.is_dir():
            parser.error("--skip-tracking requires an existing --run-dir")
        run_dir = args.run_dir.resolve()
        if (run_dir / "detection").exists():
            parser.error("Detection output already exists; refusing to overwrite it.")
        tracking_dir = run_dir / "tracking"
        if not tracking_dir.is_dir():
            parser.error("Existing run directory has no tracking output.")
    else:
        run_dir = make_run_dir()
        tracking_dir = run_dir / "tracking"
        tracking_dir.mkdir(exist_ok=False)

    # Force CPU in a fresh run-local config. The original config is never modified.
    original_detector_config = ROOT / "config/detector.yaml"
    config = yaml.safe_load(original_detector_config.read_text(encoding="utf-8"))
    config.setdefault("model", {})["device"] = "cpu"
    config["model"]["half"] = False
    cpu_config_path = run_dir / ("detector_cpu_detection_retry.yaml" if args.skip_tracking else "detector_cpu.yaml")
    if cpu_config_path.exists():
        raise FileExistsError(f"Refusing to overwrite config: {cpu_config_path}")
    cpu_config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    tracker_command = [
        sys.executable, "-m", "scripts.evaluate_tracker_dataset",
        "--split", args.split,
        "--output-dir", str(tracking_dir),
        "--camera-config", str((ROOT / "config/camera_mvi20011.yaml").resolve()),
        "--detector-config", str(cpu_config_path.resolve()),
        "--tracker-config", str((ROOT / "config/tracker.yaml").resolve()),
        "--matching-iou", str(args.matching_iou),
        "--no-resume",
    ]
    if args.limit is not None:
        tracker_command += ["--limit", str(args.limit)]
    if args.confidence is not None:
        tracker_command += ["--confidence", str(args.confidence)]
    if args.nms_iou is not None:
        tracker_command += ["--nms-iou", str(args.nms_iou)]

    print("UA-DETRAC order: tracking first, then detection.")
    print("CPU-only execution is enforced to avoid CUDA VRAM exhaustion.")
    print(f"Unique output directory: {run_dir}")
    tracking_started = datetime.now(timezone.utc).isoformat()
    if args.skip_tracking:
        tracker_return_code = 0
        print("Skipping tracking; using the existing completed tracking output.")
    else:
        tracker_result = subprocess.run(tracker_command, cwd=ROOT, check=False)
        tracker_return_code = tracker_result.returncode

    # The tracking subprocess has exited, releasing its model and process memory.
    gc.collect()
    detection_started = datetime.now(timezone.utc).isoformat()
    detection_result = None
    detection_error = None
    try:
        detection_result = run_detection_evaluation(
            run_dir, args.split, args.limit, args.confidence, args.nms_iou,
            cpu_config_path,
        )
    except Exception as exc:
        detection_error = f"{type(exc).__name__}: {exc}"
        print(f"Detection evaluation failed; tracking output is retained: {detection_error}")

    metadata = {
        "dataset": "UA-DETRAC",
        "split": args.split,
        "device_policy": "CPU enforced",
        "tracker_command": tracker_command,
        "tracker_return_code": tracker_return_code,
        "tracking_skipped": args.skip_tracking,
        "tracking_started_utc": tracking_started,
        "detection_started_utc": detection_started,
        "detection_result": detection_result,
        "detection_error": detection_error,
        "git_revision": git_revision(),
        "detector_config_sha256": hashlib.sha256(
            original_detector_config.read_bytes()
        ).hexdigest(),
        "run_directory": str(run_dir),
    }
    metadata_path = (
        run_dir / f"detection_retry_metadata_{uuid.uuid4().hex[:8]}.json"
        if args.skip_tracking else run_dir / "run_metadata.json"
    )
    if metadata_path.exists():
        raise FileExistsError(f"Refusing to overwrite metadata: {metadata_path}")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return 0 if tracker_return_code == 0 and detection_error is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
