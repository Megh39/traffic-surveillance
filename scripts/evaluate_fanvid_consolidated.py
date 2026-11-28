#!/usr/bin/env python
"""Run FANVID video processing + ground-truth comparison once per video.

The existing ground-truth evaluator already collects the ordinary processing
statistics and plate predictions, so this invokes that superset rather than
processing every video twice. Results are redirected to a unique new directory.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def make_run_dir() -> Path:
    base = ROOT / "benchmark_evaluation" / "fanvid"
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--detector-config", type=Path, default=ROOT / "config/detector.yaml")
    parser.add_argument("--allow-api-gpu", action="store_true",
                        help="Allow evaluation if config is not CPU. Not recommended for 4GB VRAM.")
    args = parser.parse_args()

    if not args.detector_config.is_file():
        raise FileNotFoundError(f"Detector config not found: {args.detector_config}")
    detector_config = yaml.safe_load(args.detector_config.read_text(encoding="utf-8"))
    configured_device = str(detector_config.get("model", {}).get("device", "auto")).lower()
    if configured_device != "cpu" and not args.allow_api_gpu:
        raise RuntimeError(
            f"FANVID API detector config device is '{configured_device}', not 'cpu'. "
            "For VRAM-safe overnight evaluation set model.device: cpu in config/detector.yaml "
            "and restart the local API before running this script. "
            "Use --allow-api-gpu only if you explicitly accept OOM risk."
        )

    run_dir = make_run_dir()
    # Import the existing comprehensive evaluator, then redirect its output globals.
    sys.path.insert(0, str(ROOT))
    from scripts import evaluate_fanvid_groundtruth as evaluator

    evaluator.RESULTS_DIR = run_dir
    evaluator.API_URL = args.api_url.rstrip("/")
    started = datetime.now(timezone.utc).isoformat()
    status = "completed"
    error = None
    try:
        evaluator.main()
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"
        print(f"FANVID evaluation failed: {error}")
        raise
    finally:
        metadata = {
            "dataset": "FANVID",
            "pipeline": "Video processing + clip-level target plate exact-text comparison",
            "device_configured": configured_device,
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "error": error,
            "git_revision": git_revision(),
            "detector_config_sha256": __import__("hashlib").sha256(
                args.detector_config.read_bytes()
            ).hexdigest(),
            "output_directory": str(run_dir),
            "evaluation_caveat": (
                "Ground-truth metric is clip-level exact text presence in any OCR track; "
                "it is not spatially associated per-frame/per-vehicle OCR accuracy."
            ),
        }
        (run_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
