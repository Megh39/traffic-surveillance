#!/usr/bin/env python
"""Safe, output-isolated VeRi cross-camera ReID evaluation wrapper.

Uses the repository's existing evaluation implementation without modifying it.
The existing evaluator explicitly describes this as an all-annotated-images
cross-camera protocol, not necessarily the official VeRi-776 protocol.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def new_run_dir(dataset: str) -> Path:
    base = ROOT / "benchmark_evaluation" / dataset
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = base / f"run_{stamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=False, exist_ok=False)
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
    parser.add_argument("--xml", type=Path, default=ROOT / "data/VeRi/test_label.xml")
    parser.add_argument("--image-root", type=Path, default=ROOT / "data/VeRi/image_test")
    parser.add_argument(
        "--model", type=Path,
        default=ROOT / "models/reid/osnet_ain_x1_0_vehicle_reid.onnx"
    )
    parser.add_argument("--batch-size", type=int, default=1,
                        help="CPU embedding batch size; default 1 to keep RAM use low.")
    parser.add_argument("--query-batch-size", type=int, default=16,
                        help="Similarity query chunk size; default 16 to limit RAM.")
    parser.add_argument("--intra-threads", type=int, default=2)
    parser.add_argument("--inter-threads", type=int, default=1)
    args = parser.parse_args()

    for p in (args.xml, args.image_root, args.model):
        if not p.exists():
            raise FileNotFoundError(f"Required VeRi path does not exist: {p}")
    if args.batch_size < 1 or args.query_batch_size < 1:
        parser.error("Batch sizes must be positive.")

    run_dir = new_run_dir("veri")
    report_path = run_dir / "veri_cross_camera_report.json"
    embeddings_path = run_dir / "veri_embeddings.npz"

    # The source evaluator configures ONNX Runtime with CPUExecutionProvider.
    command = [
        sys.executable, "-m", "scripts.evaluate_veri_cross_camera",
        "--xml", str(args.xml.resolve()),
        "--image-root", str(args.image_root.resolve()),
        "--model", str(args.model.resolve()),
        "--batch-size", str(args.batch_size),
        "--query-batch-size", str(args.query_batch_size),
        "--intra-threads", str(args.intra_threads),
        "--inter-threads", str(args.inter_threads),
        "--output", str(report_path),
        "--embeddings", str(embeddings_path),
    ]
    print("VeRi evaluation runs on CPU (ONNX Runtime CPUExecutionProvider).")
    print(f"Unique output directory: {run_dir}")
    completed = subprocess.run(command, cwd=ROOT, check=False)

    metadata = {
        "dataset": "VeRi",
        "protocol": "Existing custom all-annotated-images cross-camera protocol",
        "official_protocol_claim": False,
        "command": command,
        "git_revision": git_revision(),
        "started_utc": run_dir.name,
        "return_code": completed.returncode,
        "output_directory": str(run_dir),
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
