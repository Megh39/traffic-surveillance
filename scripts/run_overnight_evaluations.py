#!/usr/bin/env python
"""Run the three consolidated evaluations sequentially: VeRi, UA-DETRAC, FANVID."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    ("VeRi", ROOT / "scripts/evaluate_veri_consolidated.py"),
    ("UA-DETRAC", ROOT / "scripts/evaluate_ua_detrac_consolidated.py"),
    ("FANVID", ROOT / "scripts/evaluate_fanvid_consolidated.py"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ua-limit", type=int, default=None,
                        help="Optional smoke-test limit for UA-DETRAC sequences.")
    parser.add_argument("--ua-split", choices=("test", "train"), default="test")
    parser.add_argument("--skip-veri", action="store_true")
    parser.add_argument("--skip-ua-detrac", action="store_true")
    parser.add_argument("--skip-fanvid", action="store_true")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    log_dir = ROOT / "benchmark_evaluation" / "overnight" / f"run_{run_id}"
    log_dir.mkdir(parents=True, exist_ok=False)

    commands = []
    for name, script in SCRIPTS:
        if name == "VeRi" and args.skip_veri:
            continue
        if name == "UA-DETRAC" and args.skip_ua_detrac:
            continue
        if name == "FANVID" and args.skip_fanvid:
            continue
        command = [sys.executable, str(script)]
        if name == "UA-DETRAC":
            command += ["--split", args.ua_split]
            if args.ua_limit is not None:
                command += ["--limit", str(args.ua_limit)]
        commands.append((name, command))

    records = []
    for index, (name, command) in enumerate(commands, 1):
        log_path = log_dir / f"{index:02d}_{name.lower().replace('-', '_')}.log"
        print(f"\n[{index}/{len(commands)}] Starting {name}")
        print(" ".join(command))
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            return_code = process.wait()
        records.append({
            "name": name,
            "command": command,
            "return_code": return_code,
            "log": str(log_path),
        })
        print(f"{name} finished with exit code {return_code}.")
        # Deliberately continue after a dataset failure so later datasets run.
    summary = {
        "order": ["VeRi", "UA-DETRAC", "FANVID"],
        "records": records,
        "overall_status": "completed" if all(r["return_code"] == 0 for r in records) else "completed_with_failures",
        "log_directory": str(log_dir),
    }
    (log_dir / "overnight_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0 if summary["overall_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
