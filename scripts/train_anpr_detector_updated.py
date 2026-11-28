"""
Train a YOLO11n number-plate detector on the prepared NPDS YOLO dataset.

Expected dataset:
  data/npds_yolo/dataset.yaml
  data/npds_yolo/images/{train,valid,test}
  data/npds_yolo/labels/{train,valid,test}

Expected output (unless a different run name is selected):
  runs/anpr/npds_yolo11n_scratch/weights/best.pt

This script does not modify the source IURS_NPD dataset or the prepared dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import torch
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "Missing training dependency. Activate your traffic-surveillance environment "
        "and install the project's Ultralytics/PyTorch dependencies first."
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "npds_yolo" / "dataset.yaml"
DEFAULT_PROJECT = ROOT / "runs" / "anpr"
DEFAULT_NAME = "npds_yolo11n_scratch"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO11n from scratch on the NPDS number-plate dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Path to dataset.yaml")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT,
                        help="Training output directory")
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help="Run folder name under --project")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default=None,
                        help="0 for first GPU, or 'cpu'. Default: GPU 0 if CUDA is available, else CPU.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the most recent checkpoint in this run folder.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_yaml = args.data.resolve()
    project_dir = args.project.resolve()
    run_dir = project_dir / args.name

    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    # Check that the dataset's split directories and image/label directories exist.
    dataset_root = data_yaml.parent
    required_dirs = [
        dataset_root / "images" / "train",
        dataset_root / "images" / "valid",
        dataset_root / "images" / "test",
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "valid",
        dataset_root / "labels" / "test",
    ]
    missing = [str(p) for p in required_dirs if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "The prepared YOLO dataset is missing required directories:\n  "
            + "\n  ".join(missing)
            + "\nCheck the dataset conversion and dataset.yaml paths."
        )

    # Avoid accidentally overwriting an earlier training run.
    if run_dir.exists() and not args.resume:
        raise FileExistsError(
            f"Training output already exists: {run_dir}\n"
            "Choose a new --name for a fresh run, or use --resume to continue "
            "from an existing checkpoint."
        )

    if args.resume:
        candidates = [
            run_dir / "weights" / "last.pt",
            run_dir / "weights" / "best.pt",
        ]
        checkpoint = next((p for p in candidates if p.is_file()), None)
        if checkpoint is None:
            raise FileNotFoundError(
                f"--resume was requested, but no last.pt or best.pt was found in {run_dir / 'weights'}"
            )
        model = YOLO(str(checkpoint))
        print(f"Resuming from checkpoint: {checkpoint}")
    else:
        # YOLO11n architecture initialized from scratch; no pretrained weights.
        model = YOLO("yolo11n.yaml")

    if args.device is not None:
        device = args.device
    else:
        device = 0 if torch.cuda.is_available() else "cpu"

    use_amp = torch.cuda.is_available() and str(device).lower() != "cpu"

    print("=" * 72)
    print("NPDS number-plate detector training")
    print(f"Project root : {ROOT}")
    print(f"Dataset YAML : {data_yaml}")
    print(f"Output run  : {run_dir}")
    print(f"Device      : {device}")
    print(f"CUDA avail. : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU         : {torch.cuda.get_device_name(0)}")
    print(f"Epochs      : {args.epochs}")
    print(f"Image size  : {args.imgsz}")
    print(f"Batch       : {args.batch}")
    print("=" * 72)

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        project=str(project_dir),
        name=args.name,
        exist_ok=args.resume,
        resume=args.resume,
        device=device,
        amp=use_amp,
        seed=42,
        deterministic=True,
        pretrained=False,
        plots=True,
        save=True,
        save_period=-1,
        cache=False,
        close_mosaic=10,
        verbose=True,
    )

    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"

    print("\nTraining command finished.")
    print(f"Best checkpoint: {best_weights} (exists: {best_weights.is_file()})")
    print(f"Last checkpoint: {last_weights} (exists: {last_weights.is_file()})")
    if not best_weights.is_file():
        print(
            "WARNING: best.pt was not found. Check the training log for an error "
            "or verify the actual Ultralytics output directory.",
            file=sys.stderr,
        )
    else:
        print("\nNext step:")
        print("  python scripts/evaluate_iurs_npd.py")


if __name__ == "__main__":
    main()
