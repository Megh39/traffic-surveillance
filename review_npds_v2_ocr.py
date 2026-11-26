#!/usr/bin/env python3
"""
Create a manual-review pack for NPDS-v2 PaddleOCR predictions.

This does NOT calculate OCR accuracy. NPDS-v2 COCO annotations contain plate
boxes but no plate-text transcriptions. The script crops each detected plate
from its source image and creates a CSV in which a reviewer can enter the
verified plate text and whether the prediction is correct.

Example:
python review_npds_v2_ocr.py `
  --ocr-csv evaluation/npds_v2_overnight/plate_ocr_results.csv `
  --images-dir data/iurs_npd/test `
  --output-dir evaluation/npds_v2_overnight/ocr_manual_review
"""

import argparse
import csv
import re
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps


REQUIRED_COLUMNS = {
    "file_name", "detection_index", "x1", "y1", "x2", "y2",
    "ocr_text", "ocr_confidence", "detector_confidence"
}


def safe_name(value):
    value = Path(str(value)).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr-csv", required=True, help="plate_ocr_results.csv")
    parser.add_argument("--images-dir", required=True, help="NPDS-v2 test image directory")
    parser.add_argument("--output-dir", default="evaluation/npds_v2_overnight/ocr_manual_review")
    parser.add_argument("--padding", type=float, default=0.12,
                        help="Crop padding as a fraction of plate width/height")
    args = parser.parse_args()

    csv_path = Path(args.ocr_csv)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.is_file():
        raise FileNotFoundError(f"OCR CSV not found: {csv_path}")
    if not images_dir.is_dir():
        raise NotADirectoryError(f"Images directory not found: {images_dir}")

    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"OCR CSV is missing required columns: {sorted(missing)}")

    # Put the least confident and empty predictions first for efficient review.
    df["ocr_text"] = df["ocr_text"].fillna("").astype(str)
    df["ocr_confidence"] = pd.to_numeric(df["ocr_confidence"], errors="coerce").fillna(0)
    df["detector_confidence"] = pd.to_numeric(
        df["detector_confidence"], errors="coerce"
    ).fillna(0)
    df = df.sort_values(
        ["ocr_text", "ocr_confidence", "detector_confidence"],
        ascending=[True, True, True],
        kind="stable"
    )

    review_rows = []
    missing_images = 0
    crop_failures = 0

    for review_id, row in enumerate(df.itertuples(index=False), start=1):
        filename = str(getattr(row, "file_name"))
        image_path = images_dir / filename

        if not image_path.is_file():
            # Also support datasets where images are nested in subdirectories.
            matches = list(images_dir.rglob(Path(filename).name))
            if not matches:
                missing_images += 1
                continue
            image_path = matches[0]

        crop_name = (
            f"{review_id:04d}_{safe_name(filename)}"
            f"_det{int(getattr(row, 'detection_index'))}.jpg"
        )
        crop_path = crops_dir / crop_name

        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                width, height = image.size

                x1 = float(getattr(row, "x1"))
                y1 = float(getattr(row, "y1"))
                x2 = float(getattr(row, "x2"))
                y2 = float(getattr(row, "y2"))

                box_w = max(1.0, x2 - x1)
                box_h = max(1.0, y2 - y1)
                pad_x = box_w * args.padding
                pad_y = box_h * args.padding

                left = max(0, int(x1 - pad_x))
                top = max(0, int(y1 - pad_y))
                right = min(width, int(x2 + pad_x))
                bottom = min(height, int(y2 + pad_y))

                if right <= left or bottom <= top:
                    raise ValueError("Invalid crop coordinates")

                image.crop((left, top, right, bottom)).save(crop_path, quality=95)
        except Exception as exc:
            crop_failures += 1
            crop_name = ""
            crop_error = str(exc)
        else:
            crop_error = ""

        review_rows.append({
            "review_id": review_id,
            "file_name": filename,
            "detection_index": int(getattr(row, "detection_index")),
            "crop_file": f"crops/{crop_name}" if crop_name else "",
            "predicted_text": getattr(row, "ocr_text"),
            "ocr_confidence": float(getattr(row, "ocr_confidence")),
            "detector_confidence": float(getattr(row, "detector_confidence")),
            "verified_text": "",
            "prediction_correct": "",
            "review_notes": crop_error,
        })

    review_csv = output_dir / "ocr_manual_review.csv"
    columns = [
        "review_id", "file_name", "detection_index", "crop_file",
        "predicted_text", "ocr_confidence", "detector_confidence",
        "verified_text", "prediction_correct", "review_notes"
    ]
    pd.DataFrame(review_rows, columns=columns).to_csv(review_csv, index=False)

    print(f"Rows in OCR input CSV: {len(df)}")
    print(f"Review rows created: {len(review_rows)}")
    print(f"Missing source images: {missing_images}")
    print(f"Crop failures: {crop_failures}")
    print(f"Review CSV: {review_csv.resolve()}")
    print(f"Plate crops: {crops_dir.resolve()}")
    print("Fill verified_text and prediction_correct manually.")
    print("Do not treat OCR confidence as OCR accuracy.")


if __name__ == "__main__":
    main()
