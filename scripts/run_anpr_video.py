from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from src.tvs.events.frame import Frame
from src.tvs.perception.detector import DetectorConfig, VehicleDetector
from src.tvs.perception.renderer import TrackRenderer
from src.tvs.perception.tracker import Tracker, TrackerConfig
from tvs.anpr.localizer_v6f import PlateLocalizerV6F


DETECTOR_CONFIG = ROOT / "config" / "detector.yaml"
TRACKER_CONFIG = ROOT / "config" / "tracker.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the existing YOLO11n vehicle detector and ByteTrack, "
            "V6-F plate localization, and PaddleOCR on a video."
        )
    )
    parser.add_argument("video", type=Path, help="Input video path")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "anpr",
        help="Directory for annotated video and CSV results",
    )
    parser.add_argument(
        "--ocr-every", type=int, default=1,
        help="Run OCR on every Nth frame (default: every frame)",
    )
    parser.add_argument(
        "--min-ocr-confidence", type=float, default=0.25,
        help="Minimum OCR confidence to record a recognized string",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "0"), default=None,
        help="Override detector device from config",
    )
    return parser.parse_args()


def create_ocr():
    """Create PaddleOCR with compatibility for its 2.x and 3.x APIs.

    PaddlePaddle 3.3.x has a known CPU oneDNN/PIR conversion failure for
    some PaddleX text-detection models. Disable the PaddleX oneDNN default
    before importing/initializing PaddleOCR; CPU inference remains enabled.
    """
    # Must be set before PaddleX builds any inference pipelines.
    os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"

    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError(
            "PaddleOCR is not installed. Install PaddlePaddle and PaddleOCR "
            "in the project environment; see the setup instructions."
        ) from exc

    # PaddleOCR 3.x constructor. OCR is kept on CPU to avoid competing with
    # YOLO for the GTX 1650's 4 GB of VRAM.
    try:
        engine = PaddleOCR(
            lang="en",
            device="cpu",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        return engine, "v3"
    except (TypeError, ValueError):
        # PaddleOCR 2.x constructor.
        engine = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=False,
            show_log=False,
        )
        return engine, "v2"


def clean_plate_text(value: str) -> str:
    """Keep only ASCII letters and digits; do not guess ambiguous characters."""
    return "".join(
        character for character in value.upper()
        if ("A" <= character <= "Z") or ("0" <= character <= "9")
    )


def _parse_paddle_v2(result: Any) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    if not result:
        return found

    def visit(node: Any) -> None:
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

    visit(result)
    return found


def _parse_paddle_v3(result: Any) -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    if result is None:
        return found

    if isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, dict):
                texts = item.get("rec_texts", [])
                scores = item.get("rec_scores", [])
                for text, score in zip(texts, scores):
                    try:
                        found.append((str(text), float(score)))
                    except (TypeError, ValueError):
                        continue
            elif hasattr(item, "json"):
                try:
                    payload = item.json
                    if callable(payload):
                        payload = payload()
                    if isinstance(payload, str):
                        import json
                        payload = json.loads(payload)
                    if isinstance(payload, dict):
                        data = payload.get("res", payload)
                        texts = data.get("rec_texts", [])
                        scores = data.get("rec_scores", [])
                        for text, score in zip(texts, scores):
                            found.append((str(text), float(score)))
                except (TypeError, ValueError, AttributeError):
                    continue
    return found


def recognize(ocr_engine: Any, api_version: str, crop: np.ndarray) -> tuple[str, float]:
    if crop.size == 0:
        return "", 0.0

    if api_version == "v3":
        result = ocr_engine.predict(input=crop)
        readings = _parse_paddle_v3(result)
    else:
        result = ocr_engine.ocr(crop, cls=False)
        readings = _parse_paddle_v2(result)

    if not readings:
        return "", 0.0

    # A plate crop should ideally contain one text line. If OCR returns
    # multiple fragments, join them in reading order and average confidence.
    text = clean_plate_text("".join(item[0] for item in readings))
    confidence = float(np.mean([item[1] for item in readings]))
    return text, confidence


def intersection_over_plate(
    plate_box: tuple[float, float, float, float],
    vehicle_box: tuple[float, float, float, float],
) -> float:
    px, py, pw, ph = plate_box
    vx, vy, vw, vh = vehicle_box
    left = max(px, vx)
    top = max(py, vy)
    right = min(px + pw, vx + vw)
    bottom = min(py + ph, vy + vh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    plate_area = max(1.0, pw * ph)
    return intersection / plate_area


def associate_track(plate_box, observations) -> int | None:
    best_track_id = None
    best_overlap = 0.0
    for observation in observations:
        track_id = observation.published_track_id
        if track_id is None:
            continue
        overlap = intersection_over_plate(plate_box, observation.bbox)
        if overlap > best_overlap:
            best_overlap = overlap
            best_track_id = track_id
    return best_track_id if best_overlap >= 0.50 else None


def draw_plate(
    image: np.ndarray,
    bbox: tuple[float, float, float, float],
    text: str,
    confidence: float,
    track_id: int | None,
) -> None:
    x, y, width, height = bbox
    x1, y1 = int(round(x)), int(round(y))
    x2, y2 = int(round(x + width)), int(round(y + height))
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 2)
    track_label = f"Track {track_id}" if track_id is not None else "Untracked"
    plate_label = text if text else "Unreadable"
    label = f"{track_label} | {plate_label} | {confidence:.2f}"
    cv2.putText(
        image, label, (x1, max(18, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 2, cv2.LINE_AA,
    )


def main() -> int:
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if args.ocr_every < 1:
        raise ValueError("--ocr-every must be at least 1")
    if not 0.0 <= args.min_ocr_confidence <= 1.0:
        raise ValueError("--min-ocr-confidence must be between 0 and 1")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / f"{video_path.stem}_anpr.mp4"
    output_csv = output_dir / f"{video_path.stem}_anpr_results.csv"

    detector_config = DetectorConfig.from_yaml(DETECTOR_CONFIG, ROOT)
    if args.device is not None:
        from dataclasses import replace
        detector_config = replace(detector_config, device=args.device)
        detector_config.validate()

    print("Initializing vehicle detector and tracker...")
    detector = VehicleDetector(detector_config)
    tracker = Tracker(TrackerConfig.from_yaml(TRACKER_CONFIG))
    renderer = TrackRenderer(trail_length=30, box_thickness=2, trail_thickness=2)

    print("Initializing PaddleOCR on CPU...")
    ocr_engine, ocr_api = create_ocr()
    localizer = PlateLocalizerV6F()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Could not read video dimensions")

    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    csv_rows: list[dict[str, Any]] = []
    # Weighted votes allow a track's plate text to stabilize across frames.
    track_votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    frame_index = 0
    plate_candidates_total = 0
    recognized_total = 0
    started = time.perf_counter()

    try:
        with output_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
            fieldnames = [
                "frame_id", "elapsed_seconds", "track_id", "plate_text",
                "ocr_confidence", "x", "y", "width", "height",
            ]
            csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            csv_writer.writeheader()

            while True:
                ok, image = capture.read()
                if not ok:
                    break

                frame_index += 1
                elapsed = (frame_index - 1) / fps
                frame = Frame(
                    frame_id=frame_index,
                    elapsed_seconds=elapsed,
                    image=image,
                    source_path=video_path,
                    fps_effective=fps,
                )

                detections = detector.detect(frame)
                observations = tracker.update(detections, frame)
                annotated = renderer.render(frame, observations)

                plate_candidates = localizer.localize(image)
                plate_candidates_total += len(plate_candidates)

                for candidate_index, candidate in enumerate(plate_candidates):
                    x, y, box_width, box_height = candidate.bbox
                    x1 = max(0, int(round(x)))
                    y1 = max(0, int(round(y)))
                    x2 = min(width, int(round(x + box_width)))
                    y2 = min(height, int(round(y + box_height)))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    track_id = associate_track(candidate.bbox, observations)
                    plate_crop = image[y1:y2, x1:x2]
                    plate_text = ""
                    ocr_confidence = 0.0

                    should_run_ocr = ((frame_index - 1) % args.ocr_every == 0)
                    if should_run_ocr:
                        plate_text, ocr_confidence = recognize(
                            ocr_engine, ocr_api, plate_crop
                        )
                        if ocr_confidence >= args.min_ocr_confidence and plate_text:
                            recognized_total += 1
                            if track_id is not None:
                                track_votes[track_id][plate_text] += ocr_confidence

                    draw_plate(
                        annotated,
                        candidate.bbox,
                        plate_text if ocr_confidence >= args.min_ocr_confidence else "",
                        ocr_confidence,
                        track_id,
                    )

                    if should_run_ocr:
                        row = {
                            "frame_id": frame_index,
                            "elapsed_seconds": round(elapsed, 3),
                            "track_id": track_id if track_id is not None else "",
                            "plate_text": plate_text if ocr_confidence >= args.min_ocr_confidence else "",
                            "ocr_confidence": round(ocr_confidence, 4),
                            "x": round(float(x), 2),
                            "y": round(float(y), 2),
                            "width": round(float(box_width), 2),
                            "height": round(float(box_height), 2),
                        }
                        csv_writer.writerow(row)
                        csv_rows.append(row)

                writer.write(annotated)

                if frame_index % 50 == 0:
                    elapsed_run = time.perf_counter() - started
                    print(
                        f"Frames: {frame_index} | plate candidates: "
                        f"{plate_candidates_total} | accepted OCR readings: "
                        f"{recognized_total} | processing FPS: "
                        f"{frame_index / max(elapsed_run, 1e-6):.2f}"
                    )

    finally:
        capture.release()
        writer.release()

    elapsed_run = time.perf_counter() - started
    print("\nANPR processing completed.")
    print(f"Frames processed       : {frame_index}")
    print(f"Plate candidates       : {plate_candidates_total}")
    print(f"Accepted OCR readings  : {recognized_total}")
    print(f"Unique tracked vehicles: {len(track_votes)}")
    print(f"Elapsed seconds        : {elapsed_run:.2f}")
    print(f"Output video           : {output_video}")
    print(f"Frame-level CSV        : {output_csv}")

    if track_votes:
        summary_path = output_dir / f"{video_path.stem}_track_plate_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
            summary_writer = csv.writer(file)
            summary_writer.writerow(["track_id", "best_plate_text", "vote_weight"])
            for track_id, votes in sorted(track_votes.items()):
                best_text, weight = max(votes.items(), key=lambda item: item[1])
                summary_writer.writerow([track_id, best_text, round(weight, 4)])
        print(f"Track plate summary    : {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
