from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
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

DETECTOR_CONFIG = ROOT / "config" / "detector.yaml"
TRACKER_CONFIG = ROOT / "config" / "tracker.yaml"

PLATE_MODEL_REPO = "Koushim/yolov8-license-plate-detection"
PLATE_MODEL_FILE = "best.pt"
PLATE_CONFIDENCE = 0.40
PLATE_IMAGE_SIZE = 640
PLATE_NMS_IOU = 0.50


@dataclass
class PlateDetection:
    # Bounding box format: (x, y, width, height)
    bbox: tuple[float, float, float, float]
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run YOLO11n vehicle detection + ByteTrack, pretrained YOLOv8n "
            "plate detection, and PaddleOCR. Duplicate aliases are finalized retrospectively for ANPR reporting."
        )
    )
    parser.add_argument("video", type=Path, help="Input video path")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "anpr_yolo_deduplicated",
        help="Directory for annotated video and CSV results",
    )
    parser.add_argument("--ocr-every", type=int, default=1,
                        help="Run OCR on every Nth frame (default: every frame)")
    parser.add_argument("--min-ocr-confidence", type=float, default=0.25,
                        help="Minimum OCR confidence to record a recognized string")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "0"), default=None,
                        help="Vehicle detector device override; otherwise use config")
    parser.add_argument(
        "--plate-device", choices=("cpu", "0", "cuda"), default="cpu",
        help="Plate detector device. CPU default avoids competing with vehicle YOLO for 4 GB VRAM.",
    )
    parser.add_argument("--plate-confidence", type=float, default=PLATE_CONFIDENCE,
                        help="Plate detector confidence threshold (validation-selected default: 0.40)")
    parser.add_argument("--imgsz", type=int, default=PLATE_IMAGE_SIZE,
                        help="Plate detector inference image size")
    return parser.parse_args()


def load_plate_detector(device: str):
    try:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies. Install with: pip install ultralytics huggingface_hub"
        ) from exc

    print(f"Loading plate detector: {PLATE_MODEL_REPO}/{PLATE_MODEL_FILE}")
    weights_path = hf_hub_download(
        repo_id=PLATE_MODEL_REPO,
        filename=PLATE_MODEL_FILE,
    )
    model = YOLO(weights_path)
    return model, device


def detect_plates(
    model: Any,
    image: np.ndarray,
    device: str,
    confidence: float,
    imgsz: int,
) -> list[PlateDetection]:
    result = model.predict(
        source=image,
        imgsz=imgsz,
        conf=confidence,
        iou=PLATE_NMS_IOU,
        device=device,
        verbose=False,
        max_det=100,
    )[0]

    detections: list[PlateDetection] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()

    image_height, image_width = image.shape[:2]
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = [float(value) for value in box]
        x1 = max(0.0, min(float(image_width), x1))
        y1 = max(0.0, min(float(image_height), y1))
        x2 = max(0.0, min(float(image_width), x2))
        y2 = max(0.0, min(float(image_height), y2))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(
            PlateDetection(
                bbox=(x1, y1, x2 - x1, y2 - y1),
                score=float(score),
            )
        )
    return detections


def create_ocr():
    """Initialize PaddleOCR on CPU and disable the known PaddleX oneDNN default."""
    os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError(
            "PaddleOCR is not installed in this environment."
        ) from exc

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
        engine = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=False,
            show_log=False,
        )
        return engine, "v2"


def clean_plate_text(value: str) -> str:
    return "".join(
        char for char in value.upper()
        if ("A" <= char <= "Z") or ("0" <= char <= "9")
    )


def parse_paddle_v2(result: Any) -> list[tuple[str, float]]:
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


def parse_paddle_v3(result: Any) -> list[tuple[str, float]]:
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


def recognize(engine: Any, api_version: str, crop: np.ndarray) -> tuple[str, float]:
    if crop.size == 0:
        return "", 0.0

    if api_version == "v3":
        readings = parse_paddle_v3(engine.predict(input=crop))
    else:
        readings = parse_paddle_v2(engine.ocr(crop, cls=False))

    if not readings:
        return "", 0.0

    text = clean_plate_text("".join(item[0] for item in readings))
    confidence = float(np.mean([item[1] for item in readings]))
    return text, confidence


def intersection_over_plate(plate_box, vehicle_box) -> float:
    px, py, pw, ph = plate_box
    vx, vy, vw, vh = vehicle_box
    left, top = max(px, vx), max(py, vy)
    right, bottom = min(px + pw, vx + vw), min(py + ph, vy + vh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    return intersection / max(1.0, pw * ph)


def vehicle_box_iou(first_box, second_box) -> float:
    """IoU for vehicle boxes in the project's (x, y, width, height) format."""
    ax, ay, aw, ah = first_box
    bx, by, bw, bh = second_box
    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def resolve_track_alias(track_id: int, aliases: dict[int, int]) -> int:
    """Return the persistent canonical ID for a track, compressing the alias path."""
    aliases.setdefault(track_id, track_id)
    root = track_id
    while aliases[root] != root:
        root = aliases[root]
    while aliases[track_id] != track_id:
        next_id = aliases[track_id]
        aliases[track_id] = root
        track_id = next_id
    return root


def update_duplicate_track_aliases(
    observations,
    aliases: dict[int, int],
    iou_threshold: float = 0.80,
) -> None:
    """Merge simultaneous, near-identical vehicle tracks for ANPR reporting only.

    The original tracker and renderer IDs are not modified. An alias is created
    only when two published vehicle boxes in the same frame have very high IoU.
    """
    tracked = [
        observation for observation in observations
        if observation.published_track_id is not None
    ]
    for observation in tracked:
        resolve_track_alias(observation.published_track_id, aliases)

    for index, first in enumerate(tracked):
        first_id = first.published_track_id
        for second in tracked[index + 1:]:
            second_id = second.published_track_id
            if first_id == second_id:
                continue
            if vehicle_box_iou(first.bbox, second.bbox) < iou_threshold:
                continue
            first_root = resolve_track_alias(first_id, aliases)
            second_root = resolve_track_alias(second_id, aliases)
            if first_root != second_root:
                # Keep the earlier/smaller published ID as the stable canonical ID.
                canonical = min(first_root, second_root)
                duplicate = max(first_root, second_root)
                aliases[duplicate] = canonical


def associate_track(plate_box, observations, aliases) -> tuple[int | None, int | None]:
    best_original_id = None
    best_overlap = 0.0
    for observation in observations:
        original_id = observation.published_track_id
        if original_id is None:
            continue
        overlap = intersection_over_plate(plate_box, observation.bbox)
        if overlap > best_overlap:
            best_overlap = overlap
            best_original_id = original_id
    if best_overlap < 0.50 or best_original_id is None:
        return None, None
    return resolve_track_alias(best_original_id, aliases), best_original_id


def draw_plate(image, bbox, text, confidence, track_id, detector_score):
    x, y, width, height = bbox
    x1, y1 = int(round(x)), int(round(y))
    x2, y2 = int(round(x + width)), int(round(y + height))
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 2)
    track_label = f"Track {track_id}" if track_id is not None else "Untracked"
    plate_label = text if text else "Unreadable"
    label = f"{track_label} | {plate_label} | OCR {confidence:.2f} | Det {detector_score:.2f}"
    cv2.putText(
        image, label, (x1, max(18, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 220, 255), 2, cv2.LINE_AA,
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
    if not 0.0 < args.plate_confidence < 1.0:
        raise ValueError("--plate-confidence must be between 0 and 1")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / f"{video_path.stem}_anpr_yolo.mp4"
    frame_csv = output_dir / f"{video_path.stem}_anpr_frames.csv"
    summary_csv = output_dir / f"{video_path.stem}_track_plate_summary.csv"

    detector_config = DetectorConfig.from_yaml(DETECTOR_CONFIG, ROOT)
    if args.device is not None:
        from dataclasses import replace
        detector_config = replace(detector_config, device=args.device)
        detector_config.validate()

    print("Initializing existing YOLO11n vehicle detector and ByteTrack...")
    vehicle_detector = VehicleDetector(detector_config)
    tracker = Tracker(TrackerConfig.from_yaml(TRACKER_CONFIG))
    renderer = TrackRenderer(trail_length=30, box_thickness=2, trail_thickness=2)

    print(f"Initializing pretrained plate detector on {args.plate_device}...")
    plate_model, plate_device = load_plate_detector(args.plate_device)

    print("Initializing PaddleOCR on CPU...")
    ocr_engine, ocr_api = create_ocr()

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

    track_votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    track_aliases: dict[int, int] = {}
    frame_index = 0
    plate_count = 0
    accepted_ocr = 0
    unassociated = 0
    started = time.perf_counter()

    try:
        with frame_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
            fields = [
                "frame_id", "elapsed_seconds", "track_id", "original_track_id", "plate_text",
                "ocr_confidence", "detector_confidence", "x", "y", "width", "height",
            ]
            writer_csv = csv.DictWriter(csv_file, fieldnames=fields)
            writer_csv.writeheader()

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

                # Preserve the existing vehicle detector, ByteTrack and published IDs.
                vehicle_detections = vehicle_detector.detect(frame)
                observations = tracker.update(vehicle_detections, frame)
                # Consolidate only obvious same-frame duplicate boxes for ANPR output.
                # ByteTrack IDs and the renderer's diagnostic labels remain untouched.
                update_duplicate_track_aliases(observations, track_aliases)
                annotated = renderer.render(frame, observations)

                plate_detections = detect_plates(
                    plate_model, image, plate_device,
                    args.plate_confidence, args.imgsz,
                )
                plate_count += len(plate_detections)

                for detection in plate_detections:
                    x, y, box_width, box_height = detection.bbox
                    x1 = max(0, int(round(x)))
                    y1 = max(0, int(round(y)))
                    x2 = min(width, int(round(x + box_width)))
                    y2 = min(height, int(round(y + box_height)))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    track_id, original_track_id = associate_track(
                        detection.bbox, observations, track_aliases
                    )
                    if track_id is None:
                        unassociated += 1

                    crop = image[y1:y2, x1:x2]
                    plate_text = ""
                    ocr_confidence = 0.0
                    should_run_ocr = ((frame_index - 1) % args.ocr_every == 0)

                    if should_run_ocr:
                        plate_text, ocr_confidence = recognize(ocr_engine, ocr_api, crop)
                        if plate_text and ocr_confidence >= args.min_ocr_confidence:
                            accepted_ocr += 1
                            if track_id is not None:
                                track_votes[track_id][plate_text] += ocr_confidence

                        writer_csv.writerow({
                            "frame_id": frame_index,
                            "elapsed_seconds": round(elapsed, 3),
                            "track_id": track_id if track_id is not None else "",
                            "original_track_id": (
                                original_track_id if original_track_id is not None else ""
                            ),
                            "plate_text": (
                                plate_text if ocr_confidence >= args.min_ocr_confidence else ""
                            ),
                            "ocr_confidence": round(ocr_confidence, 4),
                            "detector_confidence": round(detection.score, 4),
                            "x": round(x, 2), "y": round(y, 2),
                            "width": round(box_width, 2), "height": round(box_height, 2),
                        })

                    draw_plate(
                        annotated, detection.bbox,
                        plate_text if ocr_confidence >= args.min_ocr_confidence else "",
                        ocr_confidence, track_id, detection.score,
                    )

                writer.write(annotated)

                if frame_index % 50 == 0:
                    elapsed_run = time.perf_counter() - started
                    print(
                        f"Frames: {frame_index} | plates: {plate_count} | "
                        f"accepted OCR: {accepted_ocr} | unassociated plates: {unassociated} | "
                        f"processing FPS: {frame_index / max(elapsed_run, 1e-6):.2f}"
                    )
    finally:
        capture.release()
        writer.release()

    elapsed_run = time.perf_counter() - started
    print("\nANPR processing completed.")
    print(f"Frames processed          : {frame_index}")
    print(f"Plate detections          : {plate_count}")
    print(f"Accepted OCR readings     : {accepted_ocr}")
    print(f"Unassociated plate boxes  : {unassociated}")
    print(f"Vehicles with plate votes : {len(track_votes)}")
    print(f"Elapsed seconds           : {elapsed_run:.2f}")
    print(f"Annotated video           : {output_video}")
    print(f"Frame-level CSV           : {frame_csv}")

    # Finalize aliases only after the entire video has been processed. This is
    # important because a duplicate may become obvious several frames after it
    # first appears. Rewrite every frame row through the final alias map, then
    # rebuild the summary from those rewritten rows.
    remapped_rows = []
    final_votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    final_members: dict[int, set[int]] = defaultdict(set)

    with frame_csv.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            original_value = row.get("original_track_id", "")
            if original_value:
                original_id = int(original_value)
                canonical_id = resolve_track_alias(original_id, track_aliases)
                row["track_id"] = str(canonical_id)
                final_members[canonical_id].add(original_id)

                text_value = row.get("plate_text", "").strip()
                try:
                    confidence_value = float(row.get("ocr_confidence") or 0.0)
                except (TypeError, ValueError):
                    confidence_value = 0.0
                if text_value and confidence_value >= args.min_ocr_confidence:
                    final_votes[canonical_id][text_value] += confidence_value
            remapped_rows.append(row)

    if remapped_rows:
        with frame_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
            fields = list(remapped_rows[0].keys())
            writer_csv = csv.DictWriter(csv_file, fieldnames=fields)
            writer_csv.writeheader()
            writer_csv.writerows(remapped_rows)

    with summary_csv.open("w", newline="", encoding="utf-8-sig") as file:
        summary_writer = csv.writer(file)
        summary_writer.writerow([
            "track_id", "merged_from_track_ids", "best_plate_text",
            "vote_weight", "accepted_readings", "distinct_ocr_strings",
        ])
        for track_id, votes in sorted(final_votes.items()):
            best_text, weight = max(votes.items(), key=lambda item: item[1])
            merged_ids = sorted(final_members[track_id] | {track_id})
            accepted_count = sum(
                1 for row in remapped_rows
                if row.get("track_id") == str(track_id)
                and row.get("plate_text", "").strip()
            )
            summary_writer.writerow([
                track_id, ";".join(str(value) for value in merged_ids),
                best_text, round(weight, 4), accepted_count, len(votes),
            ])
    print(f"Track summary CSV         : {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
