from __future__ import annotations

import os
from dataclasses import dataclass
from threading import Lock
from typing import Any

import torch
import cv2
import numpy as np

PLATE_MODEL_REPO = "Koushim/yolov8-license-plate-detection"
PLATE_MODEL_FILE = "best.pt"
PLATE_NMS_IOU = 0.50
_anpr_runtime: tuple[Any, str, Any, str] | None = None
_anpr_runtime_lock = Lock()


@dataclass(frozen=True, slots=True)
class PlateDetection:
    # Bounding box format: (x, y, width, height)
    bbox: tuple[float, float, float, float]
    score: float


def load_plate_detector(device: str):
    try:
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies. Install with: pip install ultralytics huggingface_hub"
        ) from exc
    print(f"Loading plate detector: {PLATE_MODEL_REPO}/{PLATE_MODEL_FILE}")
    weights_path = hf_hub_download(repo_id=PLATE_MODEL_REPO, filename=PLATE_MODEL_FILE)
    model = YOLO(weights_path)
    return (model, device)


def detect_plates(
    model: Any, image: np.ndarray, device: str, confidence: float, imgsz: int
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
            PlateDetection(bbox=(x1, y1, x2 - x1, y2 - y1), score=float(score))
        )
    return detections


def create_ocr():
    """Initialize PaddleOCR on CPU with oneDNN disabled."""
    # Set these before importing Paddle/PaddleOCR.
    os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"
    os.environ["FLAGS_use_mkldnn"] = "0"

    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError("PaddleOCR is not installed in this environment.") from exc

    # PaddleOCR 3.x API
    if callable(getattr(PaddleOCR, "predict", None)):
        engine = PaddleOCR(
            lang="en",
            device="cpu",
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        return engine, "v3"

    # PaddleOCR 2.x API
    engine = PaddleOCR(
        use_angle_cls=False,
        lang="en",
        use_gpu=False,
        use_mkldnn=False,
        show_log=False,
    )
    return engine, "v2"


def get_cached_anpr_runtime(plate_device: str) -> tuple[Any, str, Any, str]:
    """Load detector and OCR once per process; sessions keep per-track state."""
    global _anpr_runtime
    with _anpr_runtime_lock:
        if _anpr_runtime is None:
            plate_model, resolved_device = load_plate_detector(plate_device)
            ocr_engine, ocr_api = create_ocr()
            _anpr_runtime = (plate_model, resolved_device, ocr_engine, ocr_api)
        return _anpr_runtime


def clean_plate_text(value: str) -> str:
    return "".join(
        (char for char in value.upper() if "A" <= char <= "Z" or "0" <= char <= "9")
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
                and (len(node[1]) >= 2)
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
        return ("", 0.0)
    if api_version == "v3":
        readings = parse_paddle_v3(engine.predict(input=crop))
    else:
        readings = parse_paddle_v2(engine.ocr(crop, cls=False))
    if not readings:
        return ("", 0.0)
    text = clean_plate_text("".join((item[0] for item in readings)))
    confidence = float(np.mean([item[1] for item in readings]))
    return (text, confidence)


def intersection_over_plate(plate_box, vehicle_box) -> float:
    px, py, pw, ph = plate_box
    vx, vy, vw, vh = vehicle_box
    left, top = (max(px, vx), max(py, vy))
    right, bottom = (min(px + pw, vx + vw), min(py + ph, vy + vh))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    return intersection / max(1.0, pw * ph)


def draw_plate(image, bbox, text, confidence, track_id, detector_score):
    x, y, width, height = bbox
    x1, y1 = (int(round(x)), int(round(y)))
    x2, y2 = (int(round(x + width)), int(round(y + height)))
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 255), 2)
    track_label = f"Track {track_id}" if track_id is not None else "Untracked"
    plate_label = text if text else "Unreadable"
    label = f"{track_label} | {plate_label} | OCR {confidence:.2f} | Det {detector_score:.2f}"
    cv2.putText(
        image,
        label,
        (x1, max(18, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )


class ANPRProcessor:
    """Pretrained plate localization + PaddleOCR runtime for the video pipeline.

    Vehicle detector, ByteTrack and published IDs remain unchanged. This class
    only associates plate boxes with already-published vehicle observations.
    """

    def __init__(
        self,
        plate_device: str = "cpu",
        plate_confidence: float = 0.40,
        image_size: int = 640,
        detection_every: int = 2,
        ocr_every: int = 3,
        min_ocr_confidence: float = 0.25,
    ):
        if not 0.0 < plate_confidence < 1.0:
            raise ValueError("plate_confidence must be between 0 and 1")
        if image_size < 160:
            raise ValueError("image_size must be at least 160")
        if ocr_every < 1:
            raise ValueError("ocr_every must be at least 1")
        if detection_every < 1:
            raise ValueError("detection_every must be at least 1")
        if not 0.0 <= min_ocr_confidence <= 1.0:
            raise ValueError("min_ocr_confidence must be between 0 and 1")

        self.plate_confidence = plate_confidence
        self.image_size = image_size
        self.detection_every = detection_every
        self.ocr_every = ocr_every
        self.min_ocr_confidence = min_ocr_confidence
        (
            self.plate_model,
            self.plate_device,
            self.ocr_engine,
            self.ocr_api,
        ) = get_cached_anpr_runtime(plate_device)
        self.last_text_by_track: dict[int, tuple[str, float]] = {}

    @classmethod
    def from_environment(cls) -> "ANPRProcessor | None":
        enabled = os.getenv("TVS_ANPR_ENABLED", "1").strip().lower()
        if enabled in {"0", "false", "no", "off"}:
            print("ANPR is disabled by TVS_ANPR_ENABLED.")
            return None
        return cls(
            plate_device=os.getenv("TVS_ANPR_PLATE_DEVICE", "cpu"),
            plate_confidence=float(os.getenv("TVS_ANPR_PLATE_CONFIDENCE", "0.40")),
            image_size=int(os.getenv("TVS_ANPR_IMAGE_SIZE", "640")),
            detection_every=int(os.getenv("TVS_ANPR_DETECTION_EVERY", "2")),
            ocr_every=int(os.getenv("TVS_ANPR_OCR_EVERY", "3")),
            min_ocr_confidence=float(os.getenv("TVS_ANPR_MIN_OCR_CONFIDENCE", "0.25")),
        )

    @staticmethod
    def _associate(plate_box, observations) -> int | None:
        px, py, pw, ph = plate_box
        if pw <= 0 or ph <= 0:
            return None
        plate_cx = px + pw / 2.0
        plate_cy = py + ph / 2.0
        best_track_id = None
        best_score = 0.0

        for observation in observations:
            track_id = observation.published_track_id
            if track_id is None:
                continue
            vx, vy, vw, vh = observation.bbox
            if vw <= 0 or vh <= 0:
                continue

            rel_x = (plate_cx - vx) / vw
            rel_y = (plate_cy - vy) / vh
            if not (0.05 <= rel_x <= 0.95 and 0.35 <= rel_y <= 1.05):
                continue

            overlap = intersection_over_plate(plate_box, observation.bbox)
            if overlap < 0.80:
                continue

            center_penalty = abs(rel_x - 0.5) + abs(rel_y - 0.78)
            score = overlap - 0.10 * center_penalty
            if score > best_score:
                best_score = score
                best_track_id = int(track_id)

        return best_track_id

    def process(self, frame, observations):
        """Return database rows, drawing records and per-frame counters."""
        if (frame.frame_id - 1) % self.detection_every != 0:
            return (
                [],
                [],
                {
                    "plate_detections": 0,
                    "accepted_ocr_readings": 0,
                    "associated_plate_detections": 0,
                },
            )
        detections = detect_plates(
            self.plate_model,
            frame.image,
            self.plate_device,
            self.plate_confidence,
            self.image_size,
        )
        sampled_frame_index = (frame.frame_id - 1) // self.detection_every
        perform_ocr = (sampled_frame_index % self.ocr_every) == 0
        rows = []
        drawings = []
        accepted = 0
        associated = 0
        image_height, image_width = frame.image.shape[:2]

        for detection in detections:
            x, y, box_width, box_height = detection.bbox
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(image_width, int(round(x + box_width)))
            y2 = min(image_height, int(round(y + box_height)))
            if x2 <= x1 or y2 <= y1:
                continue

            track_id = self._associate(detection.bbox, observations)
            if track_id is not None:
                associated += 1

            plate_text = ""
            ocr_confidence = 0.0
            overlay_text = ""
            overlay_confidence = 0.0
            if perform_ocr:
                crop = frame.image[y1:y2, x1:x2]
                plate_text, ocr_confidence = recognize(
                    self.ocr_engine, self.ocr_api, crop
                )
                if plate_text and ocr_confidence >= self.min_ocr_confidence:
                    accepted += 1
                    overlay_text = plate_text
                    overlay_confidence = ocr_confidence
                    if track_id is not None:
                        self.last_text_by_track[track_id] = (plate_text, ocr_confidence)
                else:
                    plate_text = ""
            elif track_id is not None and track_id in self.last_text_by_track:
                overlay_text, overlay_confidence = self.last_text_by_track[track_id]

            rows.append(
                {
                    "published_track_id": track_id,
                    "frame_id": int(frame.frame_id),
                    "elapsed_seconds": float(frame.elapsed_seconds),
                    "bbox": tuple(float(value) for value in detection.bbox),
                    "detector_confidence": float(detection.score),
                    "plate_text": plate_text,
                    "ocr_confidence": float(ocr_confidence),
                    "ocr_performed": bool(perform_ocr),
                }
            )
            drawings.append(
                {
                    "bbox": detection.bbox,
                    "text": overlay_text,
                    "ocr_confidence": overlay_confidence,
                    "track_id": track_id,
                    "detector_confidence": float(detection.score),
                }
            )

        return (
            rows,
            drawings,
            {
                "plate_detections": len(rows),
                "accepted_ocr_readings": accepted,
                "associated_plate_detections": associated,
            },
        )

    @staticmethod
    def draw_annotations(image, drawings):
        for item in drawings:
            draw_plate(
                image,
                item["bbox"],
                item["text"],
                item["ocr_confidence"],
                item["track_id"],
                item["detector_confidence"],
            )
        return image
