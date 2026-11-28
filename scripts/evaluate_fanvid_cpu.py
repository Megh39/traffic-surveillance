from pathlib import Path
from urllib.parse import urlparse, parse_qs
import csv
import json
import time
import unicodedata

import pandas as pd
import yaml
import requests


# Expected layout:
# project/
#   scripts/evaluate_fanvid.py
#   datasets/FANVID/videos/
#   datasets/FANVID/data/dataset_lp.csv
#   datasets/FANVID/data/license_plate_annotations_LR.csv
#   datasets/FANVID/data/license_plate_annotations_HR.csv
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FANVID_ROOT = PROJECT_ROOT / "data" / "FANVID"
VIDEO_DIR = FANVID_ROOT / "videos"
GROUND_TRUTH_DIR = FANVID_ROOT / "data"
RESULTS_DIR = FANVID_ROOT / "results"

DATASET_FILE = GROUND_TRUTH_DIR / "dataset_lp.csv"
DETECTOR_CONFIG_FILE = PROJECT_ROOT / "config" / "detector.yaml"
LR_ANNOTATIONS_FILE = GROUND_TRUTH_DIR / "license_plate_annotations_LR.csv"
HR_ANNOTATIONS_FILE = GROUND_TRUTH_DIR / "license_plate_annotations_HR.csv"

API_URL = "http://127.0.0.1:8000"
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_plate(value):
    """Normalize plate text for comparison: uppercase letters/digits only."""
    if value is None or pd.isna(value):
        return ""
    value = unicodedata.normalize("NFKC", str(value)).upper()
    return "".join(character for character in value if character.isalnum())


def canonical_video_id(value):
    """Normalize FANVID's Video ID and YouTube URL ID representation."""
    if value is None or pd.isna(value):
        return ""
    value = str(value).strip()
    if "youtube.com" in value or "youtu.be" in value:
        parsed = urlparse(value)
        query_id = parse_qs(parsed.query).get("v", [""])[0]
        if query_id:
            value = query_id
        else:
            value = parsed.path.rstrip("/").split("/")[-1]
    # In FANVID, some URL IDs have a leading '-' while annotation VideoID
    # and dataset Video ID omit it.
    return value.lstrip("-").strip()


def filename_key(path):
    return clean_plate(path.stem)


def load_ground_truth():
    required_files = [
        DATASET_FILE,
        LR_ANNOTATIONS_FILE,
        HR_ANNOTATIONS_FILE,
    ]
    missing = [str(path) for path in required_files if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing FANVID ground-truth file(s):\n" + "\n".join(missing)
        )

    dataset = pd.read_csv(DATASET_FILE, dtype=str).fillna("")
    lr = pd.read_csv(LR_ANNOTATIONS_FILE, dtype=str).fillna("")
    hr = pd.read_csv(HR_ANNOTATIONS_FILE, dtype=str).fillna("")

    # Normalize columns and IDs without modifying the original files.
    dataset["dataset_row_index"] = range(len(dataset))
    dataset["VideoID_norm"] = dataset["Video ID"].map(canonical_video_id)
    dataset["VideoID_key"] = dataset["VideoID_norm"].map(clean_plate)
    dataset["Name_norm"] = dataset["Name"].map(clean_plate)
    dataset["Start_frame_num"] = pd.to_numeric(
        dataset["Start frame"], errors="coerce"
    )
    dataset["End_frame_num"] = pd.to_numeric(
        dataset["End frame"], errors="coerce"
    )

    for annotations in (lr, hr):
        annotations["VideoID_norm"] = annotations["VideoID"].map(canonical_video_id)
        annotations["VideoID_key"] = annotations["VideoID_norm"].map(clean_plate)
        annotations["Plate_norm"] = annotations["IdentityOrText"].map(clean_plate)
        annotations["Frame_num"] = pd.to_numeric(
            annotations["FrameNo"], errors="coerce"
        )

    return dataset, lr, hr


def match_dataset_rows(video_path, dataset):
    """
    Match a local file to dataset_lp.csv using its filename.
    Prefer plate-name matches; otherwise use a YouTube source ID match.
    Filenames should ideally include the FANVID target plate name or source ID.
    """
    # The FANVID downloader names each downloaded segment clip_0000.mp4,
    # where the number is the zero-based row in dataset_lp.csv.
    stem_lower = video_path.stem.lower()
    if stem_lower.startswith("clip_"):
        suffix = stem_lower[5:]
        digits = ""
        for character in suffix:
            if character.isdigit():
                digits += character
            else:
                break
        if digits:
            row_index = int(digits)
            if 0 <= row_index < len(dataset):
                return dataset.iloc[[row_index]].copy(), "dataset_row_index"

    key = filename_key(video_path)
    if not key:
        return dataset.iloc[0:0].copy(), "unmatched"

    name_matches = dataset[
        dataset["Name_norm"].astype(str).apply(
            lambda name: bool(name) and name in key
        )
    ]

    if not name_matches.empty:
        # A target plate name is more specific than a source-video ID.
        return name_matches.drop_duplicates(
            subset=["VideoID_norm", "Name_norm", "Start frame", "End frame"]
        ), "plate_name"

    id_matches = dataset[
        dataset["VideoID_key"].astype(str).apply(
            lambda video_id: bool(video_id) and video_id in key
        )
    ]
    if not id_matches.empty:
        return id_matches.drop_duplicates(
            subset=["VideoID_norm", "Name_norm", "Start frame", "End frame"]
        ), "source_video_id"

    return dataset.iloc[0:0].copy(), "unmatched"


def annotations_for_target(target_row, lr, hr):
    """
    Find annotated frames for this target plate and clip interval.
    LR is preferred for the low-resolution FANVID clips; HR is a fallback.
    """
    video_id = target_row["VideoID_norm"]
    plate = target_row["Name_norm"]

    start_frame = target_row.get("Start_frame_num")
    end_frame = target_row.get("End_frame_num")

    def select(annotations):
        subset = annotations[
            (annotations["VideoID_key"] == clean_plate(video_id))
            & (annotations["Plate_norm"] == plate)
        ]
        if pd.notna(start_frame) and pd.notna(end_frame):
            subset = subset[
                (subset["Frame_num"] >= start_frame)
                & (subset["Frame_num"] <= end_frame)
            ]
        return subset

    lr_rows = select(lr)
    if not lr_rows.empty:
        return lr_rows, "LR"
    hr_rows = select(hr)
    if not hr_rows.empty:
        return hr_rows, "HR"
    return lr_rows, "dataset_lp_name_only"


def levenshtein_distance(reference, hypothesis):
    """Compute character-level Levenshtein edit distance."""
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)

    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            substitution_cost = 0 if ref_char == hyp_char else 1
            current.append(min(
                current[j - 1] + 1,          # insertion
                previous[j] + 1,            # deletion
                previous[j - 1] + substitution_cost,
            ))
        previous = current
    return previous[-1]


def evaluate_targets(targets, predictions, video_label):
    """
    Compare each FANVID clip target against aggregated OCR track texts.

    Metrics are clip-level target-text metrics. They do not measure per-frame
    localization and are not the official TextRecBox metric.
    """
    normalized_predictions = []
    for prediction in predictions:
        text = clean_plate(prediction.get("plate_text"))
        if text:
            normalized_predictions.append({
                "original": prediction.get("plate_text", ""),
                "normalized": text,
                "track_id": prediction.get("published_track_id", ""),
            })

    unique_targets = {}
    for target in targets:
        unique_targets.setdefault(target["gt_plate_norm"], target)

    target_rows = []
    for gt_text, target in unique_targets.items():
        exact_predictions = [
            prediction for prediction in normalized_predictions
            if prediction["normalized"] == gt_text
        ]

        scored_predictions = []
        for prediction in normalized_predictions:
            distance = levenshtein_distance(
                gt_text, prediction["normalized"]
            )
            cer = distance / len(gt_text) if gt_text else 1.0
            similarity = max(0.0, 1.0 - cer)
            scored_predictions.append({
                **prediction,
                "edit_distance": distance,
                "cer": cer,
                "normalized_edit_similarity": similarity,
            })

        best_prediction = max(
            scored_predictions,
            key=lambda item: (
                item["normalized_edit_similarity"],
                -item["edit_distance"],
            ),
            default=None,
        )

        exact_track_ids = [
            str(prediction["track_id"])
            for prediction in exact_predictions
            if prediction["track_id"] not in (None, "")
        ]

        target_rows.append({
            "video": video_label,
            "ground_truth_plate": target["gt_plate"],
            "ground_truth_normalized": gt_text,
            "annotation_source": target["annotation_source"],
            "ground_truth_annotation_frames": target["annotation_frames"],
            "has_frame_annotations": target["has_frame_annotations"],
            "ground_truth_source_video_id": target["source_video_id"],
            "exact_text_found_in_any_track": int(bool(exact_predictions)),
            "exact_matching_track_ids": ";".join(exact_track_ids),
            "ocr_tracks_returned": len(normalized_predictions),
            "best_predicted_plate": (
                best_prediction["original"] if best_prediction else ""
            ),
            "best_predicted_normalized": (
                best_prediction["normalized"] if best_prediction else ""
            ),
            "best_edit_distance": (
                best_prediction["edit_distance"] if best_prediction else ""
            ),
            "best_cer": (
                round(best_prediction["cer"], 6) if best_prediction else 1.0
            ),
            "best_normalized_edit_similarity": (
                round(best_prediction["normalized_edit_similarity"], 6)
                if best_prediction else 0.0
            ),
        })

    return target_rows, normalized_predictions

def main():
    for path in (VIDEO_DIR, DATASET_FILE, LR_ANNOTATIONS_FILE, HR_ANNOTATIONS_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required FANVID path not found: {path}")

    dataset, lr_annotations, hr_annotations = load_ground_truth()
    if not DETECTOR_CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Detector config not found: {DETECTOR_CONFIG_FILE}"
        )
    with DETECTOR_CONFIG_FILE.open("r", encoding="utf-8") as config_file:
        detector_config = yaml.safe_load(config_file)
    detector_model_config = detector_config.get("model", {})
    configured_device = str(detector_model_config.get("device", "")).lower()
    configured_half = bool(detector_model_config.get("half", True))
    if configured_device != "cpu" or configured_half:
        raise RuntimeError(
            "GPU-OOM-safe evaluation requires config/detector.yaml to use "
            "model.device: cpu and model.half: false. Set those values, "
            "restart the FastAPI backend, then run this script again. "
            f"Current values: device={configured_device!r}, half={configured_half!r}"
        )
    print("GPU-safe mode: detector configured for CPU (FP16 disabled).")

    videos = sorted(
        path for path in VIDEO_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not videos:
        print(f"No videos found in {VIDEO_DIR}")
        return

    print(f"Found {len(videos)} videos.")
    print(f"Ground-truth dataset rows: {len(dataset)}")
    print(f"LR annotation rows: {len(lr_annotations)}")
    print(f"HR annotation rows: {len(hr_annotations)}")
    print(f"Results folder: {RESULTS_DIR}")

    health = requests.get(f"{API_URL}/health", timeout=15)
    health.raise_for_status()

    summary_rows = []
    plate_rows = []
    target_evaluation_rows = []
    session = requests.Session()

    for index, video_path in enumerate(videos, start=1):
        relative_path = video_path.relative_to(VIDEO_DIR)
        video_label = str(relative_path)
        print(f"\n[{index}/{len(videos)}] Processing: {relative_path}")
        started = time.perf_counter()

        matched_rows, match_method = match_dataset_rows(video_path, dataset)
        targets = []
        annotation_frames_total = 0
        annotation_sources = set()

        for _, row in matched_rows.iterrows():
            annotation_rows, annotation_source = annotations_for_target(
                row, lr_annotations, hr_annotations
            )
            annotation_frames = len(annotation_rows)
            annotation_frames_total += annotation_frames
            annotation_sources.add(annotation_source)

            # dataset_lp Name is the clip target. Frame annotations are useful
            # metadata, not a prerequisite for clip-level OCR evaluation.
            gt_plate = str(row.get("Name", "")).strip()
            gt_plate_norm = clean_plate(gt_plate)
            if gt_plate_norm:
                targets.append({
                    "gt_plate": gt_plate,
                    "gt_plate_norm": gt_plate_norm,
                    "annotation_source": annotation_source,
                    "annotation_frames": annotation_frames,
                    "has_frame_annotations": annotation_frames > 0,
                    "source_video_id": row.get("VideoID_norm", ""),
                })

        try:
            with video_path.open("rb") as video_file:
                response = session.post(
                    f"{API_URL}/videos/process",
                    files={"file": (video_path.name, video_file, "video/mp4")},
                    timeout=3600,
                )
            if not response.ok:
                raise RuntimeError(
                    f"API returned HTTP {response.status_code}: "
                    f"{response.text[:2000]}"
                )
            process_data = response.json()
            result = process_data["result"]
            run_id = result["run_id"]

            plates_response = session.get(
                f"{API_URL}/analytics/plates",
                params={"run_id": run_id, "limit": 5000},
                timeout=60,
            )
            if not plates_response.ok:
                raise RuntimeError(
                    f"Plates API returned HTTP {plates_response.status_code}: "
                    f"{plates_response.text[:2000]}"
                )
            plates_data = plates_response.json()["data"]

            elapsed = round(time.perf_counter() - started, 2)
            anpr_stats = result.get("anpr", {})

            target_rows, normalized_predictions = evaluate_targets(
                targets, plates_data, video_label
            )
            target_evaluation_rows.extend(target_rows)

            target_count = len({target["gt_plate_norm"] for target in targets})
            exact_count = sum(
                row["exact_text_found_in_any_track"] for row in target_rows
            )
            target_recognition_rate = (
                round(exact_count / target_count, 6) if target_count else ""
            )

            summary_rows.append({
                "video": video_label,
                "run_id": run_id,
                "status": result.get("status"),
                "frames_processed": result.get("frames_processed"),
                "total_detections": result.get("total_detections"),
                "unique_tracks": result.get("unique_tracks"),
                "plate_detections": anpr_stats.get("plate_detections"),
                "accepted_ocr_readings": anpr_stats.get("accepted_ocr_readings"),
                "plate_observations_saved": anpr_stats.get("plate_observations_saved"),
                "tracks_with_plate_text": len(plates_data),
                "ground_truth_match_method": match_method,
                "ground_truth_targets": target_count,
                "targets_exactly_recognized": exact_count,
                "clip_level_target_plate_recognition_rate": target_recognition_rate,
"mean_best_cer": (
    round(sum(float(row["best_cer"]) for row in target_rows) / len(target_rows), 6)
    if target_rows else ""
),
"mean_best_normalized_edit_similarity": (
    round(sum(float(row["best_normalized_edit_similarity"]) for row in target_rows) / len(target_rows), 6)
    if target_rows else ""
),
                "ground_truth_annotation_frames": annotation_frames_total,
                "ground_truth_targets_with_frame_annotations": sum(
                    target["has_frame_annotations"] for target in targets
                ),
                "annotation_sources": ";".join(sorted(annotation_sources)),
                "processing_seconds": elapsed,
                "processing_fps": result.get("processing_fps"),
                "evaluation_note": (
                    "Clip-level exact target-text presence: counted correct if "
                    "the ground-truth plate text appears in any OCR track. "
                    "Not per-vehicle OCR accuracy; no spatial track association."
                ),
            })

            for plate in plates_data:
                plate_rows.append({
                    "video": video_label,
                    "run_id": run_id,
                    "published_track_id": plate.get("published_track_id"),
                    "vehicle_type": plate.get("vehicle_type"),
                    "plate_text": plate.get("plate_text"),
                    "reading_count": plate.get("reading_count"),
                    "mean_ocr_confidence": plate.get("mean_ocr_confidence"),
                    "max_ocr_confidence": plate.get("max_ocr_confidence"),
                })

            safe_name = video_path.stem
            json_path = RESULTS_DIR / f"{safe_name}_{run_id}.json"
            with json_path.open("w", encoding="utf-8") as output_file:
                json.dump({
                    "video": video_label,
                    "ground_truth_match_method": match_method,
                    "ground_truth_targets": targets,
                    "target_evaluation": target_rows,
                    "processing": process_data,
                    "plates": plates_data,
                }, output_file, indent=2, default=str)

            print(
                f"Completed: {result.get('frames_processed')} frames, "
                f"{result.get('unique_tracks')} tracks, "
                f"GT targets={target_count}, exact target text found={exact_count}, "
                f"clip-level recognition rate="
                f"{target_recognition_rate if target_recognition_rate != '' else 'N/A'}"
            )
            if match_method == "unmatched":
                print(
                    "WARNING: filename did not match a FANVID plate name or "
                    "source Video ID; this video is not included in GT metrics."
                )

        except Exception as error:
            elapsed = round(time.perf_counter() - started, 2)
            print(f"FAILED: {relative_path}\nReason: {error}")
            summary_rows.append({
                "video": video_label,
                "status": "failed",
                "ground_truth_match_method": match_method,
                "ground_truth_targets": len(targets),
                "ground_truth_annotation_frames": annotation_frames_total,
                "processing_seconds": elapsed,
                "error": str(error),
            })

    summary_fields = [
        "video", "run_id", "status", "frames_processed", "total_detections",
        "unique_tracks", "plate_detections", "accepted_ocr_readings",
        "plate_observations_saved", "tracks_with_plate_text",
        "ground_truth_match_method", "ground_truth_targets",
        "targets_exactly_recognized",
        "clip_level_target_plate_recognition_rate", "mean_best_cer",
        "mean_best_normalized_edit_similarity", "ground_truth_annotation_frames",
        "ground_truth_targets_with_frame_annotations", "annotation_sources",
        "processing_seconds", "processing_fps", "evaluation_note", "error",
    ]
    plate_fields = [
        "video", "run_id", "published_track_id", "vehicle_type", "plate_text",
        "reading_count", "mean_ocr_confidence", "max_ocr_confidence",
    ]
    target_fields = [
        "video", "ground_truth_plate", "ground_truth_normalized",
        "annotation_source", "ground_truth_annotation_frames",
        "has_frame_annotations",
        "ground_truth_source_video_id", "exact_text_found_in_any_track",
        "exact_matching_track_ids", "ocr_tracks_returned",
        "best_predicted_plate", "best_predicted_normalized",
        "best_edit_distance", "best_cer",
        "best_normalized_edit_similarity",
    ]

    write_csv(RESULTS_DIR / "fanvid_summary.csv", summary_rows, summary_fields)
    write_csv(RESULTS_DIR / "fanvid_plates.csv", plate_rows, plate_fields)
    write_csv(
        RESULTS_DIR / "fanvid_ground_truth_matches.csv",
        target_evaluation_rows,
        target_fields,
    )

    completed = sum(row.get("status") == "completed" for row in summary_rows)
    failed = len(summary_rows) - completed
    evaluated = sum(
        int(row.get("ground_truth_targets") or 0)
        for row in summary_rows if row.get("status") == "completed"
    )
    exact = sum(
        int(row.get("targets_exactly_recognized") or 0)
        for row in summary_rows if row.get("status") == "completed"
    )

    print("\nFANVID evaluation finished.")
    print(f"Completed videos: {completed}")
    print(f"Failed videos: {failed}")
    print(f"Ground-truth target instances evaluated: {evaluated}")
    print(f"Exact target plate matches: {exact}")
    target_rows_all = [
        row for row in target_evaluation_rows
        if row.get("best_cer") not in ("", None)
    ]
    if target_rows_all:
        mean_cer = sum(float(row["best_cer"]) for row in target_rows_all) / len(target_rows_all)
        mean_similarity = sum(
            float(row["best_normalized_edit_similarity"])
            for row in target_rows_all
        ) / len(target_rows_all)
        print(f"Mean best-match CER: {mean_cer:.4%}")
        print(f"Mean best-match normalized edit similarity: {mean_similarity:.4%}")
        print(
            "Overall exact recognition rate: "
            f"{exact / evaluated:.4%}" if evaluated else
            "Overall exact recognition rate: N/A (no matched ground truth)"
        )
        print(f"Summary: {RESULTS_DIR / 'fanvid_summary.csv'}")
        print(f"Plate predictions: {RESULTS_DIR / 'fanvid_plates.csv'}")
        print(
            "Ground-truth comparisons: "
            f"{RESULTS_DIR / 'fanvid_ground_truth_matches.csv'}"
        )


if __name__ == "__main__":
    main()
