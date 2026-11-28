
from pathlib import Path
import csv
import json
import time

import requests
from scripts.evaluation_output import create_run_directory


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = PROJECT_ROOT / "data" / "FANVID" / "videos"
# RESULTS_DIR = PROJECT_ROOT / "data" / "FANVID" / "results"

API_URL = "http://127.0.0.1:8000"

SUPPORTED_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".m4v",
}

# RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not VIDEO_DIR.exists():
        raise FileNotFoundError(
            f"Video folder not found: {VIDEO_DIR}"
        )
    results_dir = create_run_directory("FANVID")
    videos = sorted(
        path
        for path in VIDEO_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not videos:
        print(f"No videos found in {VIDEO_DIR}")
        return

    print(f"Found {len(videos)} videos.")
    print(f"Results folder: {results_dir}")

    # Check API connection before starting.
    health = requests.get(
        f"{API_URL}/health",
        timeout=15,
    )
    health.raise_for_status()

    summary_rows = []
    plate_rows = []

    for index, video_path in enumerate(videos, start=1):
        relative_path = video_path.relative_to(VIDEO_DIR)

        print()
        print(f"[{index}/{len(videos)}] Processing: {relative_path}")

        started = time.perf_counter()

        try:
            with video_path.open("rb") as video_file:
                response = requests.post(
                    f"{API_URL}/videos/process",
                    files={
                        "file": (
                            video_path.name,
                            video_file,
                            "video/mp4",
                        )
                    },
                    timeout=3600,
                )

            response.raise_for_status()
            process_data = response.json()

            result = process_data["result"]
            run_id = result["run_id"]

            # Retrieve the highest-vote OCR text per track.
            plates_response = requests.get(
                f"{API_URL}/analytics/plates",
                params={
                    "run_id": run_id,
                    "limit": 5000,
                },
                timeout=60,
            )
            plates_response.raise_for_status()

            plates_data = plates_response.json()["data"]

            elapsed = round(
                time.perf_counter() - started,
                2,
            )

            anpr_stats = result.get("anpr", {})

            summary_rows.append({
                "video": str(relative_path),
                "run_id": run_id,
                "status": result.get("status"),
                "frames_processed": result.get("frames_processed"),
                "total_detections": result.get("total_detections"),
                "unique_tracks": result.get("unique_tracks"),
                "plate_detections": anpr_stats.get(
                    "plate_detections"
                ),
                "accepted_ocr_readings": anpr_stats.get(
                    "accepted_ocr_readings"
                ),
                "plate_observations_saved": anpr_stats.get(
                    "plate_observations_saved"
                ),
                "tracks_with_plate_text": len(plates_data),
                "processing_seconds": elapsed,
                "processing_fps": result.get("processing_fps"),
            })

            for plate in plates_data:
                plate_rows.append({
                    "video": str(relative_path),
                    "run_id": run_id,
                    "published_track_id": plate.get(
                        "published_track_id"
                    ),
                    "vehicle_type": plate.get("vehicle_type"),
                    "plate_text": plate.get("plate_text"),
                    "reading_count": plate.get("reading_count"),
                    "mean_ocr_confidence": plate.get(
                        "mean_ocr_confidence"
                    ),
                    "max_ocr_confidence": plate.get(
                        "max_ocr_confidence"
                    ),
                })

            # Save the complete API response for this video.
            safe_name = video_path.stem
            json_path = results_dir / f"{safe_name}_{run_id}.json"

            with json_path.open(
                "w",
                encoding="utf-8",
            ) as output_file:
                json.dump(
                    {
                        "video": str(relative_path),
                        "processing": process_data,
                        "plates": plates_data,
                    },
                    output_file,
                    indent=2,
                    default=str,
                )

            print(
                f"Completed: {result.get('frames_processed')} frames, "
                f"{result.get('unique_tracks')} tracks, "
                f"{len(plates_data)} tracks with OCR text, "
                f"{elapsed:.1f} seconds"
            )

        except Exception as error:
            elapsed = round(
                time.perf_counter() - started,
                2,
            )

            print(f"FAILED: {relative_path}")
            print(f"Reason: {error}")

            summary_rows.append({
                "video": str(relative_path),
                "status": "failed",
                "processing_seconds": elapsed,
                "error": str(error),
            })

    summary_fields = [
        "video",
        "run_id",
        "status",
        "frames_processed",
        "total_detections",
        "unique_tracks",
        "plate_detections",
        "accepted_ocr_readings",
        "plate_observations_saved",
        "tracks_with_plate_text",
        "processing_seconds",
        "processing_fps",
        "error",
    ]

    plate_fields = [
        "video",
        "run_id",
        "published_track_id",
        "vehicle_type",
        "plate_text",
        "reading_count",
        "mean_ocr_confidence",
        "max_ocr_confidence",
    ]

    write_csv(
        results_dir / "fanvid_summary.csv",
        summary_rows,
        summary_fields,
    )

    write_csv(
        results_dir / "fanvid_plates.csv",
        plate_rows,
        plate_fields,
    )

    completed = sum(
        row.get("status") == "completed"
        for row in summary_rows
    )

    failed = len(summary_rows) - completed

    print()
    print("FANVID evaluation finished.")
    print(f"Completed videos: {completed}")
    print(f"Failed videos: {failed}")
    print(f"Summary: {results_dir / 'fanvid_summary.csv'}")
    print(f"Plate results: {results_dir / 'fanvid_plates.csv'}")


if __name__ == "__main__":
    main()
