
import csv
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tvs.anpr.localizer_v6b import PlateLocalizerV6B
IMAGE_DIR = ROOT / "data/iurs_npd/valid"
ANNOTATION_FILE = (
    ROOT / "data/processed_npds/valid/_annotations.coco.json"
)

OUTPUT_DIR = ROOT / "evaluation/localizer_v6b"

IOU_THRESHOLDS = [0.25, 0.50, 0.75]
MAX_VISUALIZATIONS = 100


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def maximum_matching(ground_truth, predictions, threshold):
    adjacency = []

    for gt in ground_truth:
        matches = []

        for index, prediction in enumerate(predictions):
            if calculate_iou(gt, prediction) >= threshold:
                matches.append(index)

        adjacency.append(matches)

    prediction_to_gt = {}

    def assign(gt_index, visited):
        for prediction_index in adjacency[gt_index]:
            if prediction_index in visited:
                continue

            visited.add(prediction_index)

            if (
                prediction_index not in prediction_to_gt
                or assign(
                    prediction_to_gt[prediction_index],
                    visited,
                )
            ):
                prediction_to_gt[prediction_index] = gt_index
                return True

        return False

    for gt_index in range(len(ground_truth)):
        assign(gt_index, set())

    return len(prediction_to_gt)


def load_dataset():
    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    images = {
        item["id"]: item
        for item in data["images"]
    }

    ground_truth = {
        image_id: []
        for image_id in images
    }

    for annotation in data["annotations"]:
        x, y, width, height = annotation["bbox"]

        ground_truth[annotation["image_id"]].append([
            int(round(x)),
            int(round(y)),
            int(round(x + width)),
            int(round(y + height)),
        ])

    return images, ground_truth


def save_visualization(
    image,
    ground_truth,
    predictions,
    output_path,
):
    result = image.copy()

    # Ground truth: green
    for x1, y1, x2, y2 in ground_truth:
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

    # Predictions: red
    for x1, y1, x2, y2 in predictions:
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

    cv2.imwrite(str(output_path), result)


def main():
    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(ANNOTATION_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    visualization_dir = OUTPUT_DIR / "visualizations"
    visualization_dir.mkdir(exist_ok=True)

    images, ground_truth = load_dataset()

    localizer = PlateLocalizerV6B()

    total_gt = 0
    total_predictions = 0
    images_processed = 0
    unreadable_images = 0
    visualization_count = 0

    matches = {
        threshold: 0
        for threshold in IOU_THRESHOLDS
    }

    started = time.time()

    print("=" * 60)
    print("ACTUAL PLATE LOCALIZER V4 EVALUATION")
    print("=" * 60)
    print("Images:", len(images))
    print("Ground-truth plates:", sum(
        len(boxes) for boxes in ground_truth.values()
    ))

    for position, (image_id, metadata) in enumerate(
        images.items(),
        start=1,
    ):
        image_path = IMAGE_DIR / Path(metadata["file_name"])
        image = cv2.imread(str(image_path))

        if image is None:
            unreadable_images += 1
            continue

        gt_boxes = ground_truth[image_id]

        candidates = localizer.localize(image)

        predictions = [
    [
        candidate.bbox[0],
        candidate.bbox[1],
        candidate.bbox[0] + candidate.bbox[2],
        candidate.bbox[1] + candidate.bbox[3],
    ]
    for candidate in candidates
]

        images_processed += 1
        total_gt += len(gt_boxes)
        total_predictions += len(predictions)

        for threshold in IOU_THRESHOLDS:
            matches[threshold] += maximum_matching(
                gt_boxes,
                predictions,
                threshold,
            )

        if (
            visualization_count < MAX_VISUALIZATIONS
            and gt_boxes
        ):
            output_path = (
                visualization_dir
                / f"{image_id}_{Path(metadata['file_name']).stem}.jpg"
            )

            save_visualization(
                image,
                gt_boxes,
                predictions,
                output_path,
            )

            visualization_count += 1

        if position % 100 == 0:
            print(
                f"{position}/{len(images)} images "
                f"| predictions={total_predictions} "
                f"| elapsed={time.time() - started:.1f}s"
            )

    results = {
        "images_processed": images_processed,
        "unreadable_images": unreadable_images,
        "ground_truth": total_gt,
        "predictions": total_predictions,
        "visualizations": visualization_count,
    }

    for threshold in IOU_THRESHOLDS:
        tp = matches[threshold]
        fp = total_predictions - tp
        fn = total_gt - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        suffix = str(threshold).replace(".", "_")

        results[f"tp_{suffix}"] = tp
        results[f"fp_{suffix}"] = fp
        results[f"fn_{suffix}"] = fn
        results[f"precision_{suffix}"] = precision
        results[f"recall_{suffix}"] = recall
        results[f"f1_{suffix}"] = f1

    results["duration_seconds"] = round(
        time.time() - started,
        2,
    )

    csv_path = OUTPUT_DIR / "v4_baseline.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results.keys()),
        )
        writer.writeheader()
        writer.writerow(results)

    summary_path = OUTPUT_DIR / "summary.txt"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write("ACTUAL PLATE LOCALIZER V4 BASELINE\n")
        file.write("=" * 50 + "\n\n")

        for key, value in results.items():
            file.write(f"{key}: {value}\n")

    print("\n" + "=" * 60)
    print("V4 EVALUATION COMPLETE")
    print("=" * 60)

    for threshold in IOU_THRESHOLDS:
        suffix = str(threshold).replace(".", "_")

        print(f"\nIoU {threshold:.2f}")
        print("Precision:", round(results[f"precision_{suffix}"], 4))
        print("Recall:", round(results[f"recall_{suffix}"], 4))
        print("F1:", round(results[f"f1_{suffix}"], 4))

    print("\nImages processed:", images_processed)
    print("Unreadable images:", unreadable_images)
    print("Total predictions:", total_predictions)
    print("Duration:", results["duration_seconds"], "seconds")
    print("CSV:", csv_path)
    print("Summary:", summary_path)
    print("Visualizations:", visualization_dir)


if __name__ == "__main__":
    main()
