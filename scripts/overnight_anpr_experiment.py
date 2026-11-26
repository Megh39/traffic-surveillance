
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(".")
IMAGE_DIR = ROOT / "data/iurs_npd/valid"
ANNOTATION_FILE = (
    ROOT / "data/processed_npds/valid/_annotations.coco.json"
)

OUTPUT_DIR = ROOT / "evaluation/overnight_anpr"

MAX_CANDIDATES = 40
MAX_VISUALIZATIONS = 100
MAX_SEGMENTATION_SAMPLES = 300

IOU_THRESHOLDS = [0.25, 0.50, 0.75]

CONFIGURATIONS = [
    {"name": "close_25", "close_divisor": 25, "min_ratio": 2.0},
    {"name": "close_40", "close_divisor": 40, "min_ratio": 2.0},
    {"name": "close_60", "close_divisor": 60, "min_ratio": 2.0},
    {"name": "strict_25", "close_divisor": 25, "min_ratio": 2.5},
    {"name": "strict_40", "close_divisor": 40, "min_ratio": 2.5},
    {"name": "strict_60", "close_divisor": 60, "min_ratio": 2.5},
]


# ---------------------------------------------------------
# DIRECTORY SETUP
# ---------------------------------------------------------

for folder in [
    OUTPUT_DIR / "visualizations",
    OUTPUT_DIR / "plate_crops",
    OUTPUT_DIR / "segmentation",
]:
    folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# GEOMETRY
# ---------------------------------------------------------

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
    """
    Maximum-cardinality bipartite matching.

    Each ground-truth plate and prediction can be matched
    at most once.
    """

    adjacency = []

    for gt in ground_truth:
        matches = []

        for index, prediction in enumerate(predictions):
            if calculate_iou(gt, prediction["bbox"]) >= threshold:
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
                or assign(prediction_to_gt[prediction_index], visited)
            ):
                prediction_to_gt[prediction_index] = gt_index
                return True

        return False

    for gt_index in range(len(ground_truth)):
        assign(gt_index, set())

    return len(prediction_to_gt)


# ---------------------------------------------------------
# TRADITIONAL PLATE LOCALIZATION
# ---------------------------------------------------------

def localize_plates(image, configuration):
    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    blackhat_width = max(15, width // 30)

    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (blackhat_width, 5),
    )

    blackhat = cv2.morphologyEx(
        blurred,
        cv2.MORPH_BLACKHAT,
        blackhat_kernel,
    )

    gradient = cv2.Sobel(
        blackhat,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    gradient = np.absolute(gradient)

    if gradient.max() > 0:
        gradient = (
            gradient / gradient.max() * 255
        ).astype(np.uint8)
    else:
        return []

    gradient = cv2.GaussianBlur(
        gradient,
        (5, 5),
        0,
    )

    _, binary = cv2.threshold(
        gradient,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    close_width = max(
        15,
        width // configuration["close_divisor"],
    )

    close_height = max(3, height // 180)

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (close_width, close_height),
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        close_kernel,
    )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3),
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        open_kernel,
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w < 25 or h < 8:
            continue

        ratio = w / float(h)

        if not (
            configuration["min_ratio"]
            <= ratio
            <= 6.5
        ):
            continue

        box_area = w * h

        if box_area > width * height * 0.15:
            continue

        roi = gray[y:y + h, x:x + w]

        if roi.size == 0:
            continue

        edges = cv2.Canny(roi, 80, 160)
        edge_density = np.count_nonzero(edges) / edges.size

        if edge_density < 0.015:
            continue

        ratio_score = max(
            0.0,
            1.0 - abs(ratio - 4.0) / 4.0,
        )

        score = (
            0.65 * ratio_score
            + 0.35 * min(edge_density * 5.0, 1.0)
        )

        candidates.append({
            "bbox": [x, y, x + w, y + h],
            "score": float(score),
        })

    candidates.sort(
        key=lambda candidate: candidate["score"],
        reverse=True,
    )

    # Non-maximum suppression.
    # Remove heavily overlapping candidate rectangles.
    selected = []

    for candidate in candidates:
        duplicate = False

        for existing in selected:
            if calculate_iou(
                candidate["bbox"],
                existing["bbox"],
            ) > 0.35:
                duplicate = True
                break

        if not duplicate:
            selected.append(candidate)

        if len(selected) >= MAX_CANDIDATES:
            break

    return selected


# ---------------------------------------------------------
# CHARACTER SEGMENTATION EXPERIMENT
# ---------------------------------------------------------

def segment_characters(plate_image):
    gray = cv2.cvtColor(
        plate_image,
        cv2.COLOR_BGR2GRAY,
    )

    gray = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    height, width = binary.shape

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    components = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        if h < height * 0.30:
            continue

        if h > height * 0.98:
            continue

        if w < width * 0.015:
            continue

        if w > width * 0.30:
            continue

        if area < 5:
            continue

        components.append((x, y, w, h))

    components.sort(key=lambda item: item[0])

    # Keep a copy of the binary image for visual inspection.
    visualization = cv2.cvtColor(
        binary,
        cv2.COLOR_GRAY2BGR,
    )

    for x, y, w, h in components:
        cv2.rectangle(
            visualization,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            1,
        )

    return binary, visualization, components


# ---------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------

def save_detection_visualization(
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
    for prediction in predictions:
        x1, y1, x2, y2 = prediction["bbox"]

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

    cv2.imwrite(str(output_path), result)


# ---------------------------------------------------------
# LOAD COCO DATASET
# ---------------------------------------------------------

def load_dataset():
    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    images = {
        image["id"]: image
        for image in data["images"]
    }

    ground_truth = {
        image_id: []
        for image_id in images
    }

    for annotation in data["annotations"]:
        x, y, w, h = annotation["bbox"]

        ground_truth[annotation["image_id"]].append([
            int(round(x)),
            int(round(y)),
            int(round(x + w)),
            int(round(y + h)),
        ])

    return images, ground_truth


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def main():
    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(ANNOTATION_FILE)

    images, ground_truth = load_dataset()

    print("=" * 65)
    print("OVERNIGHT TRADITIONAL ANPR EXPERIMENT")
    print("=" * 65)

    print("Images:", len(images))
    print("Configurations:", len(CONFIGURATIONS))
    print("Ground-truth plates:", sum(
        len(boxes) for boxes in ground_truth.values()
    ))

    started = time.time()

    all_results = []
    visualization_count = 0
    segmentation_count = 0
    unreadable_images = 0

    for config in CONFIGURATIONS:
        print("\nCONFIGURATION:", config["name"])

        config_dir = OUTPUT_DIR / config["name"]
        config_dir.mkdir(parents=True, exist_ok=True)

        total_predictions = 0
        total_gt = 0

        threshold_matches = {
            threshold: 0
            for threshold in IOU_THRESHOLDS
        }

        config_start = time.time()

        for position, (image_id, metadata) in enumerate(
            images.items(),
            start=1,
        ):
            filename = Path(metadata["file_name"])
            image_path = IMAGE_DIR / filename

            image = cv2.imread(str(image_path))

            if image is None:
                unreadable_images += 1
                continue

            gt_boxes = ground_truth[image_id]

            predictions = localize_plates(
                image,
                config,
            )

            total_predictions += len(predictions)
            total_gt += len(gt_boxes)

            for threshold in IOU_THRESHOLDS:
                threshold_matches[threshold] += maximum_matching(
                    gt_boxes,
                    predictions,
                    threshold,
                )

            # Save a limited number of diagnostic images.
            if (
                config["name"] == "close_40"
                and visualization_count < MAX_VISUALIZATIONS
                and gt_boxes
            ):
                output_path = (
                    OUTPUT_DIR
                    / "visualizations"
                    / f"{image_id}_{filename.stem}.jpg"
                )

                save_detection_visualization(
                    image,
                    gt_boxes,
                    predictions,
                    output_path,
                )

                visualization_count += 1

            # Character segmentation on ground-truth plate crops.
            # This isolates segmentation quality from localization.
            if (
                config["name"] == "close_40"
                and segmentation_count < MAX_SEGMENTATION_SAMPLES
            ):
                for plate_index, box in enumerate(gt_boxes):
                    if segmentation_count >= MAX_SEGMENTATION_SAMPLES:
                        break

                    x1, y1, x2, y2 = box

                    pad_x = max(2, int((x2 - x1) * 0.04))
                    pad_y = max(2, int((y2 - y1) * 0.08))

                    x1 = max(0, x1 - pad_x)
                    y1 = max(0, y1 - pad_y)
                    x2 = min(image.shape[1], x2 + pad_x)
                    y2 = min(image.shape[0], y2 + pad_y)

                    crop = image[y1:y2, x1:x2]

                    if crop.size == 0:
                        continue

                    binary, segmented, components = (
                        segment_characters(crop)
                    )

                    sample_name = (
                        f"{image_id}_{plate_index}"
                    )

                    cv2.imwrite(
                        str(
                            OUTPUT_DIR
                            / "plate_crops"
                            / f"{sample_name}.jpg"
                        ),
                        crop,
                    )

                    cv2.imwrite(
                        str(
                            OUTPUT_DIR
                            / "segmentation"
                            / f"{sample_name}_binary.png"
                        ),
                        binary,
                    )

                    cv2.imwrite(
                        str(
                            OUTPUT_DIR
                            / "segmentation"
                            / f"{sample_name}_components.png"
                        ),
                        segmented,
                    )

                    segmentation_count += 1

            if position % 100 == 0:
                elapsed = time.time() - config_start

                print(
                    f"  {position}/{len(images)} images "
                    f"| predictions={total_predictions} "
                    f"| elapsed={elapsed:.1f}s"
                )

        # Calculate metrics.
        result = {
            "configuration": config["name"],
            "images_processed": len(images) - unreadable_images,
            "ground_truth": total_gt,
            "predictions": total_predictions,
        }

        for threshold in IOU_THRESHOLDS:
            tp = threshold_matches[threshold]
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

            result[f"tp_{suffix}"] = tp
            result[f"fp_{suffix}"] = fp
            result[f"fn_{suffix}"] = fn
            result[f"precision_{suffix}"] = precision
            result[f"recall_{suffix}"] = recall
            result[f"f1_{suffix}"] = f1

        result["duration_seconds"] = round(
            time.time() - config_start,
            2,
        )

        all_results.append(result)

        print(
            "  F1 @ 0.50:",
            round(result["f1_0_5"], 4),
        )

    # -----------------------------------------------------
    # SAVE REPORT
    # -----------------------------------------------------

    report_path = OUTPUT_DIR / "localization_results.csv"

    if all_results:
        with open(
            report_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(all_results[0].keys()),
            )
            writer.writeheader()
            writer.writerows(all_results)

    # Rank configurations by F1 at IoU 0.50.
    ranked = sorted(
        all_results,
        key=lambda result: result["f1_0_5"],
        reverse=True,
    )

    summary_path = OUTPUT_DIR / "summary.txt"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write("OVERNIGHT ANPR EXPERIMENT SUMMARY\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Images: {len(images)}\n")
        file.write(f"Unreadable images: {unreadable_images}\n")
        file.write(f"Visualizations: {visualization_count}\n")
        file.write(f"Segmentation samples: {segmentation_count}\n\n")

        file.write("CONFIGURATION RANKING (IoU 0.50)\n")

        for index, result in enumerate(ranked, start=1):
            file.write(
                f"{index}. {result['configuration']} "
                f"| Precision={result['precision_0_5']:.4f} "
                f"| Recall={result['recall_0_5']:.4f} "
                f"| F1={result['f1_0_5']:.4f}\n"
            )

        if ranked:
            file.write(
                "\nBest experimental configuration: "
                + ranked[0]["configuration"]
                + "\n"
            )

        file.write(
            "\nCharacter recognition was not performed. "
            "Segmentation outputs are diagnostic only.\n"
        )

    elapsed = time.time() - started

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETE")
    print("=" * 65)
    print("Total duration:", round(elapsed / 60, 2), "minutes")
    print("Unreadable images:", unreadable_images)
    print("CSV report:", report_path)
    print("Summary:", summary_path)
    print("Visualizations:", OUTPUT_DIR / "visualizations")
    print("Plate crops:", OUTPUT_DIR / "plate_crops")
    print("Segmentation:", OUTPUT_DIR / "segmentation")

    if ranked:
        print("\nBEST CONFIGURATION:", ranked[0]["configuration"])
        print("F1 @ IoU 0.50:", round(ranked[0]["f1_0_5"], 4))


if __name__ == "__main__":
    main()
