
import csv
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tvs.anpr.localizer_v6g_diagnostics import PlateLocalizerV6GDiagnostics


IMAGE_DIR = ROOT / "data/iurs_npd/valid"
ANNOTATION_FILE = ROOT / "data/processed_npds/valid/_annotations.coco.json"

OUTPUT_DIR = ROOT / "evaluation/localizer_v6g_diagnostics"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"

CSV_FILE = OUTPUT_DIR / "v6g_diagnostics_evaluation.csv"
JSON_FILE = OUTPUT_DIR / "v6g_diagnostics_evaluation.json"
DIAGNOSTICS_FILE = OUTPUT_DIR / "v6g_candidate_diagnostics.csv"

IOU_THRESHOLDS = [0.25, 0.50, 0.75]
MAX_VISUALIZATIONS = 100


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1)
        * max(0, iy2 - iy1)
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def bbox_to_xyxy(bbox):
    x, y, width, height = bbox

    return [
        int(x),
        int(y),
        int(x + width),
        int(y + height),
    ]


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

        ground_truth[annotation["image_id"]].append(
            [
                int(round(x)),
                int(round(y)),
                int(round(x + width)),
                int(round(y + height)),
            ]
        )

    return images, ground_truth


def maximum_iou_to_ground_truth(candidate, ground_truth):
    if not ground_truth:
        return 0.0

    return max(
        calculate_iou(candidate, gt)
        for gt in ground_truth
    )


def save_visualization(
    image,
    ground_truth,
    accepted_predictions,
    rejected_predictions,
    output_path,
):
    result = image.copy()

    # Ground truth: green.
    for x1, y1, x2, y2 in ground_truth:
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

    # Rejected proposals: orange.
    for x1, y1, x2, y2 in rejected_predictions:
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 165, 255),
            2,
        )

    # Accepted predictions: red.
    for x1, y1, x2, y2 in accepted_predictions:
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

    cv2.imwrite(
        str(output_path),
        result,
    )


def evaluate_v6g_diagnostics(images, ground_truth):
    print("\n" + "=" * 60)
    print("V6-G DIAGNOSTIC EVALUATION (V6-F DECISIONS)")
    print("=" * 60)

    localizer = PlateLocalizerV6GDiagnostics()
    total_gt = 0
    total_proposals = 0
    total_raw_candidates = 0
    total_accepted = 0
    total_rejected = 0

    images_processed = 0
    unreadable_images = 0
    visualization_count = 0

    rejected_overlap_counts = {
        threshold: 0
        for threshold in IOU_THRESHOLDS
    }

    rejected_gt_coverage_counts = {
        threshold: 0
        for threshold in IOU_THRESHOLDS
    }

    accepted_overlap_counts = {
        threshold: 0
        for threshold in IOU_THRESHOLDS
    }

    matches = {
        threshold: 0
        for threshold in IOU_THRESHOLDS
    }

    diagnostic_rows = []

    VISUALIZATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    started = time.time()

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

        accepted_candidates = localizer.localize(image)

        rejected_candidates = localizer.last_rejected_candidates
        proposal_diagnostics = localizer.last_candidate_diagnostics

        accepted_boxes = [
            bbox_to_xyxy(candidate.bbox)
            for candidate in accepted_candidates
        ]

        rejected_boxes = [
            bbox_to_xyxy(candidate.bbox)
            for candidate in rejected_candidates
        ]

        images_processed += 1
        total_gt += len(gt_boxes)

        total_raw_candidates += localizer.last_raw_candidate_count
        total_proposals += localizer.last_proposal_count
        total_accepted += len(accepted_candidates)
        total_rejected += len(rejected_candidates)

        # Standard one-to-one evaluation of accepted predictions.
        for threshold in IOU_THRESHOLDS:
            matches[threshold] += maximum_matching(
                gt_boxes,
                accepted_boxes,
                threshold,
            )

        # Diagnostic: determine whether accepted candidates overlap
        # any ground-truth plate. These are not one-to-one matches.
        for prediction in accepted_boxes:
            max_iou = maximum_iou_to_ground_truth(
                prediction,
                gt_boxes,
            )

            for threshold in IOU_THRESHOLDS:
                if max_iou >= threshold:
                    accepted_overlap_counts[threshold] += 1

        # Diagnostic: determine whether rejected candidates overlap
        # any ground-truth plate.
        for prediction in rejected_boxes:
            max_iou = maximum_iou_to_ground_truth(
                prediction,
                gt_boxes,
            )

            for threshold in IOU_THRESHOLDS:
                if max_iou >= threshold:
                    rejected_overlap_counts[threshold] += 1

        # Diagnostic: count GT plates for which at least one
        # rejected proposal had sufficient IoU.
        for threshold in IOU_THRESHOLDS:
            for gt in gt_boxes:
                if any(
                    calculate_iou(gt, rejected) >= threshold
                    for rejected in rejected_boxes
                ):
                    rejected_gt_coverage_counts[threshold] += 1

        # Save candidate-level diagnostic records.
        for diagnostic in proposal_diagnostics:
            box = diagnostic["bbox"]

            diagnostic_rows.append(
                {
                    "image_id": image_id,
                    "file_name": metadata["file_name"],
                    "proposal_index": diagnostic["proposal_index"],
                    "x": box[0],
                    "y": box[1],
                    "width": box[2],
                    "height": box[3],
                    "original_score": diagnostic["original_score"],
                    "component_count": diagnostic["component_count"],
                    "structure_score": diagnostic["structure_score"],
                    "spacing_score": diagnostic["spacing_score"],
                    "polarity": diagnostic["polarity"],
                    "accepted": diagnostic["accepted"],
                    "rejection_reason": diagnostic["rejection_reason"] or "",

                    "normal_component_count": diagnostic["normal_component_count"],
                    "normal_accepted": diagnostic["normal_accepted"],
                    "normal_structure_score": diagnostic["normal_structure_score"],
                    "normal_height_cv": diagnostic["normal_height_cv"],
                    "normal_centerline_deviation": diagnostic["normal_centerline_deviation"],
                    "normal_gap_cv": diagnostic["normal_gap_cv"],
                    "normal_spacing_score": diagnostic["normal_spacing_score"],
                    "normal_horizontal_coverage": diagnostic["normal_horizontal_coverage"],
                    "normal_rejection_reason": diagnostic["normal_rejection_reason"],

                    "inverse_component_count": diagnostic["inverse_component_count"],
                    "inverse_accepted": diagnostic["inverse_accepted"],
                    "inverse_structure_score": diagnostic["inverse_structure_score"],
                    "inverse_height_cv": diagnostic["inverse_height_cv"],
                    "inverse_centerline_deviation": diagnostic["inverse_centerline_deviation"],
                    "inverse_gap_cv": diagnostic["inverse_gap_cv"],
                    "inverse_spacing_score": diagnostic["inverse_spacing_score"],
                    "inverse_horizontal_coverage": diagnostic["inverse_horizontal_coverage"],
                    "inverse_rejection_reason": diagnostic["inverse_rejection_reason"],

                    "max_iou_to_ground_truth": maximum_iou_to_ground_truth(
                        bbox_to_xyxy(box),
                        gt_boxes,
                    ),
                }
            )

        if (
            visualization_count < MAX_VISUALIZATIONS
            and gt_boxes
        ):
            output_path = (
                VISUALIZATION_DIR
                / f"{image_id}_{Path(metadata['file_name']).stem}.jpg"
            )

            save_visualization(
                image,
                gt_boxes,
                accepted_boxes,
                rejected_boxes,
                output_path,
            )

            visualization_count += 1

        if position % 200 == 0:
            print(
                f"V6-G: {position}/{len(images)} "
                f"| proposals={total_proposals} "
                f"| accepted={total_accepted} "
                f"| rejected={total_rejected} "
                f"| elapsed={time.time() - started:.1f}s"
            )

    results = {
        "version": "V6-G-DIAGNOSTICS",
        "images_processed": images_processed,
        "unreadable_images": unreadable_images,
        "ground_truth": total_gt,
        "raw_candidates": total_raw_candidates,
        "v6c_proposals": total_proposals,
        "accepted_predictions": total_accepted,
        "rejected_proposals": total_rejected,
        "visualizations": visualization_count,
    }

    for threshold in IOU_THRESHOLDS:
        suffix = str(threshold).replace(".", "_")

        tp = matches[threshold]
        fp = total_accepted - tp
        fn = total_gt - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        results[f"tp_{suffix}"] = tp
        results[f"fp_{suffix}"] = fp
        results[f"fn_{suffix}"] = fn
        results[f"precision_{suffix}"] = precision
        results[f"recall_{suffix}"] = recall
        results[f"f1_{suffix}"] = f1

        results[f"accepted_candidates_overlapping_gt_{suffix}"] = (
            accepted_overlap_counts[threshold]
        )

        results[f"rejected_candidates_overlapping_gt_{suffix}"] = (
            rejected_overlap_counts[threshold]
        )

        results[f"gt_plates_with_rejected_overlap_{suffix}"] = (
            rejected_gt_coverage_counts[threshold]
        )

    results["duration_seconds"] = round(
        time.time() - started,
        2,
    )

    print("\n" + "=" * 60)
    print("V6-G DIAGNOSTIC EVALUATION RESULTS")
    print("=" * 60)

    print("Images processed:", images_processed)
    print("Unreadable images:", unreadable_images)
    print("Ground-truth plates:", total_gt)
    print("Raw candidates:", total_raw_candidates)
    print("V6-C proposals:", total_proposals)
    print("Accepted predictions:", total_accepted)
    print("Rejected proposals:", total_rejected)
    print("Visualizations:", visualization_count)

    for threshold in IOU_THRESHOLDS:
        suffix = str(threshold).replace(".", "_")

        print(f"\nIoU {threshold:.2f}")
        print("TP:", results[f"tp_{suffix}"])
        print("FP:", results[f"fp_{suffix}"])
        print("FN:", results[f"fn_{suffix}"])
        print("Precision:", round(results[f"precision_{suffix}"], 4))
        print("Recall:", round(results[f"recall_{suffix}"], 4))
        print("F1:", round(results[f"f1_{suffix}"], 4))

        print(
            "Accepted candidates overlapping GT:",
            accepted_overlap_counts[threshold],
        )

        print(
            "Rejected candidates overlapping GT:",
            rejected_overlap_counts[threshold],
        )

        print(
            "GT plates with at least one rejected overlap:",
            rejected_gt_coverage_counts[threshold],
        )

    print("\nDuration:", results["duration_seconds"], "seconds")

    return results, diagnostic_rows


def save_results(results, diagnostic_rows):
    with open(
        CSV_FILE,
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

    with open(
        JSON_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=4,
        )

    diagnostic_fields = [
        "image_id",
        "file_name",
        "proposal_index",
        "x",
        "y",
        "width",
        "height",
        "original_score",
        "component_count",
        "structure_score",
        "spacing_score",
        "polarity",
        "accepted",
        "rejection_reason",
        "normal_component_count",
        "normal_accepted",
        "normal_structure_score",
        "normal_height_cv",
        "normal_centerline_deviation",
        "normal_gap_cv",
        "normal_spacing_score",
        "normal_horizontal_coverage",
        "normal_rejection_reason",
        "inverse_component_count",
        "inverse_accepted",
        "inverse_structure_score",
        "inverse_height_cv",
        "inverse_centerline_deviation",
        "inverse_gap_cv",
        "inverse_spacing_score",
        "inverse_horizontal_coverage",
        "inverse_rejection_reason",
        "max_iou_to_ground_truth",
    ]

    with open(
        DIAGNOSTICS_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=diagnostic_fields,
        )
        writer.writeheader()
        writer.writerows(diagnostic_rows)


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(ANNOTATION_FILE)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    images, ground_truth = load_dataset()

    print("V6-G DIAGNOSTIC SINGLE-CONFIGURATION EVALUATION")
    print("=" * 60)
    print("Image directory:", IMAGE_DIR)
    print("Annotation file:", ANNOTATION_FILE)
    print("Images:", len(images))
    print(
        "Ground-truth plates:",
        sum(len(boxes) for boxes in ground_truth.values()),
    )
    print("IoU thresholds:", IOU_THRESHOLDS)

    results, diagnostic_rows = evaluate_v6g_diagnostics(
        images,
        ground_truth,
    )

    save_results(
        results,
        diagnostic_rows,
    )

    print("\n" + "=" * 60)
    print("V6-G DIAGNOSTIC EVALUATION COMPLETE")
    print("=" * 60)
    print("CSV report:", CSV_FILE)
    print("JSON report:", JSON_FILE)
    print("Candidate diagnostics:", DIAGNOSTICS_FILE)
    print("Visualizations:", VISUALIZATION_DIR)


if __name__ == "__main__":
    main()
