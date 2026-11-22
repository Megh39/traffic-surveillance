
import argparse
import csv
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2

from tvs.anpr.localizer import PlateLocalizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET = PROJECT_ROOT / "data" / "Indian Number Plates Dataset"
DEFAULT_ANNOTATIONS = DEFAULT_DATASET / "Annotations"
DEFAULT_IMAGES = DEFAULT_DATASET / "Indian_Number_Plates"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "reports" / "anpr_localizer"


def calculate_iou(box_a, box_b):
    """
    Calculate Intersection over Union for two xywh bounding boxes.

    Each box is represented as:
        (x, y, width, height)
    """

    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)

    intersection = intersection_width * intersection_height

    area_a = aw * ah
    area_b = bw * bh

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def read_annotation(xml_path):
    """
    Read a Pascal VOC XML file.

    Returns:
        image filename
        list of ground-truth bounding boxes
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename_element = root.find("filename")

    if filename_element is None or not filename_element.text:
        raise ValueError(
            f"Missing image filename in annotation: {xml_path}"
        )

    filename = filename_element.text.strip()
    ground_truth = []

    for obj in root.findall("object"):

        name_element = obj.find("name")

        if name_element is None:
            continue

        if name_element.text != "number_plate":
            continue

        bbox = obj.find("bndbox")

        if bbox is None:
            continue

        xmin = float(bbox.findtext("xmin"))
        ymin = float(bbox.findtext("ymin"))
        xmax = float(bbox.findtext("xmax"))
        ymax = float(bbox.findtext("ymax"))

        width = xmax - xmin
        height = ymax - ymin

        if width <= 0 or height <= 0:
            continue

        ground_truth.append(
            (xmin, ymin, width, height)
        )

    return filename, ground_truth


def find_images(image_directory):
    """
    Index image files recursively by filename.
    """

    supported_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    image_index = defaultdict(list)

    for path in image_directory.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in supported_extensions:
            continue

        image_index[path.name.lower()].append(path)

    return image_index


def match_predictions(ground_truth, predictions, threshold):
    """
    Perform one-to-one matching between ground-truth boxes
    and predictions.

    Uses an augmenting-path matching algorithm to maximize
    the number of matches above the IoU threshold.
    """

    if not ground_truth or not predictions:
        return {}

    iou_matrix = []

    for gt_box in ground_truth:

        row = [
            calculate_iou(gt_box, pred_box)
            for pred_box in predictions
        ]

        iou_matrix.append(row)

    # Process ground-truth boxes with their strongest matches first.
    gt_order = sorted(
        range(len(ground_truth)),
        key=lambda index: max(iou_matrix[index], default=0.0),
        reverse=True,
    )

    # Maps prediction index to its assigned ground-truth index.
    prediction_matches = {}

    def assign(gt_index, visited_predictions):

        prediction_order = sorted(
            range(len(predictions)),
            key=lambda pred_index: iou_matrix[gt_index][pred_index],
            reverse=True,
        )

        for pred_index in prediction_order:

            iou = iou_matrix[gt_index][pred_index]

            if iou < threshold:
                continue

            if pred_index in visited_predictions:
                continue

            visited_predictions.add(pred_index)

            if (
                pred_index not in prediction_matches
                or assign(
                    prediction_matches[pred_index],
                    visited_predictions,
                )
            ):
                prediction_matches[pred_index] = gt_index
                return True

        return False

    for gt_index in gt_order:
        assign(gt_index, set())

    # Convert to ground-truth index -> prediction index.
    return {
        gt_index: pred_index
        for pred_index, gt_index in prediction_matches.items()
    }


def draw_results(image, ground_truth, predictions, output_path):

    annotated = image.copy()

    # Ground truth: red rectangles.
    for index, box in enumerate(ground_truth, start=1):

        x, y, width, height = box

        x1 = int(round(x))
        y1 = int(round(y))
        x2 = int(round(x + width))
        y2 = int(round(y + height))

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            3,
        )

        cv2.putText(
            annotated,
            f"GT {index}",
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    # Predictions: green rectangles.
    for index, candidate in enumerate(predictions, start=1):

        x, y, width, height = candidate.bbox

        cv2.rectangle(
            annotated,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            3,
        )

        cv2.putText(
            annotated,
            f"Pred {index} ({candidate.score:.2f})",
            (x, min(y + height + 25, image.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(output_path),
        annotated,
    )

    if not success:
        raise RuntimeError(
            f"Could not save evaluation image: {output_path}"
        )


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate custom ANPR plate localization."
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
        help="Directory containing Pascal VOC XML annotations.",
    )

    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_IMAGES,
        help="Directory containing original images.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for evaluation results.",
    )

    args = parser.parse_args()

    if not args.annotations.is_dir():
        raise FileNotFoundError(
            f"Annotation directory not found: {args.annotations}"
        )

    if not args.images.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {args.images}"
        )

    xml_files = sorted(
        args.annotations.rglob("*.xml")
    )

    if not xml_files:
        raise FileNotFoundError(
            f"No XML annotation files found in: {args.annotations}"
        )

    print("\nANPR LOCALIZATION EVALUATION")
    print("=" * 55)

    print(f"Annotation directory: {args.annotations}")
    print(f"Image directory:      {args.images}")
    print(f"Annotation files:     {len(xml_files)}")

    image_index = find_images(args.images)

    print(f"Indexed images:       {sum(len(v) for v in image_index.values())}")

    localizer = PlateLocalizer()

    thresholds = (0.50, 0.75)

    totals = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "matched_ious": [],
        }
        for threshold in thresholds
    }

    csv_rows = []

    processed_images = 0
    missing_images = []
    empty_annotations = []

    for xml_path in xml_files:

        try:
            filename, ground_truth = read_annotation(xml_path)

        except Exception as error:
            print(f"\nAnnotation error: {xml_path.name}")
            print(f"Reason: {error}")
            continue

        if not ground_truth:
            empty_annotations.append(xml_path.name)
            continue

        matching_images = image_index.get(filename.lower(), [])

        if not matching_images:
            missing_images.append(filename)
            continue

        if len(matching_images) > 1:
            print(
                f"\nWarning: Multiple images named {filename}. "
                f"Using the first match."
            )

        image_path = matching_images[0]

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"\nCould not read image: {image_path}")
            continue

        predictions = localizer.localize(image)

        processed_images += 1

        print(f"\nImage: {filename}")
        print(f"Ground-truth plates: {len(ground_truth)}")
        print(f"Predicted candidates: {len(predictions)}")

        image_result = {
            "filename": filename,
            "ground_truth": len(ground_truth),
            "predictions": len(predictions),
        }

        for threshold in thresholds:

            matches = match_predictions(
                ground_truth,
                [candidate.bbox for candidate in predictions],
                threshold,
            )

            tp = len(matches)
            fp = len(predictions) - tp
            fn = len(ground_truth) - tp

            matched_ious = [
                calculate_iou(
                    ground_truth[gt_index],
                    predictions[pred_index].bbox,
                )
                for gt_index, pred_index in matches.items()
            ]

            totals[threshold]["tp"] += tp
            totals[threshold]["fp"] += fp
            totals[threshold]["fn"] += fn
            totals[threshold]["matched_ious"].extend(matched_ious)

            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0

            image_result[f"tp_iou_{threshold}"] = tp
            image_result[f"fp_iou_{threshold}"] = fp
            image_result[f"fn_iou_{threshold}"] = fn

            print(
                f"IoU >= {threshold:.2f}: "
                f"TP={tp}, FP={fp}, FN={fn}, "
                f"Precision={precision:.3f}, "
                f"Recall={recall:.3f}"
            )

        csv_rows.append(image_result)

        draw_results(
            image,
            ground_truth,
            predictions,
            args.output / "visualizations" / f"{image_path.stem}_result.jpg",
        )

    print("\n")
    print("=" * 55)
    print("OVERALL EVALUATION RESULTS")
    print("=" * 55)

    for threshold in thresholds:

        result = totals[threshold]

        tp = result["tp"]
        fp = result["fp"]
        fn = result["fn"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        average_iou = (
            sum(result["matched_ious"]) / len(result["matched_ious"])
            if result["matched_ious"]
            else 0.0
        )

        print(f"\nIoU threshold: {threshold:.2f}")
        print(f"True positives:  {tp}")
        print(f"False positives: {fp}")
        print(f"False negatives: {fn}")
        print(f"Precision:       {precision:.4f}")
        print(f"Recall:          {recall:.4f}")
        print(f"F1-score:        {f1:.4f}")
        print(f"Average matched IoU: {average_iou:.4f}")

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = args.output / "localization_results.csv"

    if csv_rows:

        fieldnames = list(csv_rows[0].keys())

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(csv_rows)

    print("\n")
    print("=" * 55)
    print("DATASET PROCESSING SUMMARY")
    print("=" * 55)

    print(f"XML files discovered: {len(xml_files)}")
    print(f"Images processed:     {processed_images}")
    print(f"Missing images:       {len(missing_images)}")
    print(f"Empty annotations:    {len(empty_annotations)}")

    if missing_images:
        print("\nMissing image files:")
        for filename in missing_images:
            print(f"  {filename}")

    if empty_annotations:
        print("\nAnnotations without usable plate objects:")
        for filename in empty_annotations:
            print(f"  {filename}")

    print(f"\nCSV report: {csv_path.resolve()}")
    print(
        f"Visualizations: "
        f"{(args.output / 'visualizations').resolve()}"
    )


if __name__ == "__main__":
    main()
