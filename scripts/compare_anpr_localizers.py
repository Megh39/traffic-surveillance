
import csv
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2

from tvs.anpr.localizer import PlateLocalizer
from tvs.anpr.localizer_v2 import PlateLocalizerV2
from tvs.anpr.localizer_v3 import PlateLocalizerV3
from tvs.anpr.localizer_v4 import PlateLocalizerV4

ROOT = Path(__file__).resolve().parents[1]

ANNOTATIONS = ROOT / "data" / "Indian Number Plates Dataset" / "Annotations"
IMAGES = ROOT / "data" / "Indian Number Plates Dataset" / "Indian_Number_Plates"

OUTPUT = ROOT / "evaluation" / "reports" / "anpr_localizer_comparison"

THRESHOLDS = (0.25, 0.50, 0.75)


def read_ground_truth(xml_path):
    root = ET.parse(xml_path).getroot()

    filename = root.findtext("filename")

    if not filename:
        raise ValueError(f"Missing filename in {xml_path}")

    size = root.find("size")
    expected_width = None
    expected_height = None

    if size is not None:
        width_text = size.findtext("width")
        height_text = size.findtext("height")

        if width_text and height_text:
            expected_width = int(width_text)
            expected_height = int(height_text)

    boxes = []

    for obj in root.findall("object"):
        if obj.findtext("name") != "number_plate":
            continue

        element = obj.find("bndbox")

        if element is None:
            continue

        xmin = float(element.findtext("xmin"))
        ymin = float(element.findtext("ymin"))
        xmax = float(element.findtext("xmax"))
        ymax = float(element.findtext("ymax"))

        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append((xmin, ymin, xmax - xmin, ymax - ymin))

    return filename, boxes, expected_width, expected_height


def calculate_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def match_predictions(ground_truth, predictions, threshold):
    """
    Maximum-cardinality one-to-one matching.

    Each ground-truth box and each prediction can be matched at most once.
    A match is allowed only when IoU >= threshold.
    """

    matrix = [
        [calculate_iou(gt, pred) for pred in predictions]
        for gt in ground_truth
    ]

    gt_order = sorted(
        range(len(ground_truth)),
        key=lambda i: max(matrix[i], default=0.0),
        reverse=True,
    )

    prediction_matches = {}

    def assign(gt_index, visited):
        prediction_order = sorted(
            range(len(predictions)),
            key=lambda j: matrix[gt_index][j],
            reverse=True,
        )

        for pred_index in prediction_order:
            if matrix[gt_index][pred_index] < threshold:
                continue

            if pred_index in visited:
                continue

            visited.add(pred_index)

            if (
                pred_index not in prediction_matches
                or assign(prediction_matches[pred_index], visited)
            ):
                prediction_matches[pred_index] = gt_index
                return True

        return False

    for gt_index in gt_order:
        assign(gt_index, set())

    return prediction_matches


def find_images():
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    index = defaultdict(list)

    for path in IMAGES.rglob("*"):
        if path.is_file() and path.suffix.lower() in supported:
            index[path.name.lower()].append(path)

    return index


def calculate_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return precision, recall, f1


def main():
    localizers = {
        "V1": PlateLocalizer(),
        "V2": PlateLocalizerV2(),
        "V3": PlateLocalizerV3(),
        "V4": PlateLocalizerV4(),
    }

    xml_files = sorted(ANNOTATIONS.rglob("*.xml"))

    if not xml_files:
        raise FileNotFoundError(
            f"No XML annotations found: {ANNOTATIONS}"
        )

    image_index = find_images()

    # Detect duplicate annotation filenames before evaluation.
    annotation_names = defaultdict(list)

    for xml_path in xml_files:
        try:
            filename, _, _, _ = read_ground_truth(xml_path)
            annotation_names[filename.lower()].append(xml_path)
        except Exception as error:
            print(f"Annotation error: {xml_path.name}: {error}")

    duplicate_annotations = {
        name: paths
        for name, paths in annotation_names.items()
        if len(paths) > 1
    }

    if duplicate_annotations:
        details = "\n".join(
            f"{name}: {[str(path) for path in paths]}"
            for name, paths in duplicate_annotations.items()
        )
        raise RuntimeError(
            "Duplicate annotation filenames found. Resolve these first:\n"
            + details
        )

    duplicate_images = {
        name: paths
        for name, paths in image_index.items()
        if len(paths) > 1
    }

    if duplicate_images:
        details = "\n".join(
            f"{name}: {[str(path) for path in paths]}"
            for name, paths in duplicate_images.items()
        )
        raise RuntimeError(
            "Duplicate image filenames found. Resolve these first:\n"
            + details
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = 0
    processed = 0
    dimension_mismatches = 0
    unreadable = 0

    totals = {
        version: {
            threshold: {"tp": 0, "fp": 0, "fn": 0}
            for threshold in THRESHOLDS
        }
        for version in localizers
    }

    print("\nANPR LOCALIZER COMPARISON")
    print("=" * 70)
    print(f"XML files found: {len(xml_files)}")
    print(f"Images indexed:  {sum(len(v) for v in image_index.values())}")

    for xml_path in xml_files:
        try:
            (
                filename,
                ground_truth,
                expected_width,
                expected_height,
            ) = read_ground_truth(xml_path)
        except Exception as error:
            print(f"Annotation error: {xml_path.name}: {error}")
            continue

        if not ground_truth:
            continue

        matches = image_index.get(filename.lower(), [])

        if not matches:
            print(f"Missing image: {filename}")
            missing += 1
            continue

        image = cv2.imread(str(matches[0]))

        if image is None:
            print(f"Unreadable image: {filename}")
            unreadable += 1
            continue

        image_height, image_width = image.shape[:2]

        if expected_width is not None and expected_height is not None:
            if (
                image_width != expected_width
                or image_height != expected_height
            ):
                print(
                    f"Dimension mismatch: {filename} | "
                    f"XML={expected_width}x{expected_height}, "
                    f"Image={image_width}x{image_height}"
                )
                dimension_mismatches += 1
                continue

        processed += 1

        row = {
            "filename": filename,
            "ground_truth_count": len(ground_truth),
            "image_width": image_width,
            "image_height": image_height,
        }

        print(f"\n{filename}")

        for version, localizer in localizers.items():
            candidates = localizer.localize(image)

            predictions = [
                candidate.bbox
                for candidate in candidates
            ]

            best_ious = [
                max(
                    (calculate_iou(gt, pred) for pred in predictions),
                    default=0.0,
                )
                for gt in ground_truth
            ]

            mean_best_iou = (
                sum(best_ious) / len(best_ious)
                if best_ious
                else 0.0
            )

            row[f"{version}_candidates"] = len(predictions)
            row[f"{version}_mean_best_iou"] = mean_best_iou

            print(
                f"  {version}: candidates={len(predictions)}, "
                f"mean_best_IoU={mean_best_iou:.4f}"
            )

            for threshold in THRESHOLDS:
                matched = match_predictions(
                    ground_truth,
                    predictions,
                    threshold,
                )

                tp = len(matched)
                fp = len(predictions) - tp
                fn = len(ground_truth) - tp

                totals[version][threshold]["tp"] += tp
                totals[version][threshold]["fp"] += fp
                totals[version][threshold]["fn"] += fn

                row[f"{version}_tp_{threshold}"] = tp
                row[f"{version}_fp_{threshold}"] = fp
                row[f"{version}_fn_{threshold}"] = fn

        rows.append(row)

    if not rows:
        raise RuntimeError("No images could be evaluated.")

    csv_path = OUTPUT / "localizer_comparison.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n")
    print("=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)

    for version in localizers:
        print(f"\n{version}")

        for threshold in THRESHOLDS:
            result = totals[version][threshold]

            tp = result["tp"]
            fp = result["fp"]
            fn = result["fn"]

            precision, recall, f1 = calculate_metrics(tp, fp, fn)

            print(
                f"IoU >= {threshold:.2f}: "
                f"TP={tp}, FP={fp}, FN={fn}, "
                f"Precision={precision:.4f}, "
                f"Recall={recall:.4f}, "
                f"F1={f1:.4f}"
            )

    print("\nDATASET SUMMARY")
    print(f"XML files:             {len(xml_files)}")
    print(f"Images processed:      {processed}")
    print(f"Missing images:        {missing}")
    print(f"Unreadable images:     {unreadable}")
    print(f"Dimension mismatches:  {dimension_mismatches}")
    print(f"CSV report:            {csv_path.resolve()}")


if __name__ == "__main__":
    main()
