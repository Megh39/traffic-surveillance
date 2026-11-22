
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

from tvs.anpr.localizer_v3 import PlateLocalizerV3


def read_ground_truth(xml_path):

    root = ET.parse(xml_path).getroot()

    box = root.find(".//object/bndbox")

    if box is None:
        raise ValueError("No bounding box found in XML.")

    xmin = float(box.findtext("xmin"))
    ymin = float(box.findtext("ymin"))
    xmax = float(box.findtext("xmax"))
    ymax = float(box.findtext("ymax"))

    return (
        xmin,
        ymin,
        xmax - xmin,
        ymax - ymin,
    )


def calculate_iou(box_a, box_b):

    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)

    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    union = aw * ah + bw * bh - intersection

    return intersection / union if union > 0 else 0.0


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate ANPR Localizer V3 using XML ground truth."
    )

    parser.add_argument("image")
    parser.add_argument("annotation")

    args = parser.parse_args()

    image_path = Path(args.image)
    xml_path = Path(args.annotation)

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    ground_truth = read_ground_truth(xml_path)

    localizer = PlateLocalizerV3()

    candidates = localizer.localize(image)

    print("\nANPR LOCALIZER V3 EVALUATION")
    print("=" * 55)

    print(f"Ground truth: {ground_truth}")
    print(f"Candidates: {len(candidates)}")

    if not candidates:
        print("\nNo candidates detected.")
        return

    results = []

    for index, candidate in enumerate(candidates, start=1):

        iou = calculate_iou(
            ground_truth,
            candidate.bbox,
        )

        results.append((iou, index, candidate))

    results.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    print("\nTOP 10 CANDIDATES BY IoU")
    print("-" * 55)

    for iou, index, candidate in results[:10]:

        print(
            f"Candidate {index}: "
            f"IoU={iou:.4f}, "
            f"Score={candidate.score:.3f}, "
            f"BBox={candidate.bbox}"
        )

    best_iou, best_index, best_candidate = results[0]

    print("\nBEST MATCH")
    print("-" * 55)
    print(f"Candidate: {best_index}")
    print(f"IoU: {best_iou:.4f}")
    print(f"Ranking score: {best_candidate.score:.3f}")

    print("\nTHRESHOLD CHECKS")
    print("-" * 55)

    for threshold in (0.25, 0.50, 0.75):

        passed = any(
            iou >= threshold
            for iou, _, _ in results
        )

        print(
            f"IoU >= {threshold:.2f}: "
            f"{'PASS' if passed else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
