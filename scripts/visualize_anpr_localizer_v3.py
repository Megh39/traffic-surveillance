
import argparse
from pathlib import Path

import cv2

from tvs.anpr.localizer_v3 import PlateLocalizerV3


def main():

    parser = argparse.ArgumentParser(
        description="Visualize ANPR Localizer V3 results."
    )

    parser.add_argument(
        "image",
        help="Path to the original input image.",
    )

    parser.add_argument(
        "--output",
        default="evaluation/anpr_localizer_v3",
        help="Output directory.",
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"OpenCV could not read the image: {image_path}"
        )

    localizer = PlateLocalizerV3()

    candidates = localizer.localize(image)

    annotated = image.copy()

    print("\nANPR LOCALIZER V3")
    print("=" * 55)
    print(f"Image: {image_path}")
    print(
        f"Dimensions: {image.shape[1]} x {image.shape[0]}"
    )
    print(f"Candidates detected: {len(candidates)}\n")

    for index, candidate in enumerate(candidates, start=1):

        x, y, width, height = candidate.bbox

        if candidate.rotated_box is not None:
            cv2.polylines(
                annotated,
                [candidate.rotated_box],
                True,
                (0, 255, 0),
                3,
            )

        cv2.putText(
            annotated,
            f"C{index}: {candidate.score:.2f}",
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

        print(f"Candidate {index}")
        print(f"  Bounding box: {candidate.bbox}")
        print(f"  Aspect ratio: {candidate.aspect_ratio:.2f}")
        print(f"  Edge density: {candidate.edge_density:.3f}")
        print(f"  Vertical activity: {candidate.vertical_activity:.3f}")
        print(f"  Rectangularity: {candidate.rectangularity:.3f}")
        print(f"  Angle: {candidate.angle:.2f}")
        print(f"  Score: {candidate.score:.3f}\n")

    output_dir = Path(args.output)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / f"{image_path.stem}_v3_result.jpg"
    )

    success = cv2.imwrite(
        str(output_path),
        annotated,
    )

    if not success:
        raise RuntimeError(
            f"Could not save output: {output_path}"
        )

    print(f"Result saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
