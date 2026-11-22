
import argparse
from pathlib import Path

import cv2

from tvs.anpr.localizer_v4 import PlateLocalizerV4


def main():
    parser = argparse.ArgumentParser(
        description="Visualize custom ANPR plate localization."
    )

    parser.add_argument(
        "image",
        help="Path to the input image.",
    )

    parser.add_argument(
        "--output",
        default="anpr_localization_result.jpg",
        help="Path for the annotated output image.",
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"OpenCV could not read the image: {image_path}"
        )

    localizer = PlateLocalizerV4()

    candidates = localizer.localize(image)

    annotated = image.copy()

    print(f"\nImage: {image_path}")
    print(f"Image dimensions: {image.shape[1]} x {image.shape[0]}")
    print(f"Candidates detected: {len(candidates)}\n")

    for index, candidate in enumerate(candidates, start=1):

        x, y, width, height = candidate.bbox

        cv2.rectangle(
            annotated,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Candidate {index}: {candidate.score:.2f}",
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
        print(f"  Ranking score: {candidate.score:.3f}\n")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(str(output_path), annotated)

    if not success:
        raise RuntimeError(
            f"Could not save output image: {output_path}"
        )

    print(f"Annotated image saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
