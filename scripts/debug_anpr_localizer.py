
import argparse
from pathlib import Path

import cv2
import numpy as np

from tvs.anpr.localizer import PlateLocalizer


def prepare_stages(image):
    """
    Reproduce the current PlateLocalizer preprocessing stages
    and return each intermediate image for inspection.
    """

    gray = PlateLocalizer._prepare_image(image)

    image_height, image_width = gray.shape

    # Stage 1: Original grayscale image.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Stage 2: Black-hat transformation.
    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(15, image_width // 30), 5),
    )

    blackhat = cv2.morphologyEx(
        blurred,
        cv2.MORPH_BLACKHAT,
        blackhat_kernel,
    )

    # Stage 3: Horizontal Sobel gradient.
    gradient = cv2.Sobel(
        blackhat,
        cv2.CV_32F,
        1,
        0,
        ksize=-1,
    )

    gradient = np.abs(gradient)

    gradient = cv2.normalize(
        gradient,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    ).astype(np.uint8)

    gradient = cv2.GaussianBlur(
        gradient,
        (5, 5),
        0,
    )

    # Stage 4: Otsu thresholding.
    _, binary = cv2.threshold(
        gradient,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    # Stage 5: Compare three morphological closing kernels.

    kernel_sizes = {
        "current": (
            max(25, image_width // 12),
            max(5, image_height // 90),
        ),
        "smaller": (
            max(15, image_width // 30),
            max(3, image_height // 180),
        ),
        "smallest": (
            max(10, image_width // 40),
            max(3, image_height // 240),
        ),
    }

    results = {
        "01_grayscale.jpg": gray,
        "02_blackhat.jpg": blackhat,
        "03_sobel_gradient.jpg": gradient,
        "04_threshold.jpg": binary,
    }

    for name, kernel_size in kernel_sizes.items():

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            kernel_size,
        )

        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )

        opened = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (3, 3),
            ),
        )

        results[f"05_closing_{name}.jpg"] = opened

    return results



def main():

    parser = argparse.ArgumentParser(
        description="Debug intermediate ANPR localization stages."
    )

    parser.add_argument(
        "image",
        help="Path to the input image.",
    )

    parser.add_argument(
        "--output",
        default="evaluation/anpr_debug",
        help="Directory for diagnostic images.",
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
            f"Could not read image: {image_path}"
        )

    output_dir = Path(args.output) / image_path.stem
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_height, image_width = image.shape[:2]

    print("\nANPR LOCALIZATION DIAGNOSTICS")
    print("=" * 55)
    print(f"Image: {image_path}")
    print(f"Dimensions: {image_width} x {image_height}")

    print("\nProcessing kernel dimensions:")
    print(f"Black-hat: ({max(15, image_width // 30)}, 5)")
    print(
        "Closing: "
        f"({max(25, image_width // 12)}, "
        f"{max(5, image_height // 90)})"
    )

    stages = prepare_stages(image)

    for filename, stage in stages.items():

        output_path = output_dir / filename

        success = cv2.imwrite(
            str(output_path),
            stage,
        )

        if not success:
            raise RuntimeError(
                f"Could not save: {output_path}"
            )

        print(f"Saved: {output_path}")

    # Run the actual localizer for comparison.
    localizer = PlateLocalizer()
    candidates = localizer.localize(image)

    annotated = image.copy()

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
            0.6,
            (0, 255, 0),
            2,
        )

    result_path = output_dir / "06_final_candidates.jpg"

    cv2.imwrite(
        str(result_path),
        annotated,
    )

    print(f"\nCandidates detected: {len(candidates)}")

    for index, candidate in enumerate(candidates, start=1):
        print(
            f"Candidate {index}: "
            f"bbox={candidate.bbox}, "
            f"score={candidate.score:.3f}"
        )

    print(f"\nDiagnostic images saved in: {output_dir.resolve()}")

if __name__ == "__main__":
    main()