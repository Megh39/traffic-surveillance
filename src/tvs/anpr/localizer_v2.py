
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PlateCandidate:
    """
    Represents one possible number plate.

    bbox:
        Axis-aligned bounding box (x, y, width, height).

    rotated_box:
        Four corner coordinates of the rotated rectangle.

    angle:
        Estimated plate orientation in degrees.
    """

    bbox: Tuple[int, int, int, int]
    score: float
    aspect_ratio: float
    edge_density: float
    rotated_box: Optional[np.ndarray] = None
    angle: float = 0.0


class PlateLocalizerV2:

    def __init__(
        self,
        min_area_ratio: float = 0.00005,
        max_area_ratio: float = 0.15,
        min_dimension: int = 12,
        nms_threshold: float = 0.35,
        max_candidates: int = 30,
    ):
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.min_dimension = min_dimension
        self.nms_threshold = nms_threshold
        self.max_candidates = max_candidates

    @staticmethod
    def _prepare_image(image):

        if not isinstance(image, np.ndarray):
            raise TypeError("Input image must be a NumPy array.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 2:
            return image

        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        raise ValueError("Unsupported image format.")

    @staticmethod
    def _calculate_iou(box_a, box_b):

        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        x1 = max(ax, bx)
        y1 = max(ay, by)

        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        union = (
            aw * ah +
            bw * bh -
            intersection
        )

        return intersection / union if union > 0 else 0.0

    def _remove_duplicates(self, candidates):

        candidates.sort(
            key=lambda candidate: candidate.score,
            reverse=True,
        )

        selected = []

        for candidate in candidates:

            duplicate = any(
                self._calculate_iou(
                    candidate.bbox,
                    existing.bbox,
                ) > self.nms_threshold
                for existing in selected
            )

            if not duplicate:
                selected.append(candidate)

            if len(selected) >= self.max_candidates:
                break

        return selected

    @staticmethod
    def _calculate_aspect_score(aspect_ratio):

        # Single-line plates generally have a wider shape.
        single_line_score = np.exp(
            -abs(np.log(aspect_ratio / 4.2))
        )

        # Two-line plates are usually more compact.
        two_line_score = np.exp(
            -abs(np.log(aspect_ratio / 1.8))
        )

        return max(
            single_line_score,
            two_line_score,
        )

    def localize(self, image):

        gray = self._prepare_image(image)

        image_height, image_width = gray.shape
        image_area = image_width * image_height

        # Stage 1: Improve local contrast.
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        enhanced = clahe.apply(gray)

        # Stage 2: Reduce noise while preserving edges.
        blurred = cv2.bilateralFilter(
            enhanced,
            7,
            50,
            50,
        )

        # Stage 3: Detect edges using two thresholds.
        edges_low = cv2.Canny(
            blurred,
            40,
            120,
        )

        edges_high = cv2.Canny(
            blurred,
            80,
            200,
        )

        combined_edges = cv2.bitwise_or(
            edges_low,
            edges_high,
        )

        # Stage 4: Adaptive thresholding.
        adaptive = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            10,
        )

        # Combine edge and local contrast information.
        combined = cv2.bitwise_or(
            combined_edges,
            adaptive,
        )

        # Stage 5: Generate candidates at multiple scales.
        candidates = []

        kernel_sizes = [
            (5, 3),
            (9, 3),
            (15, 5),
        ]

        for kernel_size in kernel_sizes:

            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                kernel_size,
            )

            grouped = cv2.morphologyEx(
                combined,
                cv2.MORPH_CLOSE,
                kernel,
            )

            contours, _ = cv2.findContours(
                grouped,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for contour in contours:

                if len(contour) < 4:
                    continue

                rotated_rect = cv2.minAreaRect(contour)

                center, dimensions, angle = rotated_rect

                width, height = dimensions

                if width <= 0 or height <= 0:
                    continue

                # Normalize the rectangle so width is its longer side.
                if width < height:
                    width, height = height, width
                    angle += 90.0

                area = width * height
                area_ratio = area / image_area

                if width < self.min_dimension:
                    continue

                if height < self.min_dimension:
                    continue

                if not (
                    self.min_area_ratio
                    <= area_ratio
                    <= self.max_area_ratio
                ):
                    continue

                aspect_ratio = width / height

                # Broad geometric range. Scoring ranks candidates later.
                if not (1.15 <= aspect_ratio <= 7.0):
                    continue

                corners = cv2.boxPoints(
                    (
                        center,
                        (width, height),
                        angle,
                    )
                )

                corners = np.int32(corners)

                x, y, box_width, box_height = cv2.boundingRect(
                    corners
                )

                # Clamp coordinates to image boundaries.
                x1 = max(0, x)
                y1 = max(0, y)

                x2 = min(image_width, x + box_width)
                y2 = min(image_height, y + box_height)

                if x2 <= x1 or y2 <= y1:
                    continue

                bbox = (
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1,
                )

                # Measure edge activity inside the candidate.
                roi = combined_edges[
                    y1:y2,
                    x1:x2,
                ]

                edge_density = (
                    np.count_nonzero(roi) / roi.size
                    if roi.size > 0
                    else 0.0
                )

                aspect_score = self._calculate_aspect_score(
                    aspect_ratio
                )

                # Heuristic ranking score, not a probability.
                density_score = min(
                    edge_density / 0.35,
                    1.0,
                )

                score = (
                    0.70 * aspect_score +
                    0.30 * density_score
                )

                candidates.append(
                    PlateCandidate(
                        bbox=bbox,
                        score=float(score),
                        aspect_ratio=float(aspect_ratio),
                        edge_density=float(edge_density),
                        rotated_box=corners,
                        angle=float(angle),
                    )
                )

        return self._remove_duplicates(candidates)
