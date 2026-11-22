
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class PlateCandidate:
    bbox: Tuple[int, int, int, int]
    score: float
    aspect_ratio: float
    edge_density: float
    rotated_box: Optional[np.ndarray] = None
    angle: float = 0.0
    vertical_activity: float = 0.0
    rectangularity: float = 0.0


class PlateLocalizerV3:

    def __init__(
        self,
        min_width_ratio: float = 0.025,
        min_height_ratio: float = 0.006,
        min_area_ratio: float = 0.0001,
        max_area_ratio: float = 0.12,
        nms_threshold: float = 0.30,
        max_candidates: int = 30,
    ):
        self.min_width_ratio = min_width_ratio
        self.min_height_ratio = min_height_ratio
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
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

        union = aw * ah + bw * bh - intersection

        return intersection / union if union > 0 else 0.0

    def _remove_duplicates(self, candidates):

        candidates.sort(
            key=lambda item: item.score,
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
    def _aspect_score(aspect_ratio):

        single_line = np.exp(
            -abs(np.log(aspect_ratio / 4.2))
        )

        two_line = np.exp(
            -abs(np.log(aspect_ratio / 1.8))
        )

        return float(max(single_line, two_line))

    @staticmethod
    def _vertical_activity(roi):

        if roi.size == 0:
            return 0.0

        # Count edge pixels in each column.
        column_activity = np.count_nonzero(
            roi,
            axis=0,
        ).astype(np.float32)

        if column_activity.size < 3:
            return 0.0

        # Normalize activity so candidate size has less influence.
        maximum = float(column_activity.max())

        if maximum == 0:
            return 0.0

        normalized = column_activity / maximum

        # Count columns containing meaningful edge activity.
        active_columns = np.count_nonzero(
            normalized > 0.20
        )

        return float(
            active_columns / column_activity.size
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

        # Stage 2: Reduce noise while retaining useful edges.
        blurred = cv2.GaussianBlur(
            enhanced,
            (5, 5),
            0,
        )

        # Stage 3: Highlight dark character strokes.
        blackhat_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(15, image_width // 80),
                max(5, image_height // 300),
            ),
        )

        blackhat = cv2.morphologyEx(
            blurred,
            cv2.MORPH_BLACKHAT,
            blackhat_kernel,
        )

        # Stage 4: Emphasize horizontal arrangements of vertical strokes.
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

        _, gradient_mask = cv2.threshold(
            gradient,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        # Stage 5: Generate independent edge and adaptive masks.
        canny_mask = cv2.Canny(
            blurred,
            50,
            150,
        )

        adaptive_mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            10,
        )

        # Do not OR all masks together.
        # Each mask generates candidates independently.
        candidate_sources = [
            gradient_mask,
            canny_mask,
            adaptive_mask,
        ]

        # Multiple horizontal grouping scales.
        kernel_sizes = [
            (
                max(15, image_width // 40),
                max(3, image_height // 240),
            ),
            (
                max(25, image_width // 25),
                max(5, image_height // 180),
            ),
            (
                max(35, image_width // 16),
                max(5, image_height // 140),
            ),
        ]

        candidates = []

        for source_mask in candidate_sources:

            for kernel_size in kernel_sizes:

                kernel = cv2.getStructuringElement(
                    cv2.MORPH_RECT,
                    kernel_size,
                )

                grouped = cv2.morphologyEx(
                    source_mask,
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

                    # Normalize so width represents the longer side.
                    if width < height:
                        width, height = height, width
                        angle += 90.0

                    area = width * height
                    area_ratio = area / image_area

                    if not (
                        self.min_area_ratio
                        <= area_ratio
                        <= self.max_area_ratio
                    ):
                        continue

                    if width / image_width < self.min_width_ratio:
                        continue

                    if height / image_height < self.min_height_ratio:
                        continue

                    aspect_ratio = width / height

                    if not (1.2 <= aspect_ratio <= 7.0):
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

                    # Measure edge activity within the candidate.
                    roi = canny_mask[y1:y2, x1:x2]

                    edge_density = (
                        np.count_nonzero(roi) / roi.size
                        if roi.size > 0
                        else 0.0
                    )

                    vertical_activity = self._vertical_activity(
                        roi
                    )

                    # Rectangularity compares contour area with
                    # the area of its rotated enclosing rectangle.
                    contour_area = cv2.contourArea(contour)

                    rectangularity = min(
                        contour_area / area,
                        1.0,
                    )

                    aspect_score = self._aspect_score(
                        aspect_ratio
                    )

                    density_score = min(
                        edge_density / 0.30,
                        1.0,
                    )

                    # These are ranking features, not probabilities.
                    score = (
                        0.45 * aspect_score
                        + 0.25 * density_score
                        + 0.20 * vertical_activity
                        + 0.10 * rectangularity
                    )

                    candidates.append(
                        PlateCandidate(
                            bbox=bbox,
                            score=float(score),
                            aspect_ratio=float(aspect_ratio),
                            edge_density=float(edge_density),
                            rotated_box=corners,
                            angle=float(angle),
                            vertical_activity=float(vertical_activity),
                            rectangularity=float(rectangularity),
                        )
                    )

        return self._remove_duplicates(candidates)
