
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class PlateCandidate:
    bbox: Tuple[int, int, int, int]
    score: float
    aspect_ratio: float
    edge_density: float


class PlateLocalizerV5A:
    """
    Experimental orientation-tolerant traditional plate localizer.

    V5-A changes:
    - Uses horizontal and vertical Sobel gradients together.
    - Applies morphological closing at multiple orientations.
    - Uses broader candidate geometry limits for rotated plates.
    - Keeps axis-aligned output boxes for compatibility with evaluation.
    """

    def __init__(
        self,
        min_width: int = 25,
        min_height: int = 10,
        min_area_ratio: float = 0.0001,
        max_area_ratio: float = 0.15,
        nms_threshold: float = 0.35,
        max_candidates: int = 40,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.nms_threshold = nms_threshold
        self.max_candidates = max_candidates

    @staticmethod
    def _prepare_image(image):
        if image is None:
            raise ValueError("Input image is None")

        if len(image.shape) == 2:
            return image

        if len(image.shape) == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        if len(image.shape) == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        raise ValueError(
            f"Unsupported image shape: {image.shape}"
        )

    @staticmethod
    def _make_directional_kernel(width, height, angle):
        base = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (width, height),
        )

        diagonal_size = int(
            np.ceil(np.sqrt(width * width + height * height))
        )

        canvas = np.zeros(
            (diagonal_size, diagonal_size),
            dtype=np.uint8,
        )

        y_offset = (diagonal_size - height) // 2
        x_offset = (diagonal_size - width) // 2

        canvas[
            y_offset:y_offset + height,
            x_offset:x_offset + width,
        ] = base

        center = (
            (diagonal_size - 1) / 2.0,
            (diagonal_size - 1) / 2.0,
        )

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0,
        )

        rotated = cv2.warpAffine(
            canvas,
            matrix,
            (diagonal_size, diagonal_size),
            flags=cv2.INTER_NEAREST,
        )

        return (rotated > 0).astype(np.uint8)

    @staticmethod
    def _calculate_iou(box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        ax2 = ax + aw
        ay2 = ay + ah
        bx2 = bx + bw
        by2 = by + bh

        ix1 = max(ax, bx)
        iy1 = max(ay, by)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = (
            max(0, ix2 - ix1) *
            max(0, iy2 - iy1)
        )

        area_a = aw * ah
        area_b = bw * bh
        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0

    def _remove_duplicates(self, candidates):
        candidates = sorted(
            candidates,
            key=lambda item: item.score,
            reverse=True,
        )

        selected = []

        for candidate in candidates:
            duplicate = False

            for existing in selected:
                iou = self._calculate_iou(
                    candidate.bbox,
                    existing.bbox,
                )

                if iou >= self.nms_threshold:
                    duplicate = True
                    break

            if not duplicate:
                selected.append(candidate)

            if len(selected) >= self.max_candidates:
                break

        return selected

    def localize(self, image) -> List[PlateCandidate]:
        gray = self._prepare_image(image)

        image_height, image_width = gray.shape[:2]
        image_area = image_width * image_height

        if image_width < 2 or image_height < 2:
            return []

        gray = cv2.GaussianBlur(
            gray,
            (5, 5),
            0,
        )

        # Blackhat emphasizes dark characters and regions
        # against a brighter plate background.
        blackhat_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(15, image_width // 30),
                max(5, image_height // 120),
            ),
        )

        blackhat = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            blackhat_kernel,
        )

        # Combine horizontal and vertical gradients.
        grad_x = cv2.Sobel(
            blackhat,
            cv2.CV_32F,
            1,
            0,
            ksize=3,
        )

        grad_y = cv2.Sobel(
            blackhat,
            cv2.CV_32F,
            0,
            1,
            ksize=3,
        )

        magnitude = cv2.magnitude(
            grad_x,
            grad_y,
        )

        magnitude = cv2.convertScaleAbs(magnitude)

        magnitude = cv2.GaussianBlur(
            magnitude,
            (5, 5),
            0,
        )

        _, binary = cv2.threshold(
            magnitude,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        # Join plate-like regions at several orientations.
        base_width = max(15, image_width // 40)
        base_height = max(3, image_height // 180)

        angles = [
            -75, -60, -45, -30, -15,
            0,
            15, 30, 45, 60, 75,
        ]

        combined = np.zeros_like(binary)

        for angle in angles:
            kernel = self._make_directional_kernel(
                base_width,
                base_height,
                angle,
            )

            closed = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                kernel,
            )

            combined = cv2.bitwise_or(
                combined,
                closed,
            )

        cleanup_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (3, 3),
        )

        combined = cv2.morphologyEx(
            combined,
            cv2.MORPH_OPEN,
            cleanup_kernel,
        )

        contours, _ = cv2.findContours(
            combined,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []

        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)

            if width < self.min_width:
                continue

            if height < self.min_height:
                continue

            area = width * height
            area_ratio = area / image_area

            if area_ratio < self.min_area_ratio:
                continue

            if area_ratio > self.max_area_ratio:
                continue

            aspect_ratio = width / max(height, 1)

            # A rotated plate's axis-aligned bounding box
            # can have a lower aspect ratio than its true shape.
            if aspect_ratio < 1.0 or aspect_ratio > 8.0:
                continue

            # Extract the candidate region.
            roi = binary[y:y + height, x:x + width]

            if roi.size == 0:
                continue

            edge_density = (
                cv2.countNonZero(roi) / float(roi.size)
            )

            # Reject regions with almost no edge information.
            if edge_density < 0.015:
                continue

            # Score proximity to common single-line and
            # two-line plate aspect ratios.
            single_line_score = np.exp(
                -abs(np.log(aspect_ratio / 4.2))
            )

            two_line_score = np.exp(
                -abs(np.log(aspect_ratio / 1.8))
            )

            aspect_score = max(
                single_line_score,
                two_line_score,
            )

            density_score = min(
                edge_density / 0.5,
                1.0,
            )

            score = (
                0.75 * aspect_score +
                0.25 * density_score
            )

            # Moderate padding; avoid excessive expansion.
            pad_x = int(width * 0.08)
            pad_y = int(height * 0.15)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(
                image_width,
                x + width + pad_x,
            )
            y2 = min(
                image_height,
                y + height + pad_y,
            )

            final_width = x2 - x1
            final_height = y2 - y1

            if final_width < self.min_width:
                continue

            if final_height < self.min_height:
                continue

            candidates.append(
                PlateCandidate(
                    bbox=(
                        int(x1),
                        int(y1),
                        int(final_width),
                        int(final_height),
                    ),
                    score=float(score),
                    aspect_ratio=float(aspect_ratio),
                    edge_density=float(edge_density),
                )
            )

        return self._remove_duplicates(candidates)
