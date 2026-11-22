
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class PlateCandidate:
    # Bounding box format: (x, y, width, height)
    bbox: Tuple[int, int, int, int]
    score: float
    aspect_ratio: float
    edge_density: float


class PlateLocalizerV6A:
    """
    V6-A: Multi-scale blackhat and whitehat plate proposal generation.

    This version:
    - Generates proposals using multiple blackhat kernel sizes.
    - Generates proposals using multiple whitehat kernel sizes.
    - Uses horizontal morphological closing at multiple scales.
    - Combines proposals from all sources.
    - Scores candidates using aspect ratio and edge density.
    - Removes duplicates using IoU and containment suppression.

    No OCR or trained plate-detection model is used.
    """

    def __init__(
        self,
        min_width_ratio: float = 0.12,
        max_height_ratio: float = 0.25,
        min_width: int = 35,
        min_height: int = 12,
        min_area_ratio: float = 0.0001,
        max_area_ratio: float = 0.15,
        nms_threshold: float = 0.35,
        max_candidates: int = 100,
    ):
        self.min_width_ratio = min_width_ratio
        self.max_height_ratio = max_height_ratio
        self.min_width = min_width
        self.min_height = min_height
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.nms_threshold = nms_threshold
        self.max_candidates = max_candidates

        # Three horizontal scales, following the multi-scale
        # proposal-generation idea used in PlateVision.
        self.kernel_widths = (13, 25, 39)
        self.kernel_height = 5

    @staticmethod
    def _prepare_image(image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 2:
            return image.copy()

        if image.ndim != 3:
            raise ValueError("Unsupported image dimensions.")

        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        raise ValueError("Unsupported number of image channels.")

    @staticmethod
    def _calculate_iou(
        box_a: Tuple[int, int, int, int],
        box_b: Tuple[int, int, int, int],
    ) -> float:
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection_width = max(0, x2 - x1)
        intersection_height = max(0, y2 - y1)
        intersection = intersection_width * intersection_height

        area_a = aw * ah
        area_b = bw * bh
        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    @staticmethod
    def _containment(
        box_a: Tuple[int, int, int, int],
        box_b: Tuple[int, int, int, int],
    ) -> float:
        """
        Returns the intersection divided by the area of the smaller box.
        A high value means one candidate mostly contains the other.
        """
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        smaller_area = min(aw * ah, bw * bh)

        if smaller_area <= 0:
            return 0.0

        return intersection / smaller_area

    def _generate_masks(
        self,
        gray: np.ndarray,
    ) -> List[np.ndarray]:
        """
        Generate independent proposal masks from blackhat and whitehat
        transformations at multiple kernel scales.
        """
        image_height, image_width = gray.shape

        # Normalize kernel sizes for different image resolutions.
        scale = min(2.0, max(1.0, image_width / 1150.0))

        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        masks = []

        for base_width in self.kernel_widths:
            kernel_width = max(13, int(round(base_width * scale)))
            kernel_height = max(
                3,
                int(round(self.kernel_height * scale)),
            )

            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (kernel_width, kernel_height),
            )

            # Dark character strokes and structures.
            blackhat = cv2.morphologyEx(
                blur,
                cv2.MORPH_BLACKHAT,
                kernel,
            )

            # Bright structures against darker surroundings.
            whitehat = cv2.morphologyEx(
                blur,
                cv2.MORPH_TOPHAT,
                kernel,
            )

            for response in (blackhat, whitehat):
                response_blur = cv2.GaussianBlur(
                    response,
                    (5, 5),
                    0,
                )

                _, binary = cv2.threshold(
                    response_blur,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                )

                # Close horizontal gaps in plate-like structures.
                close_width = max(15, int(round(kernel_width * 1.5)))

                close_kernel = cv2.getStructuringElement(
                    cv2.MORPH_RECT,
                    (close_width, max(3, kernel_height)),
                )

                closed = cv2.morphologyEx(
                    binary,
                    cv2.MORPH_CLOSE,
                    close_kernel,
                )

                cleaned = cv2.morphologyEx(
                    closed,
                    cv2.MORPH_OPEN,
                    np.ones((3, 3), dtype=np.uint8),
                )

                masks.append(cleaned)

        return masks

    def _extract_candidates(
        self,
        gray: np.ndarray,
        masks: List[np.ndarray],
    ) -> List[PlateCandidate]:

        image_height, image_width = gray.shape
        image_area = image_height * image_width

        candidates = []

        for mask in masks:
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)

                if width < self.min_width:
                    continue

                if height < self.min_height:
                    continue

                if width / image_width < self.min_width_ratio:
                    continue

                if height / image_height > self.max_height_ratio:
                    continue

                area_ratio = (width * height) / image_area

                if area_ratio < self.min_area_ratio:
                    continue

                if area_ratio > self.max_area_ratio:
                    continue

                aspect_ratio = width / max(height, 1)

                if not 1.5 <= aspect_ratio <= 9.5:
                    continue

                # Add padding around the detected region.
                pad_x = int(round(width * 0.06))
                pad_y = int(round(height * 0.16))

                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(image_width, x + width + pad_x)
                y2 = min(image_height, y + height + pad_y)

                final_width = x2 - x1
                final_height = y2 - y1

                if final_width <= 0 or final_height <= 0:
                    continue

                final_aspect = final_width / final_height

                # Aspect score supports both common single-line
                # and two-line plate shapes.
                single_line_score = np.exp(
                    -abs(np.log(max(final_aspect, 0.01) / 4.2))
                )

                two_line_score = np.exp(
                    -abs(np.log(max(final_aspect, 0.01) / 1.8))
                )

                aspect_score = max(
                    single_line_score,
                    two_line_score,
                )

                # Measure edge density inside the candidate region.
                roi = gray[y1:y2, x1:x2]

                if roi.size == 0:
                    continue

                edges = cv2.Canny(roi, 80, 185)
                edge_density = float(
                    np.count_nonzero(edges) / edges.size
                )

                edge_score = min(edge_density / 0.30, 1.0)

                score = (
                    0.75 * aspect_score
                    + 0.25 * edge_score
                )

                candidates.append(
                    PlateCandidate(
                        bbox=(x1, y1, final_width, final_height),
                        score=float(score),
                        aspect_ratio=float(final_aspect),
                        edge_density=edge_density,
                    )
                )

        return candidates

    def _remove_duplicates(
        self,
        candidates: List[PlateCandidate],
    ) -> List[PlateCandidate]:

        candidates.sort(
            key=lambda candidate: candidate.score,
            reverse=True,
        )

        selected = []

        for candidate in candidates:
            should_keep = True

            for existing in selected:
                iou = self._calculate_iou(
                    candidate.bbox,
                    existing.bbox,
                )

                containment = self._containment(
                    candidate.bbox,
                    existing.bbox,
                )

                if (
                    iou > self.nms_threshold
                    or containment > 0.88
                ):
                    should_keep = False
                    break

            if should_keep:
                selected.append(candidate)

            if len(selected) >= self.max_candidates:
                break

        return selected

    def localize(
        self,
        image: np.ndarray,
    ) -> List[PlateCandidate]:

        gray = self._prepare_image(image)

        # Generate proposals from all blackhat/whitehat scales.
        masks = self._generate_masks(gray)

        # Extract and score proposals from the combined masks.
        candidates = self._extract_candidates(gray, masks)

        # Remove duplicate and highly overlapping proposals.
        return self._remove_duplicates(candidates)
