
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
    source: str = "blackhat_13"


class PlateLocalizerV6C:
    """
    V6-C: Single-source blackhat plate localization.

    Changes from V6-B:
        1. Uses blackhat with a 13-pixel kernel only.
        2. Reduces horizontal padding from 6% to 3%.
        3. Reduces vertical padding from 16% to 8%.

    Candidate scoring and duplicate suppression retain the V6-B
    approach for a controlled experiment.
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

        self.kernel_width = 13
        self.kernel_height = 5

        self.last_raw_candidate_count = 0
        self.last_candidate_count = 0

    @staticmethod
    def _prepare_image(image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        if image.ndim == 2:
            return image.copy()

        if image.ndim != 3:
            raise ValueError("Unsupported image dimensions.")

        if image.shape[2] == 4:
            return cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2GRAY,
            )

        if image.shape[2] == 3:
            return cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )

        raise ValueError("Unsupported image channels.")

    @staticmethod
    def _calculate_iou(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b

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

    @staticmethod
    def _containment(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b

        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection = (
            max(0, x2 - x1) *
            max(0, y2 - y1)
        )

        smaller_area = min(
            aw * ah,
            bw * bh,
        )

        return (
            intersection / smaller_area
            if smaller_area > 0
            else 0.0
        )

    def _generate_mask(self, gray: np.ndarray) -> np.ndarray:
        image_width = gray.shape[1]

        scale = min(
            2.0,
            max(1.0, image_width / 1150.0),
        )

        width = max(
            13,
            int(round(self.kernel_width * scale)),
        )

        height = max(
            3,
            int(round(self.kernel_height * scale)),
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (width, height),
        )

        blackhat = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            kernel,
        )

        blurred = cv2.GaussianBlur(
            blackhat,
            (5, 5),
            0,
        )

        _, binary = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        close_width = max(
            15,
            int(round(width * 1.5)),
        )

        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (close_width, height),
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

        return cleaned

    def _extract_candidates(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
    ) -> List[PlateCandidate]:

        image_height, image_width = gray.shape
        image_area = image_height * image_width

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []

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

            area_ratio = (
                width * height
            ) / image_area

            if not (
                self.min_area_ratio
                <= area_ratio
                <= self.max_area_ratio
            ):
                continue

            aspect_ratio = width / max(height, 1)

            if not 1.5 <= aspect_ratio <= 9.5:
                continue

            # V6-C: tighter bounding-box padding.
            pad_x = int(round(width * 0.03))
            pad_y = int(round(height * 0.08))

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

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width <= 0 or box_height <= 0:
                continue

            final_aspect = box_width / box_height

            single_line_score = np.exp(
                -abs(
                    np.log(
                        max(final_aspect, 0.01) / 4.2
                    )
                )
            )

            two_line_score = np.exp(
                -abs(
                    np.log(
                        max(final_aspect, 0.01) / 1.8
                    )
                )
            )

            aspect_score = max(
                single_line_score,
                two_line_score,
            )

            roi = gray[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            edges = cv2.Canny(
                roi,
                80,
                185,
            )

            edge_density = float(
                np.count_nonzero(edges) / edges.size
            )

            edge_score = min(
                edge_density / 0.30,
                1.0,
            )

            score = (
                0.75 * aspect_score
                + 0.25 * edge_score
            )

            candidates.append(
                PlateCandidate(
                    bbox=(
                        x1,
                        y1,
                        box_width,
                        box_height,
                    ),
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
            duplicate = False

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
                    duplicate = True
                    break

            if not duplicate:
                selected.append(candidate)

            if len(selected) >= self.max_candidates:
                break

        return selected

    def localize(
        self,
        image: np.ndarray,
    ) -> List[PlateCandidate]:

        gray = self._prepare_image(image)

        mask = self._generate_mask(gray)

        candidates = self._extract_candidates(
            gray,
            mask,
        )

        self.last_raw_candidate_count = len(candidates)

        selected = self._remove_duplicates(candidates)

        self.last_candidate_count = len(selected)

        return selected
