
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class PlateCandidate:
    # Bounding box format: (x, y, width, height)
    bbox: Tuple[int, int, int, int]
    score: float
    aspect_ratio: float
    edge_density: float
    source: str = "unknown"


class PlateLocalizerV6B:
    """
    V6-B: Diagnostic multi-scale proposal generator.

    Proposal sources:
        blackhat_13
        blackhat_25
        blackhat_39
        whitehat_13
        whitehat_25
        whitehat_39

    Modes:
        "all"             -> combine all six sources
        "blackhat"        -> combine blackhat sources
        "whitehat"        -> combine whitehat sources
        "blackhat_13"     -> one individual source
        "blackhat_25"
        "blackhat_39"
        "whitehat_13"
        "whitehat_25"
        "whitehat_39"

    Use the same evaluation script for every mode.
    """

    VALID_MODES = {
        "all",
        "blackhat",
        "whitehat",
        "blackhat_13",
        "blackhat_25",
        "blackhat_39",
        "whitehat_13",
        "whitehat_25",
        "whitehat_39",
    }

    def __init__(
        self,
        mode: str = "all",
        min_width_ratio: float = 0.12,
        max_height_ratio: float = 0.25,
        min_width: int = 35,
        min_height: int = 12,
        min_area_ratio: float = 0.0001,
        max_area_ratio: float = 0.15,
        nms_threshold: float = 0.35,
        max_candidates: int = 100,
        max_per_source: int = 100,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. "
                f"Choose from: {sorted(self.VALID_MODES)}"
            )

        self.mode = mode
        self.min_width_ratio = min_width_ratio
        self.max_height_ratio = max_height_ratio
        self.min_width = min_width
        self.min_height = min_height
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.nms_threshold = nms_threshold
        self.max_candidates = max_candidates
        self.max_per_source = max_per_source

        self.kernel_widths = (13, 25, 39)
        self.kernel_height = 5

        self.last_source_counts: Dict[str, int] = {}
        self.last_source_raw_counts: Dict[str, int] = {}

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

        raise ValueError("Unsupported image channels.")

    @staticmethod
    def _calculate_iou(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b

        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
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

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        smaller_area = min(aw * ah, bw * bh)

        return intersection / smaller_area if smaller_area > 0 else 0.0

    def _selected_sources(self) -> List[Tuple[str, str, int]]:
        sources = []

        for transform in ("blackhat", "whitehat"):
            for width in self.kernel_widths:
                name = f"{transform}_{width}"
                sources.append((name, transform, width))

        if self.mode == "all":
            return sources

        if self.mode == "blackhat":
            return [s for s in sources if s[1] == "blackhat"]

        if self.mode == "whitehat":
            return [s for s in sources if s[1] == "whitehat"]

        return [s for s in sources if s[0] == self.mode]

    def _generate_mask(
        self,
        gray: np.ndarray,
        transform: str,
        kernel_width: int,
    ) -> np.ndarray:

        image_width = gray.shape[1]
        scale = min(2.0, max(1.0, image_width / 1150.0))

        width = max(13, int(round(kernel_width * scale)))
        height = max(3, int(round(self.kernel_height * scale)))

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (width, height),
        )

        if transform == "blackhat":
            response = cv2.morphologyEx(
                gray,
                cv2.MORPH_BLACKHAT,
                kernel,
            )
        else:
            response = cv2.morphologyEx(
                gray,
                cv2.MORPH_TOPHAT,
                kernel,
            )

        response = cv2.GaussianBlur(response, (5, 5), 0)

        _, binary = cv2.threshold(
            response,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        close_width = max(15, int(round(width * 1.5)))

        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (close_width, height),
        )

        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            close_kernel,
        )

        return cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            np.ones((3, 3), dtype=np.uint8),
        )

    def _extract_from_source(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
        source_name: str,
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

            if width < self.min_width or height < self.min_height:
                continue

            if width / image_width < self.min_width_ratio:
                continue

            if height / image_height > self.max_height_ratio:
                continue

            area_ratio = (width * height) / image_area

            if not self.min_area_ratio <= area_ratio <= self.max_area_ratio:
                continue

            aspect_ratio = width / max(height, 1)

            if not 1.5 <= aspect_ratio <= 9.5:
                continue

            pad_x = int(round(width * 0.06))
            pad_y = int(round(height * 0.16))

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(image_width, x + width + pad_x)
            y2 = min(image_height, y + height + pad_y)

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width <= 0 or box_height <= 0:
                continue

            final_aspect = box_width / box_height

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

            roi = gray[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            edges = cv2.Canny(roi, 80, 185)
            edge_density = float(np.count_nonzero(edges) / edges.size)

            edge_score = min(edge_density / 0.30, 1.0)

            score = 0.75 * aspect_score + 0.25 * edge_score

            candidates.append(
                PlateCandidate(
                    bbox=(x1, y1, box_width, box_height),
                    score=float(score),
                    aspect_ratio=float(final_aspect),
                    edge_density=edge_density,
                    source=source_name,
                )
            )

        candidates.sort(
            key=lambda candidate: candidate.score,
            reverse=True,
        )

        return candidates[:self.max_per_source]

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

                if iou > self.nms_threshold or containment > 0.88:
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

        selected_sources = self._selected_sources()

        combined = []
        self.last_source_counts = {}
        self.last_source_raw_counts = {}

        for source_name, transform, width in selected_sources:
            mask = self._generate_mask(
                gray,
                transform,
                width,
            )

            candidates = self._extract_from_source(
                gray,
                mask,
                source_name,
            )

            self.last_source_raw_counts[source_name] = len(candidates)

            combined.extend(candidates)

        # Count candidates before cross-source duplicate suppression.
        self.last_source_counts = dict(
            self.last_source_raw_counts
        )

        return self._remove_duplicates(combined)
