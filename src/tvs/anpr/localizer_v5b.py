
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from tvs.anpr.localizer_v4 import PlateLocalizerV4, PlateCandidate


class PlateLocalizerV5B:
    """
    V5-B: V4 localization + character-structure verification.

    V4 remains unchanged.
    Candidate verification uses connected components and
    foreground character-like structures.
    """

    def __init__(
        self,
        min_character_components: int = 2,
        max_character_components: int = 15,
        min_structure_score: float = 0.15,
    ):
        self.base_localizer = PlateLocalizerV4()

        self.min_character_components = min_character_components
        self.max_character_components = max_character_components
        self.min_structure_score = min_structure_score

    @staticmethod
    def _prepare_crop(image, bbox):
        x, y, width, height = bbox

        image_height, image_width = image.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(image_width, x + width)
        y2 = min(image_height, y + height)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        if len(crop.shape) == 3:
            crop = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY,
            )

        return crop

    @staticmethod
    def _count_character_components(binary):
        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8,
            )
        )

        image_height, image_width = binary.shape

        valid_components = []

        for index in range(1, count):
            x, y, width, height, area = stats[index]

            height_ratio = height / max(image_height, 1)
            width_ratio = width / max(image_width, 1)
            area_ratio = area / max(
                image_height * image_width,
                1,
            )

            if not (0.25 <= height_ratio <= 0.98):
                continue

            if not (0.015 <= width_ratio <= 0.35):
                continue

            if area_ratio < 0.002:
                continue

            if area_ratio > 0.35:
                continue

            valid_components.append(
                (x, y, width, height, area)
            )

        return valid_components

    def _analyze_structure(self, crop):
        if crop is None or crop.size == 0:
            return 0.0, 0

        height, width = crop.shape

        if width < 15 or height < 8:
            return 0.0, 0

        # Resize for more stable component analysis.
        scale = max(1.0, 100.0 / height)

        resized = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

        resized = cv2.GaussianBlur(
            resized,
            (3, 3),
            0,
        )

        # Evaluate both foreground polarities.
        _, binary_normal = cv2.threshold(
            resized,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        _, binary_inverse = cv2.threshold(
            resized,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )

        normal_components = self._count_character_components(
            binary_normal
        )

        inverse_components = self._count_character_components(
            binary_inverse
        )

        components = (
            normal_components
            if len(normal_components) >= len(inverse_components)
            else inverse_components
        )

        component_count = len(components)

        if component_count == 0:
            return 0.0, 0

        # Character components should occupy a reasonable
        # portion of the candidate width.
        centers = sorted(
            x + width // 2
            for x, y, width, height, area in components
        )

        if len(centers) >= 2:
            gaps = [
                centers[index + 1] - centers[index]
                for index in range(len(centers) - 1)
            ]

            mean_gap = float(np.mean(gaps))
            gap_consistency = (
                1.0 / (1.0 + np.std(gaps) / max(mean_gap, 1.0))
            )
        else:
            gap_consistency = 0.0

        count_score = min(component_count / 6.0, 1.0)

        structure_score = (
            0.75 * count_score +
            0.25 * gap_consistency
        )

        return float(structure_score), component_count

    def localize(self, image) -> List[PlateCandidate]:
        candidates = self.base_localizer.localize(image)

        verified_candidates = []

        for candidate in candidates:
            crop = self._prepare_crop(
                image,
                candidate.bbox,
            )

            structure_score, component_count = (
                self._analyze_structure(crop)
            )

            if component_count < self.min_character_components:
                continue

            if component_count > self.max_character_components:
                continue

            if structure_score < self.min_structure_score:
                continue

            combined_score = (
                0.70 * candidate.score +
                0.30 * structure_score
            )

            verified_candidates.append(
                PlateCandidate(
                    bbox=candidate.bbox,
                    score=float(combined_score),
                    aspect_ratio=candidate.aspect_ratio,
                    edge_density=candidate.edge_density,
                )
            )

        verified_candidates.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        return verified_candidates
