
from dataclasses import replace
from typing import List, Optional, Tuple

import cv2
import numpy as np

from tvs.anpr.localizer_v6c import (
    PlateCandidate,
    PlateLocalizerV6C,
)


class PlateLocalizerV6E:
    """
    V6-E: V6-C proposal generation + V5-B-style
    connected-component verification.

    V6-C remains unchanged.

    Diagnostics:
        last_raw_candidate_count:
            Raw proposals before V6-C duplicate suppression.

        last_proposal_count:
            Proposals returned by V6-C.

        last_candidate_count:
            Proposals accepted by V6-E verification.

        last_rejected_candidates:
            V6-C proposals rejected by V6-E.

        last_candidate_diagnostics:
            Per-proposal component counts, structure scores,
            verification decisions and rejection reasons.
    """

    def __init__(
        self,
        min_character_components: int = 2,
        max_character_components: int = 15,
        min_structure_score: float = 0.15,
        min_component_height_ratio: float = 0.25,
        max_component_height_ratio: float = 0.98,
        min_component_width_ratio: float = 0.015,
        max_component_width_ratio: float = 0.35,
        min_component_area_ratio: float = 0.002,
        max_component_area_ratio: float = 0.35,
    ):
        self.base_localizer = PlateLocalizerV6C()

        self.min_character_components = min_character_components
        self.max_character_components = max_character_components
        self.min_structure_score = min_structure_score

        self.min_component_height_ratio = min_component_height_ratio
        self.max_component_height_ratio = max_component_height_ratio
        self.min_component_width_ratio = min_component_width_ratio
        self.max_component_width_ratio = max_component_width_ratio
        self.min_component_area_ratio = min_component_area_ratio
        self.max_component_area_ratio = max_component_area_ratio

        self.last_raw_candidate_count = 0
        self.last_proposal_count = 0
        self.last_candidate_count = 0

        self.last_rejected_candidates: List[PlateCandidate] = []
        self.last_candidate_diagnostics = []

    @staticmethod
    def _prepare_crop(
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Optional[np.ndarray]:
        x, y, width, height = bbox

        image_height, image_width = image.shape[:2]

        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(image_width, int(x + width))
        y2 = min(image_height, int(y + height))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        if crop.ndim == 3:
            if crop.shape[2] == 4:
                crop = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGRA2GRAY,
                )
            elif crop.shape[2] == 3:
                crop = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2GRAY,
                )
            else:
                return None

        return crop

    def _count_character_components(
        self,
        binary: np.ndarray,
    ):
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

            if not (
                self.min_component_height_ratio
                <= height_ratio
                <= self.max_component_height_ratio
            ):
                continue

            if not (
                self.min_component_width_ratio
                <= width_ratio
                <= self.max_component_width_ratio
            ):
                continue

            if not (
                self.min_component_area_ratio
                <= area_ratio
                <= self.max_component_area_ratio
            ):
                continue

            valid_components.append(
                (int(x), int(y), int(width), int(height), int(area))
            )

        return valid_components

    @staticmethod
    def _calculate_spacing_score(components):
        if len(components) < 2:
            return 0.0

        centers = sorted(
            x + width / 2.0
            for x, y, width, height, area in components
        )

        gaps = [
            centers[index + 1] - centers[index]
            for index in range(len(centers) - 1)
        ]

        mean_gap = float(np.mean(gaps))

        if mean_gap <= 1e-6:
            return 0.0

        spacing_variation = float(
            np.std(gaps) / mean_gap
        )

        return float(
            1.0 / (1.0 + spacing_variation)
        )

    def _analyze_structure(self, crop):
        if crop is None or crop.size == 0:
            return {
                "component_count": 0,
                "structure_score": 0.0,
                "spacing_score": 0.0,
                "polarity": "none",
                "valid": False,
            }

        height, width = crop.shape[:2]

        if width < 15 or height < 8:
            return {
                "component_count": 0,
                "structure_score": 0.0,
                "spacing_score": 0.0,
                "polarity": "none",
                "valid": False,
            }

        # Normalize crop height for more stable component analysis.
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

        # Retain the polarity with more geometrically valid components.
        if len(normal_components) >= len(inverse_components):
            components = normal_components
            polarity = "normal"
        else:
            components = inverse_components
            polarity = "inverse"

        component_count = len(components)

        if component_count == 0:
            return {
                "component_count": 0,
                "structure_score": 0.0,
                "spacing_score": 0.0,
                "polarity": polarity,
                "valid": False,
            }

        spacing_score = self._calculate_spacing_score(
            components
        )

        count_score = min(
            component_count / 6.0,
            1.0,
        )

        structure_score = (
            0.75 * count_score
            + 0.25 * spacing_score
        )

        valid_count = (
            self.min_character_components
            <= component_count
            <= self.max_character_components
        )

        valid_structure = (
            structure_score >= self.min_structure_score
        )

        return {
            "component_count": component_count,
            "structure_score": float(structure_score),
            "spacing_score": float(spacing_score),
            "polarity": polarity,
            "valid": bool(valid_count and valid_structure),
        }

    def localize(self, image: np.ndarray) -> List[PlateCandidate]:
        # Keep V6-C proposal generation unchanged.
        proposals = self.base_localizer.localize(image)

        self.last_raw_candidate_count = (
            self.base_localizer.last_raw_candidate_count
        )

        self.last_proposal_count = len(proposals)
        self.last_candidate_count = 0

        self.last_rejected_candidates = []
        self.last_candidate_diagnostics = []

        accepted_candidates = []

        for proposal_index, candidate in enumerate(proposals):
            crop = self._prepare_crop(
                image,
                candidate.bbox,
            )

            analysis = self._analyze_structure(crop)

            component_count = analysis["component_count"]
            structure_score = analysis["structure_score"]

            if component_count < self.min_character_components:
                rejection_reason = "too_few_components"

            elif component_count > self.max_character_components:
                rejection_reason = "too_many_components"

            elif structure_score < self.min_structure_score:
                rejection_reason = "low_structure_score"

            else:
                rejection_reason = None

            accepted = rejection_reason is None

            self.last_candidate_diagnostics.append(
                {
                    "proposal_index": proposal_index,
                    "bbox": tuple(candidate.bbox),
                    "original_score": float(candidate.score),
                    "component_count": component_count,
                    "structure_score": float(structure_score),
                    "spacing_score": float(analysis["spacing_score"]),
                    "polarity": analysis["polarity"],
                    "accepted": accepted,
                    "rejection_reason": rejection_reason,
                }
            )

            if not accepted:
                self.last_rejected_candidates.append(candidate)
                continue

            # Preserve the V6-C candidate type and bounding box.
            # The combined score is used only for downstream ranking.
            combined_score = (
                0.70 * candidate.score
                + 0.30 * structure_score
            )

            accepted_candidates.append(
                replace(
                    candidate,
                    score=float(combined_score),
                )
            )

        accepted_candidates.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        self.last_candidate_count = len(accepted_candidates)

        return accepted_candidates
