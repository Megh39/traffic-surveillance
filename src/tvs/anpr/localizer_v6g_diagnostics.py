from __future__ import annotations

from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from tvs.anpr.localizer_v6c import PlateLocalizerV6C


class PlateLocalizerV6GDiagnostics:
    """
    V6-G diagnostics: V6-F decisions with expanded dual-polarity measurements.

    V6-C remains unchanged. Each proposal is examined using both normal
    and inverse Otsu thresholding. The better structurally valid result is
    selected, rather than simply selecting the polarity with more components.

    Initial experimental policy:
      - 0-1 components: reject; selective recovery is deferred.
      - 2-5 components: strict structural verification.
      - 6-11 components: standard structural verification.
      - 12+ components: reject as likely merged/cluttered structure.

    This is an experimental heuristic, not a trained classifier.
    """

    def __init__(
        self,
        min_component_height_ratio: float = 0.25,
        max_component_height_ratio: float = 0.98,
        min_component_width_ratio: float = 0.015,
        max_component_width_ratio: float = 0.35,
    ) -> None:
        self.proposal_generator = PlateLocalizerV6C()

        self.min_component_height_ratio = min_component_height_ratio
        self.max_component_height_ratio = max_component_height_ratio
        self.min_component_width_ratio = min_component_width_ratio
        self.max_component_width_ratio = max_component_width_ratio

        self.last_raw_candidate_count = 0
        self.last_proposal_count = 0
        self.last_candidate_count = 0
        self.last_diagnostics: list[dict[str, Any]] = []
        # Compatibility aliases used by the existing V6-E-derived evaluator.
        self.last_candidate_diagnostics: list[dict[str, Any]] = (
            self.last_diagnostics
        )
        self.last_rejected_candidates: list[Any] = []

    @staticmethod
    def _prepare_crop(crop: np.ndarray) -> np.ndarray:
        if crop.ndim == 2:
            gray = crop
        elif crop.ndim == 3 and crop.shape[2] == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        elif crop.ndim == 3 and crop.shape[2] == 4:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported crop shape: {crop.shape}")

        height, width = gray.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("Empty candidate crop")

        target_height = 100
        scale = target_height / height

        resized_width = max(1, int(round(width * scale)))
        resized = cv2.resize(
            gray,
            (resized_width, target_height),
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )

        return cv2.GaussianBlur(resized, (3, 3), 0)

    def _extract_components(
        self,
        binary: np.ndarray,
    ) -> list[dict[str, float]]:
        height, width = binary.shape[:2]
        total_area = float(height * width)

        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8,
        )

        components: list[dict[str, float]] = []

        for index in range(1, count):
            x = int(stats[index, cv2.CC_STAT_LEFT])
            y = int(stats[index, cv2.CC_STAT_TOP])
            w = int(stats[index, cv2.CC_STAT_WIDTH])
            h = int(stats[index, cv2.CC_STAT_HEIGHT])
            area = int(stats[index, cv2.CC_STAT_AREA])

            height_ratio = h / height
            width_ratio = w / width
            area_ratio = area / total_area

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

            if not 0.002 <= area_ratio <= 0.35:
                continue

            center_x, center_y = centroids[index]

            components.append(
                {
                    "x": float(x),
                    "y": float(y),
                    "width": float(w),
                    "height": float(h),
                    "center_x": float(center_x),
                    "center_y": float(center_y),
                    "area": float(area),
                    "height_ratio": float(height_ratio),
                }
            )

        components.sort(key=lambda item: item["center_x"])
        return components

    @staticmethod
    def _coefficient_of_variation(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0

        array = np.asarray(values, dtype=np.float32)
        mean = float(np.mean(array))

        if mean <= 1e-6:
            return float("inf")

        return float(np.std(array) / mean)

    @staticmethod
    def _spacing_features(
        components: list[dict[str, float]],
        crop_width: int,
    ) -> tuple[float, float, float]:
        if len(components) < 2:
            return 0.0, float("inf"), 0.0

        centers = [component["center_x"] for component in components]
        gaps = np.diff(np.asarray(centers, dtype=np.float32)).tolist()

        gap_cv = PlateLocalizerV6GDiagnostics._coefficient_of_variation(gaps)

        first_left = components[0]["x"]
        last_right = components[-1]["x"] + components[-1]["width"]

        horizontal_coverage = max(
            0.0,
            min(1.0, (last_right - first_left) / max(1, crop_width)),
        )

        spacing_score = 1.0 / (1.0 + gap_cv)
        return spacing_score, gap_cv, horizontal_coverage

    def _analyze_polarity(
        self,
        crop: np.ndarray,
        polarity: str,
    ) -> dict[str, Any]:
        _, binary = cv2.threshold(
            crop,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )

        if polarity == "inverse":
            binary = cv2.bitwise_not(binary)

        components = self._extract_components(binary)

        count = len(components)
        crop_height, crop_width = crop.shape[:2]

        result: dict[str, Any] = {
            "polarity": polarity,
            "component_count": count,
            "components": components,
            "accepted": False,
            "structure_score": 0.0,
            "spacing_score": 0.0,
            "height_cv": float("inf"),
            "centerline_deviation": float("inf"),
            "gap_cv": float("inf"),
            "horizontal_coverage": 0.0,
            "rejection_reason": "",
        }

        if count < 2:
            result["rejection_reason"] = "too_few_components"
            return result

        if count > 11:
            result["rejection_reason"] = "too_many_components"
            return result

        heights = [component["height"] for component in components]
        centers_y = [component["center_y"] for component in components]

        height_cv = self._coefficient_of_variation(heights)

        median_center_y = float(np.median(centers_y))
        centerline_deviation = float(
            np.median(
                [
                    abs(value - median_center_y)
                    for value in centers_y
                ]
            ) / max(1, crop_height)
        )

        spacing_score, gap_cv, horizontal_coverage = (
            self._spacing_features(components, crop_width)
        )

        result["height_cv"] = height_cv
        result["centerline_deviation"] = centerline_deviation
        result["gap_cv"] = gap_cv
        result["spacing_score"] = spacing_score
        result["horizontal_coverage"] = horizontal_coverage

        # Two or three components provide too little evidence for reliable
        # spacing consistency. They must pass stricter alignment checks.
        if count <= 5:
            max_height_cv = 0.30
            max_centerline_deviation = 0.12
            max_gap_cv = 0.90
            min_coverage = 0.20
        else:
            max_height_cv = 0.45
            max_centerline_deviation = 0.18
            max_gap_cv = 1.25
            min_coverage = 0.30

        checks = {
            "height_consistency": height_cv <= max_height_cv,
            "vertical_alignment": (
                centerline_deviation <= max_centerline_deviation
            ),
            "horizontal_spacing": gap_cv <= max_gap_cv,
            "horizontal_coverage": horizontal_coverage >= min_coverage,
        }

        passed = all(checks.values())

        result["accepted"] = passed
        result["structure_score"] = (
            0.30 * max(0.0, 1.0 - min(height_cv, 1.0))
            + 0.25
            * max(
                0.0,
                1.0 - min(centerline_deviation / 0.25, 1.0),
            )
            + 0.20 * spacing_score
            + 0.25 * horizontal_coverage
        )

        if not passed:
            failed = [
                name for name, value in checks.items() if not value
            ]
            result["rejection_reason"] = ",".join(failed)

        return result

    @staticmethod
    def _select_analysis(
        normal: dict[str, Any],
        inverse: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Prefer a structurally valid polarity.

        If both pass, select the one with the higher structure score.
        If neither passes, retain the stronger diagnostic result.
        """
        valid = [
            result
            for result in (normal, inverse)
            if result["accepted"]
        ]

        if valid:
            return max(
                valid,
                key=lambda result: result["structure_score"],
            )

        return max(
            (normal, inverse),
            key=lambda result: result["structure_score"],
        )

    def localize(self, image: np.ndarray) -> list:
        proposals = self.proposal_generator.localize(image)

        self.last_raw_candidate_count = (
            self.proposal_generator.last_raw_candidate_count
        )
        self.last_proposal_count = len(proposals)
        self.last_candidate_count = 0
        self.last_diagnostics = []
        self.last_candidate_diagnostics = self.last_diagnostics
        self.last_rejected_candidates = []

        image_height, image_width = image.shape[:2]
        accepted_candidates = []

        for proposal_index, candidate in enumerate(proposals):
            x, y, width, height = [
                int(round(value)) for value in candidate.bbox
            ]

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(image_width, x + width)
            y2 = min(image_height, y + height)

            if x2 <= x1 or y2 <= y1:
                continue

            original_crop = image[y1:y2, x1:x2]

            try:
                prepared_crop = self._prepare_crop(original_crop)
                normal = self._analyze_polarity(
                    prepared_crop,
                    "normal",
                )
                inverse = self._analyze_polarity(
                    prepared_crop,
                    "inverse",
                )
            except (ValueError, cv2.error):
                self.last_rejected_candidates.append(candidate)
                continue

            selected = self._select_analysis(normal, inverse)
            accepted = bool(selected["accepted"])

            diagnostic = {
                "proposal_index": proposal_index,
                "bbox": (x, y, width, height),
                "original_score": float(candidate.score),

                # Backward-compatible fields used by the V6-F evaluator.
                "component_count": selected["component_count"],
                "polarity": selected["polarity"],
                "selected_polarity": selected["polarity"],
                "selected_component_count": selected["component_count"],
                "structure_score": selected["structure_score"],
                "spacing_score": selected["spacing_score"],
                "height_cv": selected["height_cv"],
                "centerline_deviation": selected["centerline_deviation"],
                "gap_cv": selected["gap_cv"],
                "horizontal_coverage": selected["horizontal_coverage"],
                "accepted": accepted,
                "rejection_reason": selected["rejection_reason"],

                # Both polarities are recorded independently. These fields
                # do not participate in acceptance or score calculation.
                "normal_component_count": normal["component_count"],
                "normal_accepted": normal["accepted"],
                "normal_structure_score": normal["structure_score"],
                "normal_height_cv": normal["height_cv"],
                "normal_centerline_deviation": normal["centerline_deviation"],
                "normal_gap_cv": normal["gap_cv"],
                "normal_spacing_score": normal["spacing_score"],
                "normal_horizontal_coverage": normal["horizontal_coverage"],
                "normal_rejection_reason": normal["rejection_reason"],

                "inverse_component_count": inverse["component_count"],
                "inverse_accepted": inverse["accepted"],
                "inverse_structure_score": inverse["structure_score"],
                "inverse_height_cv": inverse["height_cv"],
                "inverse_centerline_deviation": inverse["centerline_deviation"],
                "inverse_gap_cv": inverse["gap_cv"],
                "inverse_spacing_score": inverse["spacing_score"],
                "inverse_horizontal_coverage": inverse["horizontal_coverage"],
                "inverse_rejection_reason": inverse["rejection_reason"],
            }

            self.last_diagnostics.append(diagnostic)

            if not accepted:
                self.last_rejected_candidates.append(candidate)
                continue

            # Preserve the original proposal score as the dominant factor.
            # Structural quality is used as a secondary ranking signal.
            combined_score = (
                0.70 * float(candidate.score)
                + 0.30 * float(selected["structure_score"])
            )

            accepted_candidates.append(
                replace(candidate, score=combined_score)
            )

        self.last_candidate_count = len(accepted_candidates)
        return accepted_candidates
