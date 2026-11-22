from __future__ import annotations

from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from tvs.anpr.localizer_v6g_diagnostics import PlateLocalizerV6GDiagnostics


class PlateLocalizerV6H:
    """
    V6-H: preserve every V6-G/V6-F decision and attempt adaptive-threshold
    recovery only on proposals rejected by both Otsu polarities.

    Recovery uses adaptive Gaussian thresholding in both polarities and the
    same component geometry and structural checks used by V6-G. This is an
    experimental heuristic; it is not OCR and does not identify characters.
    """

    def __init__(self) -> None:
        self.base = PlateLocalizerV6GDiagnostics()
        self.last_raw_candidate_count = 0
        self.last_proposal_count = 0
        self.last_candidate_count = 0
        self.last_candidate_diagnostics: list[dict[str, Any]] = []
        self.last_rejected_candidates: list[Any] = []
        self.last_recovered_candidates: list[Any] = []

    @staticmethod
    def _adaptive_binary(gray: np.ndarray, inverse: bool) -> np.ndarray:
        # Crop is normalized to height 100 by V6-G. Ensure valid odd block size.
        block_size = min(31, gray.shape[1] if gray.shape[1] % 2 else gray.shape[1] - 1)
        block_size = max(3, block_size)
        if block_size % 2 == 0:
            block_size -= 1
        mode = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, mode, block_size, 7
        )

    def _analyze_adaptive(self, gray: np.ndarray, polarity: str) -> dict[str, Any]:
        inverse = polarity == "inverse"
        binary = self._adaptive_binary(gray, inverse)
        components = self.base._extract_components(binary)
        count = len(components)
        h, w = gray.shape[:2]
        result = {
            "polarity": polarity, "component_count": count,
            "accepted": False, "structure_score": 0.0,
            "spacing_score": 0.0, "height_cv": float("inf"),
            "centerline_deviation": float("inf"), "gap_cv": float("inf"),
            "horizontal_coverage": 0.0, "rejection_reason": "",
        }
        if count < 2:
            result["rejection_reason"] = "too_few_components"
            return result
        if count > 11:
            result["rejection_reason"] = "too_many_components"
            return result

        heights = [c["height"] for c in components]
        centers_y = [c["center_y"] for c in components]
        height_cv = self.base._coefficient_of_variation(heights)
        median_y = float(np.median(centers_y))
        center_dev = float(np.median([abs(v - median_y) for v in centers_y]) / max(1, h))
        spacing, gap_cv, coverage = self.base._spacing_features(components, w)

        if count <= 5:
            max_height_cv, max_center_dev, max_gap_cv, min_coverage = 0.30, 0.12, 0.90, 0.20
        else:
            max_height_cv, max_center_dev, max_gap_cv, min_coverage = 0.45, 0.18, 1.25, 0.30

        checks = {
            "height_consistency": height_cv <= max_height_cv,
            "vertical_alignment": center_dev <= max_center_dev,
            "horizontal_spacing": gap_cv <= max_gap_cv,
            "horizontal_coverage": coverage >= min_coverage,
        }
        score = (
            0.30 * max(0.0, 1.0 - min(height_cv, 1.0))
            + 0.25 * max(0.0, 1.0 - min(center_dev / 0.25, 1.0))
            + 0.20 * spacing + 0.25 * coverage
        )
        result.update({
            "accepted": all(checks.values()),
            "structure_score": float(score),
            "spacing_score": float(spacing),
            "height_cv": float(height_cv),
            "centerline_deviation": float(center_dev),
            "gap_cv": float(gap_cv),
            "horizontal_coverage": float(coverage),
            "rejection_reason": "" if all(checks.values()) else ",".join(k for k, v in checks.items() if not v),
        })
        return result

    def localize(self, image: np.ndarray) -> list:
        accepted = self.base.localize(image)
        self.last_raw_candidate_count = self.base.last_raw_candidate_count
        self.last_proposal_count = self.base.last_proposal_count
        self.last_candidate_diagnostics = []
        self.last_rejected_candidates = []
        self.last_recovered_candidates = []

        # Index the accepted boxes from the base pass. Rejected candidates are
        # separately retained by V6-G; only these receive adaptive recovery.
        accepted_by_bbox = {tuple(c.bbox): c for c in accepted}
        recovered = []
        image_h, image_w = image.shape[:2]

        # Copy the base diagnostics, adding recovery-specific measurements.
        for d in self.base.last_candidate_diagnostics:
            row = dict(d)
            row.update({
                "adaptive_normal_component_count": 0,
                "adaptive_inverse_component_count": 0,
                "adaptive_normal_accepted": False,
                "adaptive_inverse_accepted": False,
                "adaptive_recovered": False,
                "adaptive_selected_polarity": "",
                "adaptive_rejection_reason": "not_attempted_base_accepted",
            })
            self.last_candidate_diagnostics.append(row)

        # Map diagnostics by proposal index; rejected candidates retain their
        # original proposal index in the corresponding diagnostic row.
        rejected_by_bbox = {
            tuple(candidate.bbox): candidate
            for candidate in self.base.last_rejected_candidates
        }

        for row in self.last_candidate_diagnostics:
            if row["accepted"]:
                continue
            candidate = rejected_by_bbox.get(tuple(row["bbox"]))
            if candidate is None:
                row["adaptive_rejection_reason"] = "invalid_or_unmapped_candidate"
                continue

            x, y, bw, bh = [int(round(v)) for v in candidate.bbox]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(image_w, x + bw), min(image_h, y + bh)
            if x2 <= x1 or y2 <= y1:
                self.last_rejected_candidates.append(candidate)
                row["adaptive_rejection_reason"] = "invalid_crop"
                continue

            try:
                gray = self.base._prepare_crop(image[y1:y2, x1:x2])
                normal = self._analyze_adaptive(gray, "normal")
                inverse = self._analyze_adaptive(gray, "inverse")
            except (ValueError, cv2.error):
                self.last_rejected_candidates.append(candidate)
                row["adaptive_rejection_reason"] = "adaptive_analysis_error"
                continue

            row["adaptive_normal_component_count"] = normal["component_count"]
            row["adaptive_inverse_component_count"] = inverse["component_count"]
            row["adaptive_normal_accepted"] = normal["accepted"]
            row["adaptive_inverse_accepted"] = inverse["accepted"]

            valid = [r for r in (normal, inverse) if r["accepted"]]
            if not valid:
                row["adaptive_rejection_reason"] = (
                    f'normal:{normal["rejection_reason"]};'
                    f'inverse:{inverse["rejection_reason"]}'
                )
                self.last_rejected_candidates.append(candidate)
                continue

            selected = max(valid, key=lambda r: r["structure_score"])
            combined_score = 0.70 * float(candidate.score) + 0.30 * float(selected["structure_score"])
            recovered_candidate = replace(candidate, score=combined_score)
            recovered.append(recovered_candidate)
            self.last_recovered_candidates.append(recovered_candidate)
            row["adaptive_recovered"] = True
            row["adaptive_selected_polarity"] = selected["polarity"]
            row["adaptive_rejection_reason"] = ""

        final = accepted + recovered
        self.last_candidate_count = len(final)
        return final
