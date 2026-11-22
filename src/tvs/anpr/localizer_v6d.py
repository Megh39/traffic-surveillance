
from dataclasses import replace

import cv2
import numpy as np

from tvs.anpr.localizer_v6c import PlateLocalizerV6C


class PlateLocalizerV6D:
    """
    V6-D:
    V6-C proposal generation followed by character-structure scoring.

    V6-C remains unchanged. V6-D only re-scores and filters
    the candidates returned by V6-C.
    """

    SCORE_THRESHOLD = 0.42
    MAX_CANDIDATES = 50

    def __init__(self):
        self.base_localizer = PlateLocalizerV6C()

        self.last_raw_candidate_count = 0
        self.last_candidate_count = 0

    @staticmethod
    def _aspect_score(aspect_ratio):
        if aspect_ratio <= 0:
            return 0.0

        score_wide = np.exp(
            -abs(np.log(aspect_ratio / 4.2))
        )

        score_compact = np.exp(
            -abs(np.log(aspect_ratio / 1.8))
        )

        return float(max(score_wide, score_compact))

    @staticmethod
    def _normalize(values):
        maximum = float(np.max(values))

        if maximum <= 1e-6:
            return np.zeros_like(values, dtype=np.float32)

        return values.astype(np.float32) / maximum

    def _extract_features(self, image, bbox):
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

        if len(crop.shape) == 3:
            gray = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY,
            )
        else:
            gray = crop.copy()

        if gray.shape[0] < 8 or gray.shape[1] < 20:
            return None

        resized = cv2.resize(
            gray,
            (160, 48),
            interpolation=cv2.INTER_CUBIC,
        )

        # Local contrast normalization.
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

        enhanced = clahe.apply(resized)

        # Horizontal and vertical image gradients.
        gradient_x = cv2.Sobel(
            enhanced,
            cv2.CV_32F,
            1,
            0,
            ksize=3,
        )

        gradient_y = cv2.Sobel(
            enhanced,
            cv2.CV_32F,
            0,
            1,
            ksize=3,
        )

        abs_x = np.abs(gradient_x)
        abs_y = np.abs(gradient_y)

        # Ignore a small border region to reduce the influence
        # of candidate-box boundaries.
        interior_x = abs_x[:, 8:-8]
        interior_y = abs_y[:, 8:-8]

        if interior_x.size == 0:
            return None

        # Feature 1: vertical character-stroke response.
        vertical_strength = float(
            np.mean(interior_x)
        )

        # Feature 2: horizontal gradient response.
        horizontal_strength = float(
            np.mean(interior_y)
        )

        gradient_total = (
            vertical_strength + horizontal_strength + 1e-6
        )

        vertical_ratio = (
            vertical_strength / gradient_total
        )

        # Feature 3: repeated vertical edges distributed
        # across the candidate width.
        column_energy = np.mean(
            interior_x,
            axis=0,
        )

        column_energy = self._normalize(
            column_energy
        )

        active_columns = column_energy > 0.30

        column_count = len(active_columns)
        bin_count = 8

        occupied_bins = 0
        bin_energies = []

        for index in range(bin_count):
            start = int(index * column_count / bin_count)
            end = int((index + 1) * column_count / bin_count)

            if end <= start:
                continue

            bin_energy = float(
                np.mean(column_energy[start:end])
            )

            bin_energies.append(bin_energy)

            if bin_energy > 0.20:
                occupied_bins += 1

        # Favor candidates with meaningful edge activity
        # across multiple horizontal sections.
        distribution_score = occupied_bins / bin_count

        # Feature 4: edge activity inside the candidate
        # rather than only along its outside boundaries.
        border_width = 5

        border_energy = np.concatenate(
            [
                abs_x[:, :border_width].ravel(),
                abs_x[:, -border_width:].ravel(),
                abs_x[:border_width, :].ravel(),
                abs_x[-border_width:, :].ravel(),
            ]
        )

        interior_energy = abs_x[
            border_width:-border_width,
            border_width:-border_width,
        ]

        if interior_energy.size == 0:
            return None

        mean_border = float(np.mean(border_energy))
        mean_interior = float(np.mean(interior_energy))

        interior_ratio = (
            mean_interior
            / (mean_interior + mean_border + 1e-6)
        )

        # Feature 5: edge activity should not be limited
        # to a single narrow region.
        active_ratio = float(
            np.mean(active_columns)
        )

        return {
            "vertical_ratio": vertical_ratio,
            "distribution_score": distribution_score,
            "interior_ratio": interior_ratio,
            "active_ratio": active_ratio,
        }

    def _score_candidate(self, image, candidate):
        features = self._extract_features(
            image,
            candidate.bbox,
        )

        if features is None:
            return 0.0

        aspect_score = self._aspect_score(
            candidate.aspect_ratio
        )

        vertical_score = float(
            np.clip(
                (features["vertical_ratio"] - 0.35) / 0.40,
                0.0,
                1.0,
            )
        )

        distribution_score = float(
            np.clip(
                features["distribution_score"],
                0.0,
                1.0,
            )
        )

        interior_score = float(
            np.clip(
                features["interior_ratio"],
                0.0,
                1.0,
            )
        )

        activity_score = float(
            np.clip(
                features["active_ratio"] / 0.35,
                0.0,
                1.0,
            )
        )

        # V6-D candidate-quality score.
        score = (
            0.25 * aspect_score
            + 0.30 * vertical_score
            + 0.25 * distribution_score
            + 0.10 * interior_score
            + 0.10 * activity_score
        )

        return float(score)

    def localize(self, image):
        # Keep V6-C proposal generation unchanged.
        candidates = self.base_localizer.localize(image)

        self.last_raw_candidate_count = (
            self.base_localizer.last_raw_candidate_count
        )

        scored_candidates = []

        for candidate in candidates:
            score = self._score_candidate(
                image,
                candidate,
            )

            if score < self.SCORE_THRESHOLD:
                continue

            scored_candidate = replace(
                candidate,
                score=score,
            )

            scored_candidates.append(
                scored_candidate
            )

        # Highest-quality candidates first.
        scored_candidates.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        results = scored_candidates[:self.MAX_CANDIDATES]

        self.last_candidate_count = len(results)

        return results
