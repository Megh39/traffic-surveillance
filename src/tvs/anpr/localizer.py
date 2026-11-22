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


class PlateLocalizer:

    def __init__(
        self,
        min_width_ratio: float = 0.12,
        max_height_ratio: float = 0.25,
        min_width: int = 35,
        min_height: int = 12,
        min_area_ratio: float = 0.0001,
        max_area_ratio: float = 0.15,
        nms_threshold: float = 0.35,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.nms_threshold = nms_threshold
        self.min_width_ratio = min_width_ratio
        self.max_height_ratio = max_height_ratio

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

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        union = aw * ah + bw * bh - intersection

        return intersection / union if union > 0 else 0.0

    def _remove_duplicates(self, candidates):
        candidates.sort(
            key=lambda item: item.score,
            reverse=True,
        )

        selected = []

        for candidate in candidates:
            if not any(
                self._calculate_iou(candidate.bbox, existing.bbox) > self.nms_threshold
                for existing in selected
            ):
                selected.append(candidate)

        return selected

    def localize(self, image):
        gray = self._prepare_image(image)

        image_height, image_width = gray.shape
        image_area = image_width * image_height

        # Step 1: Reduce noise.
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Step 2: Highlight dark characters against a lighter plate.
        blackhat_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(15, image_width // 30), 5),
        )

        blackhat = cv2.morphologyEx(
            blurred,
            cv2.MORPH_BLACKHAT,
            blackhat_kernel,
        )

        # Step 3: Detect horizontal intensity changes.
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

        # Step 4: Smooth and threshold the gradient.
        gradient = cv2.GaussianBlur(
            gradient,
            (5, 5),
            0,
        )

        _, binary = cv2.threshold(
            gradient,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        # Step 5: Join nearby character responses.
        closing_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(25, image_width // 12),
                max(5, image_height // 90),
            ),
        )

        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            closing_kernel,
        )

        # Step 6: Remove small isolated responses.
        closed = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (3, 3),
            ),
        )

        # Step 7: Extract candidate regions.
        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []

        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)

            area = width * height
            area_ratio = area / image_area

            if width < self.min_width or height < self.min_height:
                continue
            if width / image_width < self.min_width_ratio:
                continue

            if height / image_height > self.max_height_ratio:
                continue
            if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
                continue

            aspect_ratio = width / height

            # Support both single-line and two-line plate shapes.
            single_line_score = np.exp(-abs(np.log(aspect_ratio / 4.2)))

            two_line_score = np.exp(-abs(np.log(aspect_ratio / 1.8)))

            aspect_score = max(
                single_line_score,
                two_line_score,
            )

            # Add padding around the detected character region.
            pad_x = int(width * 0.12)
            pad_y = int(height * 0.25)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)

            x2 = min(image_width, x + width + pad_x)
            y2 = min(image_height, y + height + pad_y)

            bbox = (
                x1,
                y1,
                x2 - x1,
                y2 - y1,
            )
            # Recheck dimensions after padding.
            final_width = bbox[2]
            final_height = bbox[3]

            if final_width / image_width < self.min_width_ratio:
                continue

            if final_height / image_height > self.max_height_ratio:
                continue
            roi = binary[y : y + height, x : x + width]

            edge_density = np.count_nonzero(roi) / area

            score = 0.75 * aspect_score + 0.25 * min(edge_density / 0.5, 1.0)

            candidates.append(
                PlateCandidate(
                    bbox=bbox,
                    score=float(score),
                    aspect_ratio=float(bbox[2] / bbox[3]),
                    edge_density=float(edge_density),
                )
            )

        return self._remove_duplicates(candidates)
