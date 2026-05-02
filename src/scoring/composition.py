"""Composition scoring using rule-of-thirds edge analysis."""

from pathlib import Path

import cv2
import numpy as np

from src.scoring.base import BaseScorer


class CompositionScorer(BaseScorer):
    """Scores image composition based on the rule of thirds.

    Detects edges using Canny and measures how much edge density
    concentrates around the four rule-of-thirds power points.
    """

    def __init__(self, radius_fraction: float = 1.0 / 6.0):
        self.radius_fraction = radius_fraction

    def score(self, filepath: Path, image: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        h, w = edges.shape
        total_edge_density = edges.sum() / (h * w + 1e-10)

        if total_edge_density < 1e-10:
            return 0.5  # No edges detected — neutral score

        # Four power points at thirds intersections
        power_points = [
            (w // 3, h // 3),
            (2 * w // 3, h // 3),
            (w // 3, 2 * h // 3),
            (2 * w // 3, 2 * h // 3),
        ]

        radius = int(min(w, h) * self.radius_fraction)
        power_density = 0.0

        for px, py in power_points:
            # Extract region around power point
            y1 = max(0, py - radius)
            y2 = min(h, py + radius)
            x1 = max(0, px - radius)
            x2 = min(w, px + radius)

            region = edges[y1:y2, x1:x2]
            region_area = region.shape[0] * region.shape[1]
            if region_area > 0:
                power_density += region.sum() / region_area

        # Average density at power points vs overall density
        avg_power_density = power_density / 4.0
        ratio = avg_power_density / (total_edge_density + 1e-10)

        # Normalize: ratio > 1.0 means edges concentrate at power points
        # Map [0, 3] -> [0, 1] with soft clamp
        normalized = min(ratio / 3.0, 1.0)
        return float(np.clip(normalized, 0.0, 1.0))
