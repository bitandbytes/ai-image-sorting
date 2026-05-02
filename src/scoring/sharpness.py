"""Sharpness scoring using Laplacian variance."""

import math
from pathlib import Path

import cv2
import numpy as np

from src.scoring.base import BaseScorer


class SharpnessScorer(BaseScorer):
    """Scores image sharpness using the variance of the Laplacian.

    Higher Laplacian variance indicates sharper edges / more in-focus image.
    Uses sigmoid normalization to map raw variance to [0, 1].
    """

    def __init__(self, midpoint: float = 100.0, steepness: float = 0.02):
        self.midpoint = midpoint
        self.steepness = steepness

    def score(self, filepath: Path, image: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Sigmoid normalization: maps raw variance to [0, 1]
        normalized = 1.0 / (1.0 + math.exp(-self.steepness * (laplacian_var - self.midpoint)))
        return float(np.clip(normalized, 0.0, 1.0))
