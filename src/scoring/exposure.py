"""Exposure and color balance scoring."""

from pathlib import Path

import cv2
import numpy as np

from src.scoring.base import BaseScorer


class ExposureScorer(BaseScorer):
    """Scores exposure quality based on brightness, clipping, dynamic range, and color cast."""

    def score(self, filepath: Path, image: np.ndarray) -> float:
        # Convert to useful color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

        v_channel = hsv[:, :, 2].astype(np.float64)
        l_channel = lab[:, :, 0].astype(np.float64)
        a_channel = lab[:, :, 1].astype(np.float64) - 128  # center around 0
        b_channel = lab[:, :, 2].astype(np.float64) - 128

        # 1. Brightness score: penalize too dark or too bright
        mean_v = v_channel.mean()
        brightness_score = 1.0 - min(abs(mean_v - 128) / 128, 1.0)

        # 2. Clipping score: penalize pixels at extremes
        total_pixels = v_channel.size
        clipped_dark = np.sum(v_channel <= 5)
        clipped_bright = np.sum(v_channel >= 250)
        clip_ratio = (clipped_dark + clipped_bright) / total_pixels
        clipping_score = 1.0 - min(clip_ratio / 0.10, 1.0)

        # 3. Dynamic range: wider tonal range is better
        p5 = np.percentile(l_channel, 5)
        p95 = np.percentile(l_channel, 95)
        dynamic_range = p95 - p5
        range_score = min(dynamic_range / 200.0, 1.0)

        # 4. Color cast: penalize strong casts in LAB a/b channels
        cast_magnitude = max(abs(a_channel.mean()), abs(b_channel.mean()))
        cast_score = 1.0 - min(cast_magnitude / 40.0, 1.0)

        # Weighted combination
        final = (
            0.30 * brightness_score
            + 0.25 * clipping_score
            + 0.25 * range_score
            + 0.20 * cast_score
        )
        return float(np.clip(final, 0.0, 1.0))
