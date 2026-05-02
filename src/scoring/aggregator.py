"""Aggregates multiple quality scores into a final score."""

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from tqdm import tqdm

from src.models.photo import PhotoRecord
from src.models.score import ScoreBreakdown
from src.scoring.base import BaseScorer
from src.scoring.sharpness import SharpnessScorer
from src.scoring.composition import CompositionScorer
from src.scoring.exposure import ExposureScorer
from src.scoring.quality import QualityScorer

logger = logging.getLogger(__name__)


class ScoreAggregator:
    """Runs all quality scorers and computes weighted final scores."""

    def __init__(
        self,
        weights: Dict[str, float],
        max_dimension: int = 2048,
    ):
        self.weights = weights
        self.max_dimension = max_dimension
        self.scorers: Dict[str, BaseScorer] = {
            "sharpness": SharpnessScorer(),
            "composition": CompositionScorer(),
            "exposure": ExposureScorer(),
            "brisque": QualityScorer(),
        }

    def _resize_for_analysis(self, image: np.ndarray) -> np.ndarray:
        """Resize image for analysis if it exceeds max_dimension."""
        if self.max_dimension <= 0:
            return image

        h, w = image.shape[:2]
        if max(h, w) <= self.max_dimension:
            return image

        scale = self.max_dimension / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def score_photo(self, photo: PhotoRecord) -> ScoreBreakdown:
        """Score a single photo on all metrics."""
        if photo._cached_image is not None:
            image = photo._cached_image
        else:
            image = cv2.imread(str(photo.filepath))
        if image is None:
            logger.warning(f"Could not read image for scoring: {photo.filepath}")
            return ScoreBreakdown()

        image = self._resize_for_analysis(image)

        scores = {}
        for name, scorer in self.scorers.items():
            weight = self.weights.get(name, 0.0)
            if weight > 0:
                scores[name] = scorer.score(photo.filepath, image)
            else:
                scores[name] = 0.0

        final = sum(self.weights.get(name, 0.0) * scores[name] for name in scores)

        return ScoreBreakdown(
            sharpness=scores.get("sharpness", 0.0),
            composition=scores.get("composition", 0.0),
            brisque=scores.get("brisque", 0.0),
            exposure=scores.get("exposure", 0.0),
            final_score=final,
        )

    def score_all(
        self,
        photos: List[PhotoRecord],
        progress_callback: Optional[Callable] = None,
    ) -> List[PhotoRecord]:
        """Score all photos. Updates each photo's scores in place."""
        for photo in tqdm(photos, desc="Scoring photos", unit="img"):
            photo.scores = self.score_photo(photo)
            if progress_callback:
                progress_callback(photo)

        logger.info(f"Scored {len(photos)} photos")
        return photos
