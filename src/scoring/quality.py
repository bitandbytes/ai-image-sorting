"""BRISQUE no-reference image quality scoring via pyiqa."""

import logging
from pathlib import Path

import cv2
import numpy as np

from src.scoring.base import BaseScorer

logger = logging.getLogger(__name__)


class QualityScorer(BaseScorer):
    """Scores image quality using BRISQUE (no-reference IQA).

    BRISQUE raw scores: lower = better (typical range 0-100).
    This scorer inverts and normalizes to [0, 1] where 1.0 = best.

    The pyiqa model is lazy-loaded on first use to avoid importing torch at startup.
    """

    def __init__(self):
        self._metric = None

    def _ensure_model(self):
        if self._metric is None:
            try:
                import pyiqa
                import torch
                
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._metric = pyiqa.create_metric("brisque", device=device)
                logger.info(f"BRISQUE model loaded on {device}")
            except ImportError:
                logger.warning("pyiqa not installed — BRISQUE scoring disabled")
                self._metric = "unavailable"
            except Exception as e:
                logger.warning(f"Failed to load BRISQUE model: {e}")
                self._metric = "unavailable"

    def score(self, filepath: Path, image: np.ndarray) -> float:
        self._ensure_model()

        if self._metric == "unavailable":
            return 0.5  # Neutral fallback

        try:
            import torch

            # Convert BGR -> RGB -> float32 [0,1] -> CHW -> batch
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).float() / 255.0
            tensor = tensor.permute(2, 0, 1).unsqueeze(0)

            with torch.no_grad():
                raw_score = self._metric(tensor).item()

            # BRISQUE: lower = better. Typical range 0-100.
            # Invert and normalize: 1.0 = best quality
            normalized = 1.0 - min(max(raw_score / 100.0, 0.0), 1.0)
            return float(np.clip(normalized, 0.0, 1.0))
        except Exception as e:
            logger.warning(f"BRISQUE scoring failed for {filepath}: {e}")
            return 0.5
