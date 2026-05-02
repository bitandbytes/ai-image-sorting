"""Abstract base class for image quality scorers."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseScorer(ABC):
    """Base class for all image quality scoring metrics.

    All scorers must return a normalized score in [0.0, 1.0] where 1.0 is best.
    """

    @abstractmethod
    def score(self, filepath: Path, image: np.ndarray) -> float:
        """Score an image on this metric.

        Args:
            filepath: Path to the original image file.
            image: Image loaded as BGR numpy array via cv2.imread.

        Returns:
            Normalized score in [0.0, 1.0]. Higher is better.
        """
        ...
