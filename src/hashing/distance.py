"""Compute pairwise cosine distance matrix from embedding vectors."""

import logging
from typing import List

import numpy as np
from sklearn.metrics.pairwise import cosine_distances

from src.models.photo import PhotoRecord

logger = logging.getLogger(__name__)


def compute_distance_matrix(photos: List[PhotoRecord]) -> np.ndarray:
    """Compute NxN cosine distance matrix from embedding vectors.

    Args:
        photos: List of PhotoRecords with embedding set.

    Returns:
        NxN numpy float32 array of cosine distances in [0, 2].
        Identical embeddings → 0.0; orthogonal → 1.0; opposite → 2.0.
    """
    embeddings = np.array([p.embedding for p in photos], dtype=np.float32)
    matrix = cosine_distances(embeddings).astype(np.float32)

    logger.info(f"Computed {len(photos)}x{len(photos)} cosine distance matrix")
    return matrix
