"""DBSCAN clustering on precomputed distance matrix."""

import logging
from typing import List

import numpy as np
from sklearn.cluster import DBSCAN

from src.models.cluster import Cluster
from src.models.photo import PhotoRecord

logger = logging.getLogger(__name__)


def cluster_photos(
    photos: List[PhotoRecord],
    distance_matrix: np.ndarray,
    eps: float = 0.30,
    min_samples: int = 2,
) -> List[Cluster]:
    """Cluster photos using DBSCAN on precomputed cosine distances.

    Noise points (label=-1) are placed into individual singleton clusters
    so that every photo belongs to exactly one cluster.

    Args:
        photos: List of PhotoRecords.
        distance_matrix: NxN precomputed cosine distance matrix (float32).
        eps: Maximum cosine distance to be considered neighbors (~0.30 for same scene).
        min_samples: Minimum number of samples in a neighborhood to form a core point.

    Returns:
        List of Cluster objects with photos assigned.
    """
    db = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")
    labels = db.fit_predict(distance_matrix)

    # Group photos by label
    label_groups: dict[int, List[PhotoRecord]] = {}
    for photo, label in zip(photos, labels):
        label = int(label)
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(photo)

    clusters = []
    cluster_id = 0

    # First, add proper clusters (label >= 0)
    for label in sorted(label_groups.keys()):
        if label >= 0:
            cluster = Cluster(cluster_id=cluster_id, photos=label_groups[label])
            for photo in cluster.photos:
                photo.cluster_id = cluster_id
            clusters.append(cluster)
            cluster_id += 1

    # Then, noise points each become a singleton cluster
    noise_photos = label_groups.get(-1, [])
    for photo in noise_photos:
        cluster = Cluster(cluster_id=cluster_id, photos=[photo])
        photo.cluster_id = cluster_id
        clusters.append(cluster)
        cluster_id += 1

    n_proper = sum(1 for c in clusters if c.size > 1)
    n_singleton = sum(1 for c in clusters if c.size == 1)
    logger.info(
        f"Formed {len(clusters)} clusters: {n_proper} groups, {n_singleton} singletons"
    )
    return clusters
