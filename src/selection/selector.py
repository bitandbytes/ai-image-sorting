"""Selects the best representative photos from each cluster."""

import logging
from typing import List

import numpy as np

from src.models.cluster import Cluster

logger = logging.getLogger(__name__)


def select_representatives(
    clusters: List[Cluster],
    max_per_cluster: int = 2,
    diversity_threshold: float = 0.10,
) -> List[Cluster]:
    """Select the best 1-2 photos from each cluster.

    For each cluster, sorts photos by final_score descending and picks the top N.
    Enforces diversity: if the #2 pick has cosine distance < diversity_threshold
    from #1, skips to #3, etc. Singletons are always selected.

    Args:
        clusters: List of Clusters with scored photos.
        max_per_cluster: Maximum photos to select per cluster.
        diversity_threshold: Minimum cosine distance between selections.

    Returns:
        Same list with .selected populated and photos marked.
    """
    total_selected = 0

    for cluster in clusters:
        # Sort by final score descending; use open_eye_count as secondary tiebreaker
        # so that among equally-scored photos, the one with more open eyes wins.
        ranked = sorted(
            cluster.photos,
            key=lambda p: (p.scores.final_score if p.scores else 0.0, p.open_eye_count),
            reverse=True,
        )

        selected = []

        for photo in ranked:
            if len(selected) >= max_per_cluster:
                break

            # Check diversity against already selected
            is_diverse = True
            if photo.embedding is not None:
                for sel in selected:
                    if sel.embedding is not None:
                        dist = float(
                            1.0 - np.dot(sel.embedding, photo.embedding)
                        )
                        if dist < diversity_threshold:
                            is_diverse = False
                            break

            if is_diverse:
                photo.selected = True
                selected.append(photo)

        # Always select at least one
        if not selected and ranked:
            ranked[0].selected = True
            selected.append(ranked[0])

        cluster.selected = selected
        total_selected += len(selected)

    logger.info(
        f"Selected {total_selected} photos from {len(clusters)} clusters"
    )
    return clusters
