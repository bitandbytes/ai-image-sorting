"""Tests for src/clustering/dbscan.py"""

import numpy as np
import pytest

from src.clustering.dbscan import cluster_photos
from src.models.photo import PhotoRecord
from pathlib import Path


def _make_photo(name: str) -> PhotoRecord:
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    embedding = rng.random(192).astype(np.float32)
    embedding /= np.linalg.norm(embedding)
    return PhotoRecord(
        filepath=Path(name),
        filename=name,
        file_size=1000,
        width=100,
        height=100,
        embedding=embedding,
    )


def _make_distance_matrix(n: int, groups: list) -> np.ndarray:
    """Build a cosine distance matrix where items in the same group have
    distance 0.0 and items in different groups have distance 1.8."""
    matrix = np.full((n, n), 1.8, dtype=np.float32)
    np.fill_diagonal(matrix, 0.0)
    for group in groups:
        for i in group:
            for j in group:
                matrix[i][j] = 0.0
    return matrix


def test_two_similar_form_cluster():
    photos = [_make_photo(f"p{i}.jpg") for i in range(4)]
    # photos 0,1 are similar; photos 2,3 are similar
    dist = _make_distance_matrix(4, [[0, 1], [2, 3]])
    clusters = cluster_photos(photos, dist, eps=0.5, min_samples=2)

    assert len(clusters) == 2
    assert all(c.size == 2 for c in clusters)


def test_noise_becomes_singleton():
    photos = [_make_photo(f"p{i}.jpg") for i in range(3)]
    # All photos are far apart — all become singletons
    dist = np.full((3, 3), 1.8, dtype=np.float32)
    np.fill_diagonal(dist, 0.0)
    clusters = cluster_photos(photos, dist, eps=0.5, min_samples=2)

    assert len(clusters) == 3
    assert all(c.size == 1 for c in clusters)


def test_cluster_ids_assigned():
    photos = [_make_photo(f"p{i}.jpg") for i in range(2)]
    dist = np.zeros((2, 2), dtype=np.float32)
    clusters = cluster_photos(photos, dist, eps=0.5, min_samples=2)

    for cluster in clusters:
        for photo in cluster.photos:
            assert photo.cluster_id == cluster.cluster_id


def test_all_photos_accounted_for():
    n = 5
    photos = [_make_photo(f"p{i}.jpg") for i in range(n)]
    dist = np.zeros((n, n), dtype=np.float32)
    clusters = cluster_photos(photos, dist, eps=0.5, min_samples=2)

    total = sum(c.size for c in clusters)
    assert total == n
