"""Tests for src/selection/selector.py"""

from pathlib import Path

import numpy as np
import pytest

from src.models.cluster import Cluster
from src.models.photo import PhotoRecord
from src.models.score import ScoreBreakdown
from src.selection.selector import select_representatives


def _photo(name: str, score: float, embedding: np.ndarray = None) -> PhotoRecord:
    if embedding is None:
        rng = np.random.default_rng(abs(hash(name)) % (2**32))
        embedding = rng.random(192).astype(np.float32)
        embedding /= np.linalg.norm(embedding)
    p = PhotoRecord(
        filepath=Path(name),
        filename=name,
        file_size=1000,
        width=100,
        height=100,
        embedding=embedding,
    )
    p.scores = ScoreBreakdown(final_score=score)
    return p


def _cluster(photos: list, cid: int = 0) -> Cluster:
    return Cluster(cluster_id=cid, photos=photos)


def test_best_photo_selected():
    photos = [_photo("low.jpg", 0.3), _photo("high.jpg", 0.9), _photo("mid.jpg", 0.6)]
    cluster = _cluster(photos)
    select_representatives([cluster], max_per_cluster=1)

    assert len(cluster.selected) == 1
    assert cluster.selected[0].filename == "high.jpg"


def test_singleton_always_selected():
    cluster = _cluster([_photo("only.jpg", 0.5)])
    select_representatives([cluster], max_per_cluster=2)

    assert len(cluster.selected) == 1
    assert cluster.selected[0].filename == "only.jpg"


def test_max_per_cluster_respected():
    photos = [_photo(f"p{i}.jpg", i / 10) for i in range(10)]
    cluster = _cluster(photos)
    select_representatives([cluster], max_per_cluster=2)

    assert len(cluster.selected) <= 2


def test_selected_photos_marked():
    photos = [_photo("a.jpg", 0.8), _photo("b.jpg", 0.5)]
    cluster = _cluster(photos)
    select_representatives([cluster], max_per_cluster=1)

    selected_names = {p.filename for p in cluster.selected}
    for photo in photos:
        assert photo.selected == (photo.filename in selected_names)


def test_open_eye_count_breaks_ties():
    """When two photos have equal quality scores, the one with more open eyes wins."""
    p_low_eyes = _photo("low_eyes.jpg", 0.7)
    p_low_eyes.open_eye_count = 1
    p_high_eyes = _photo("high_eyes.jpg", 0.7)
    p_high_eyes.open_eye_count = 4

    cluster = _cluster([p_low_eyes, p_high_eyes])
    select_representatives([cluster], max_per_cluster=1)

    assert len(cluster.selected) == 1
    assert cluster.selected[0].filename == "high_eyes.jpg"


def test_quality_score_beats_eye_count():
    """A better quality score takes priority over eye count."""
    p_sharp = _photo("sharp.jpg", 0.9)
    p_sharp.open_eye_count = 0
    p_eyes = _photo("eyes.jpg", 0.5)
    p_eyes.open_eye_count = 10

    cluster = _cluster([p_sharp, p_eyes])
    select_representatives([cluster], max_per_cluster=1)

    assert cluster.selected[0].filename == "sharp.jpg"
