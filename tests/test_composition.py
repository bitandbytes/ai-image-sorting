"""Tests for src/scoring/composition.py"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.scoring.composition import CompositionScorer


@pytest.fixture
def scorer():
    return CompositionScorer()


def test_score_in_range(scorer, sharp_image_bgr):
    s = scorer.score(Path("test.jpg"), sharp_image_bgr)
    assert 0.0 <= s <= 1.0


def test_uniform_image_neutral_score(scorer):
    """No edges → neutral score of 0.5."""
    uniform = np.full((64, 64, 3), 128, dtype=np.uint8)
    s = scorer.score(Path("uniform.jpg"), uniform)
    assert s == pytest.approx(0.5)


def test_subject_at_power_point_scores_higher(scorer):
    """A bright spot placed at a power point should score higher than center."""
    h, w = 128, 128

    # Image with subject at rule-of-thirds power point (w/3, h/3)
    thirds_img = np.zeros((h, w, 3), dtype=np.uint8)
    px, py = w // 3, h // 3
    cv2.circle(thirds_img, (px, py), 10, (255, 255, 255), -1)

    # Image with subject at center
    center_img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.circle(center_img, (w // 2, h // 2), 10, (255, 255, 255), -1)

    s_thirds = scorer.score(Path("thirds.jpg"), thirds_img)
    s_center = scorer.score(Path("center.jpg"), center_img)

    assert s_thirds >= s_center
