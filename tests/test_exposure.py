"""Tests for src/scoring/exposure.py"""

from pathlib import Path

import numpy as np
import pytest

from src.scoring.exposure import ExposureScorer


@pytest.fixture
def scorer():
    return ExposureScorer()


def test_score_in_range(scorer, normal_image_bgr):
    s = scorer.score(Path("test.jpg"), normal_image_bgr)
    assert 0.0 <= s <= 1.0


def test_normal_beats_overexposed(scorer, normal_image_bgr, overexposed_image_bgr):
    s_normal = scorer.score(Path("normal.jpg"), normal_image_bgr)
    s_over = scorer.score(Path("over.jpg"), overexposed_image_bgr)
    assert s_normal > s_over


def test_normal_beats_underexposed(scorer, normal_image_bgr, underexposed_image_bgr):
    s_normal = scorer.score(Path("normal.jpg"), normal_image_bgr)
    s_under = scorer.score(Path("under.jpg"), underexposed_image_bgr)
    assert s_normal > s_under


def test_overexposed_low_score(scorer, overexposed_image_bgr):
    s = scorer.score(Path("over.jpg"), overexposed_image_bgr)
    assert s < 0.6
