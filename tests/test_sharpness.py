"""Tests for src/scoring/sharpness.py"""

from pathlib import Path

import numpy as np
import pytest

from src.scoring.sharpness import SharpnessScorer


@pytest.fixture
def scorer():
    return SharpnessScorer()


def test_score_in_range(scorer, sharp_image_bgr):
    s = scorer.score(Path("test.jpg"), sharp_image_bgr)
    assert 0.0 <= s <= 1.0


def test_sharp_beats_blurry(scorer, sharp_image_bgr, blurry_image_bgr):
    s_sharp = scorer.score(Path("sharp.jpg"), sharp_image_bgr)
    s_blurry = scorer.score(Path("blurry.jpg"), blurry_image_bgr)
    assert s_sharp > s_blurry


def test_uniform_image_low_score(scorer):
    """A fully uniform image has zero Laplacian variance — should score low."""
    uniform = np.full((64, 64, 3), 128, dtype=np.uint8)
    s = scorer.score(Path("uniform.jpg"), uniform)
    assert s < 0.5


def test_noisy_image_high_score(scorer):
    """Pure random noise has very high Laplacian variance — should score high."""
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    s = scorer.score(Path("noisy.jpg"), noisy)
    assert s > 0.5
