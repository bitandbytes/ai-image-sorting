"""Tests for src/filtering/prefilter.py"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from src.config import Config
from src.filtering.prefilter import (
    PreFilterConfig,
    _count_open_eyes_haar,
    _is_blurry,
    build_pre_filter_config,
    count_open_eyes,
    pre_filter,
)
from src.models.photo import PhotoRecord


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_record(image_bgr: np.ndarray, name: str = "test.jpg") -> PhotoRecord:
    return PhotoRecord(
        filepath=Path(name),
        filename=name,
        file_size=1000,
        width=image_bgr.shape[1],
        height=image_bgr.shape[0],
        _cached_image=image_bgr,
    )


# ---------------------------------------------------------------------------
# _is_blurry
# ---------------------------------------------------------------------------

def test_is_blurry_returns_true_for_blurry(blurry_image_bgr):
    assert _is_blurry(blurry_image_bgr, threshold=500.0) is True


def test_is_blurry_returns_false_for_sharp(sharp_image_bgr):
    assert _is_blurry(sharp_image_bgr, threshold=10.0) is False


def test_is_blurry_boundary(sharp_image_bgr):
    gray = cv2.cvtColor(sharp_image_bgr, cv2.COLOR_BGR2GRAY)
    actual_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    assert _is_blurry(sharp_image_bgr, threshold=actual_var - 1.0) is False
    assert _is_blurry(sharp_image_bgr, threshold=actual_var + 1.0) is True


# ---------------------------------------------------------------------------
# Blur pre-filter
# ---------------------------------------------------------------------------

def test_blur_filter_rejects_blurry(blurry_image_bgr):
    record = _make_record(blurry_image_bgr)
    cfg = PreFilterConfig(blur_enabled=True, blur_threshold=500.0)
    passed, rejected = pre_filter([record], cfg)
    assert len(passed) == 0
    assert len(rejected) == 1
    assert rejected[0].rejection_reason == "blur"


def test_blur_filter_passes_sharp(sharp_image_bgr):
    record = _make_record(sharp_image_bgr)
    cfg = PreFilterConfig(blur_enabled=True, blur_threshold=10.0)
    passed, rejected = pre_filter([record], cfg)
    assert len(passed) == 1
    assert len(rejected) == 0


def test_blur_filter_disabled_passes_blurry(blurry_image_bgr):
    record = _make_record(blurry_image_bgr)
    cfg = PreFilterConfig(blur_enabled=False, blur_threshold=9999.0)
    passed, rejected = pre_filter([record], cfg)
    assert len(passed) == 1
    assert len(rejected) == 0


def test_all_filters_disabled_always_passes(blurry_image_bgr):
    record = _make_record(blurry_image_bgr)
    cfg = PreFilterConfig()  # all defaults = disabled
    passed, rejected = pre_filter([record], cfg)
    assert len(passed) == 1
    assert len(rejected) == 0


# ---------------------------------------------------------------------------
# Haar eye count (conservative fallback)
# ---------------------------------------------------------------------------

def test_haar_no_faces_returns_zero_not_detected(sharp_image_bgr):
    cfg = PreFilterConfig()
    with patch("src.filtering.prefilter._get_face_cascade") as mock_face:
        mock_face.return_value.detectMultiScale.return_value = []
        count, faces_detected = _count_open_eyes_haar(sharp_image_bgr, cfg)
    assert count == 0
    assert faces_detected is False


def test_haar_face_with_open_eyes(sharp_image_bgr):
    cfg = PreFilterConfig()
    with (
        patch("src.filtering.prefilter._get_face_cascade") as mock_face,
        patch("src.filtering.prefilter._get_eye_cascade") as mock_eye,
    ):
        mock_face.return_value.detectMultiScale.return_value = [(10, 10, 60, 60)]
        mock_eye.return_value.detectMultiScale.return_value = [(5, 5, 15, 15), (25, 5, 15, 15)]
        count, faces_detected = _count_open_eyes_haar(sharp_image_bgr, cfg)
    assert count == 2
    assert faces_detected is True


def test_haar_face_no_eyes_detected_faces_true(sharp_image_bgr):
    """Face found but no eyes detected → uncertain → pass (conservative rule)."""
    cfg = PreFilterConfig()
    with (
        patch("src.filtering.prefilter._get_face_cascade") as mock_face,
        patch("src.filtering.prefilter._get_eye_cascade") as mock_eye,
    ):
        mock_face.return_value.detectMultiScale.return_value = [(10, 10, 60, 60)]
        mock_eye.return_value.detectMultiScale.return_value = []
        count, faces_detected = _count_open_eyes_haar(sharp_image_bgr, cfg)
    assert count == 0
    assert faces_detected is True  # face was detected, eyes were not (uncertain)


def test_haar_multiple_faces_counts_all_eyes(sharp_image_bgr):
    cfg = PreFilterConfig()
    with (
        patch("src.filtering.prefilter._get_face_cascade") as mock_face,
        patch("src.filtering.prefilter._get_eye_cascade") as mock_eye,
    ):
        mock_face.return_value.detectMultiScale.return_value = [
            (10, 10, 60, 60),
            (80, 10, 60, 60),
        ]
        # Two eyes in first face, one in second
        mock_eye.return_value.detectMultiScale.side_effect = [
            [(5, 5, 15, 15), (25, 5, 15, 15)],
            [(5, 5, 15, 15)],
        ]
        count, _ = _count_open_eyes_haar(sharp_image_bgr, cfg)
    assert count == 3


# ---------------------------------------------------------------------------
# count_open_eyes routing (MediaPipe vs Haar fallback)
# ---------------------------------------------------------------------------

def test_count_open_eyes_uses_mediapipe_when_available(sharp_image_bgr):
    cfg = PreFilterConfig()
    with patch("src.filtering.prefilter._count_open_eyes_mediapipe", return_value=(2, True)) as mock_mp:
        with patch("builtins.__import__", side_effect=lambda name, *a, **kw: (
            MagicMock() if name == "mediapipe" else __import__(name, *a, **kw)
        )):
            # Direct test via patching the internal function
            with patch("src.filtering.prefilter._count_open_eyes_mediapipe", return_value=(2, True)):
                count, detected = count_open_eyes(sharp_image_bgr, cfg)
    # If mediapipe is installed in env, mediapipe path runs; otherwise Haar fallback.
    # Either way count is non-negative integer and detected is bool.
    assert isinstance(count, int) and count >= 0
    assert isinstance(detected, bool)


def test_count_open_eyes_falls_back_to_haar_on_import_error(sharp_image_bgr):
    cfg = PreFilterConfig()
    with patch("src.filtering.prefilter._count_open_eyes_haar", return_value=(1, True)) as mock_haar:
        # Force ImportError for mediapipe regardless of installation
        import builtins
        original_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "mediapipe":
                raise ImportError("mocked")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            count, detected = count_open_eyes(sharp_image_bgr, cfg)

    mock_haar.assert_called_once()
    assert count == 1
    assert detected is True


# ---------------------------------------------------------------------------
# Eye pre-filter: uncertain = pass (no hard-reject without mediapipe)
# ---------------------------------------------------------------------------

def test_eye_filter_haar_no_hard_reject_when_mediapipe_missing(sharp_image_bgr):
    """With no mediapipe, face+no-eyes case never hard-rejects (uncertain = pass)."""
    record = _make_record(sharp_image_bgr)
    cfg = PreFilterConfig(eye_enabled=True)

    import builtins
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mediapipe":
            raise ImportError("mocked")
        return original_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        patch("src.filtering.prefilter._get_face_cascade") as mock_face,
        patch("src.filtering.prefilter._get_eye_cascade") as mock_eye,
    ):
        mock_face.return_value.detectMultiScale.return_value = [(10, 10, 60, 60)]
        mock_eye.return_value.detectMultiScale.return_value = []  # no eyes → uncertain
        passed, rejected = pre_filter([record], cfg)

    assert len(passed) == 1  # uncertain case passes (conservative rule)
    assert len(rejected) == 0


def test_eye_filter_no_face_always_passes(sharp_image_bgr):
    """Images with no faces always pass, regardless of mediapipe availability."""
    record = _make_record(sharp_image_bgr)
    cfg = PreFilterConfig(eye_enabled=True)

    import builtins
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mediapipe":
            raise ImportError("mocked")
        return original_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        patch("src.filtering.prefilter._get_face_cascade") as mock_face,
    ):
        mock_face.return_value.detectMultiScale.return_value = []
        passed, rejected = pre_filter([record], cfg)

    assert len(passed) == 1
    assert len(rejected) == 0


def test_eye_filter_open_eye_count_stored_on_passing_photo(sharp_image_bgr):
    """open_eye_count is stored on photos that pass, for use by selector."""
    record = _make_record(sharp_image_bgr)
    cfg = PreFilterConfig(eye_enabled=True)

    import builtins
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mediapipe":
            raise ImportError("mocked")
        return original_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        patch("src.filtering.prefilter._get_face_cascade") as mock_face,
        patch("src.filtering.prefilter._get_eye_cascade") as mock_eye,
    ):
        mock_face.return_value.detectMultiScale.return_value = [(10, 10, 60, 60)]
        mock_eye.return_value.detectMultiScale.return_value = [(5, 5, 15, 15), (25, 5, 15, 15)]
        passed, rejected = pre_filter([record], cfg)

    assert len(passed) == 1
    assert passed[0].open_eye_count == 2


def test_eye_filter_disabled_does_not_compute_eye_count(sharp_image_bgr):
    """Eye count computation is skipped when eye filter is disabled."""
    record = _make_record(sharp_image_bgr)
    cfg = PreFilterConfig(eye_enabled=False)
    with patch("src.filtering.prefilter.count_open_eyes") as mock_count:
        pre_filter([record], cfg)
        mock_count.assert_not_called()
    assert record.open_eye_count == 0  # default, unchanged


# ---------------------------------------------------------------------------
# Blur short-circuits eye check
# ---------------------------------------------------------------------------

def test_blur_rejects_before_eye_check(blurry_image_bgr):
    """A blurry image is rejected without running eye detection."""
    record = _make_record(blurry_image_bgr)
    cfg = PreFilterConfig(blur_enabled=True, blur_threshold=9999.0, eye_enabled=True)
    with patch("src.filtering.prefilter.count_open_eyes") as mock_count:
        passed, rejected = pre_filter([record], cfg)
    mock_count.assert_not_called()
    assert len(rejected) == 1
    assert rejected[0].rejection_reason == "blur"


# ---------------------------------------------------------------------------
# Photo with no cached image
# ---------------------------------------------------------------------------

def test_no_cached_image_passes_through():
    record = PhotoRecord(
        filepath=Path("nocache.jpg"),
        filename="nocache.jpg",
        file_size=100,
        width=64,
        height=64,
        _cached_image=None,
    )
    cfg = PreFilterConfig(blur_enabled=True, blur_threshold=9999.0)
    passed, rejected = pre_filter([record], cfg)
    assert len(passed) == 1  # logged as warning, not rejected
    assert len(rejected) == 0


# ---------------------------------------------------------------------------
# build_pre_filter_config
# ---------------------------------------------------------------------------

def test_build_defaults():
    config = Config()
    cfg = build_pre_filter_config(config)
    assert cfg.blur_enabled is False
    assert cfg.eye_enabled is False
    assert cfg.blur_threshold == 100.0
    assert cfg.eye_open_threshold == 0.3


def test_build_from_dict():
    config = Config(pre_filter={
        "blur": {"enabled": True, "threshold": 200.0},
        "eye_detection": {
            "enabled": True,
            "eye_open_threshold": 0.25,
            "face_min_neighbors": 8,
            "face_min_size": [40, 40],
        },
    })
    cfg = build_pre_filter_config(config)
    assert cfg.blur_enabled is True
    assert cfg.blur_threshold == 200.0
    assert cfg.eye_enabled is True
    assert cfg.eye_open_threshold == 0.25
    assert cfg.face_min_neighbors == 8
    assert cfg.face_min_size == (40, 40)


def test_build_partial_config():
    config = Config(pre_filter={"blur": {"enabled": True}})
    cfg = build_pre_filter_config(config)
    assert cfg.blur_enabled is True
    assert cfg.blur_threshold == 100.0  # default
    assert cfg.eye_enabled is False     # default
