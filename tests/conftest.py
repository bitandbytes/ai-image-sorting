"""Shared test fixtures — all images generated synthetically (no binary files)."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _save_pil(img: Image.Image, path: Path) -> Path:
    img.save(str(path))
    return path


def _make_sharp_image(size: int = 128) -> np.ndarray:
    """Create a high-contrast, sharp image (checkerboard pattern)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    tile = 8
    for y in range(0, size, tile):
        for x in range(0, size, tile):
            val = 255 if ((x // tile + y // tile) % 2 == 0) else 0
            img[y:y + tile, x:x + tile] = val
    return img


def _make_blurry_image(size: int = 128) -> np.ndarray:
    """Create a uniformly blurred grey image."""
    img = np.full((size, size, 3), 128, dtype=np.uint8)
    return cv2.GaussianBlur(img, (31, 31), 10)


def _make_overexposed_image(size: int = 128) -> np.ndarray:
    """Create a mostly-white (overexposed) image."""
    return np.full((size, size, 3), 250, dtype=np.uint8)


def _make_underexposed_image(size: int = 128) -> np.ndarray:
    """Create a mostly-black (underexposed) image."""
    return np.full((size, size, 3), 10, dtype=np.uint8)


def _make_normal_image(size: int = 128) -> np.ndarray:
    """Create a normally exposed gradient image."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(size):
        val = int(y * 255 / size)
        img[y, :] = val
    return img


def _cv2_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_source_dir(tmp_path: Path) -> Path:
    return tmp_path / "source"


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    return tmp_path / "selected_photoes"


@pytest.fixture
def sharp_image_bgr() -> np.ndarray:
    return _make_sharp_image()


@pytest.fixture
def blurry_image_bgr() -> np.ndarray:
    return _make_blurry_image()


@pytest.fixture
def overexposed_image_bgr() -> np.ndarray:
    return _make_overexposed_image()


@pytest.fixture
def underexposed_image_bgr() -> np.ndarray:
    return _make_underexposed_image()


@pytest.fixture
def normal_image_bgr() -> np.ndarray:
    return _make_normal_image()


@pytest.fixture
def sharp_image_path(tmp_path: Path) -> Path:
    img = _cv2_to_pil(_make_sharp_image())
    return _save_pil(img, tmp_path / "sharp.jpg")


@pytest.fixture
def blurry_image_path(tmp_path: Path) -> Path:
    img = _cv2_to_pil(_make_blurry_image())
    return _save_pil(img, tmp_path / "blurry.jpg")


@pytest.fixture
def normal_image_path(tmp_path: Path) -> Path:
    img = _cv2_to_pil(_make_normal_image())
    return _save_pil(img, tmp_path / "normal.jpg")
