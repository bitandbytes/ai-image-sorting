"""Tests for src/hashing/embeddings.py and src/hashing/distance.py"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.hashing.distance import compute_distance_matrix
from src.hashing.embeddings import compute_embedding
from src.models.photo import PhotoRecord


def _solid_pil(color: tuple, size: int = 64) -> Image.Image:
    return Image.new("RGB", (size, size), color)


def _make_photo_with_embedding(name: str, color: tuple) -> PhotoRecord:
    embedding = compute_embedding(_solid_pil(color))
    return PhotoRecord(
        filepath=Path(f"{name}.jpg"),
        filename=f"{name}.jpg",
        file_size=100,
        width=64,
        height=64,
        embedding=embedding,
    )


def test_embedding_returns_ndarray():
    emb = compute_embedding(_solid_pil((100, 150, 200)))
    assert isinstance(emb, np.ndarray)
    assert emb.dtype == np.float32
    assert emb.ndim == 1
    assert len(emb) > 0  # 192 (fallback) or 512 (CLIP)


def test_embedding_is_normalized():
    emb = compute_embedding(_solid_pil((80, 80, 80)))
    norm = np.linalg.norm(emb)
    assert abs(norm - 1.0) < 1e-5


def test_identical_images_have_low_distance():
    img = _solid_pil((100, 100, 100))
    e1 = compute_embedding(img)
    e2 = compute_embedding(img)
    dist = float(1.0 - np.dot(e1, e2))
    assert dist < 0.01  # nearly 0 for identical images


def test_distance_matrix_shape():
    n = 4
    photos = [_make_photo_with_embedding(f"p{i}", (i * 50, i * 50, i * 50)) for i in range(n)]
    matrix = compute_distance_matrix(photos)
    assert matrix.shape == (n, n)


def test_distance_matrix_dtype_float():
    photos = [_make_photo_with_embedding(f"p{i}", (i * 60, 0, 0)) for i in range(3)]
    matrix = compute_distance_matrix(photos)
    assert matrix.dtype == np.float32


def test_distance_matrix_diagonal_zero():
    photos = [_make_photo_with_embedding(f"p{i}", (i * 80, 0, 0)) for i in range(3)]
    matrix = compute_distance_matrix(photos)
    assert np.allclose(np.diag(matrix), 0.0, atol=1e-5)


def test_distance_matrix_symmetric():
    photos = [_make_photo_with_embedding(f"p{i}", (i * 60, i * 30, 0)) for i in range(3)]
    matrix = compute_distance_matrix(photos)
    assert np.allclose(matrix, matrix.T, atol=1e-5)


def test_distance_matrix_values_in_range():
    photos = [_make_photo_with_embedding(f"p{i}", (i * 50, 0, 0)) for i in range(3)]
    matrix = compute_distance_matrix(photos)
    assert np.all(matrix >= -1e-5)
    assert np.all(matrix <= 2.0 + 1e-5)
