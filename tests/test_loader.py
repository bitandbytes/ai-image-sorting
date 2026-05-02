"""Tests for src/ingestion/loader.py"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.ingestion.loader import load_photo_record, load_all_photos, load_images, compute_embeddings


def _write_test_image(path: Path, size: int = 64) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(
        np.random.randint(0, 255, (size, size, 3), dtype=np.uint8),
        mode="RGB",
    )
    img.save(str(path))
    return path


def test_load_returns_photo_record(tmp_path: Path):
    img_path = _write_test_image(tmp_path / "test.jpg")
    record = load_photo_record(img_path)

    assert record is not None
    assert record.filepath == img_path
    assert record.filename == "test.jpg"
    assert record.width == 64
    assert record.height == 64
    assert record.embedding is not None
    assert record.embedding.dtype == np.float32
    assert record.file_size > 0


def test_load_invalid_path_returns_none():
    record = load_photo_record(Path("/nonexistent/fake.jpg"))
    assert record is None


def test_load_all_skips_invalid(tmp_path: Path):
    good = _write_test_image(tmp_path / "good.jpg")
    bad = Path("/nonexistent/bad.jpg")

    records = load_all_photos([good, bad])
    assert len(records) == 1
    assert records[0].filename == "good.jpg"


def test_load_multiple(tmp_path: Path):
    paths = [_write_test_image(tmp_path / f"img{i}.jpg") for i in range(5)]
    records = load_all_photos(paths)
    assert len(records) == 5


def test_load_images_no_embedding(tmp_path: Path):
    img_path = _write_test_image(tmp_path / "test.jpg")
    records = load_images([img_path])
    assert len(records) == 1
    assert records[0].embedding is None
    assert records[0]._cached_image is not None


def test_compute_embeddings_fills_embedding(tmp_path: Path):
    img_path = _write_test_image(tmp_path / "test.jpg")
    records = load_images([img_path])
    result = compute_embeddings(records)
    assert len(result) == 1
    assert result[0].embedding is not None
    assert result[0].embedding.dtype == np.float32


def test_compute_embeddings_drops_invalid():
    from src.models.photo import PhotoRecord
    bad = PhotoRecord(
        filepath=Path("/nonexistent/fake.jpg"),
        filename="fake.jpg",
        file_size=0,
        width=64,
        height=64,
    )
    result = compute_embeddings([bad])
    assert len(result) == 0
