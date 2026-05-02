"""Integration test: runs the full pipeline on a synthetic photo collection."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import Config
from src.pipeline import Pipeline


def _write_image(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(str(path))
    return path


def _checkerboard(size: int = 64, tile: int = 8) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for y in range(0, size, tile):
        for x in range(0, size, tile):
            val = 255 if ((x // tile + y // tile) % 2 == 0) else 0
            img[y:y + tile, x:x + tile] = val
    return img


def _slightly_modified(base: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(-5, 5, base.shape, dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def photo_collection(tmp_path: Path) -> tuple:
    """Create a collection of 8 synthetic photos:
    - 3 variations of a checkerboard (similar cluster)
    - 3 variations of a gradient (another cluster)
    - 2 unique images (singletons)
    """
    source = tmp_path / "source"
    output = tmp_path / "selected_photoes"

    base_checker = _checkerboard(64)
    base_gradient = np.zeros((64, 64, 3), dtype=np.uint8)
    base_gradient[:, :, 0] = np.tile(np.arange(64), (64, 1))

    files = []
    for i in range(3):
        files.append(_write_image(source / f"checker_{i}.jpg", _slightly_modified(base_checker, i)))
    for i in range(3):
        files.append(_write_image(source / f"gradient_{i}.jpg", _slightly_modified(base_gradient, i + 10)))

    # Unique images
    rng = np.random.default_rng(99)
    files.append(_write_image(source / "unique_1.jpg", rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)))
    rng2 = np.random.default_rng(100)
    files.append(_write_image(source / "unique_2.jpg", rng2.integers(0, 255, (64, 64, 3), dtype=np.uint8)))

    return source, output


def test_pipeline_runs_without_error(photo_collection, tmp_path):
    source, output = photo_collection
    config = Config(
        source_dir=source,
        output_dir=output,
        copy_mode=True,
        dry_run=False,
        score_weights={"sharpness": 0.50, "composition": 0.50, "brisque": 0.0, "exposure": 0.0},
        dbscan_eps=10.0,
        dbscan_min_samples=2,
        max_per_cluster=2,
        max_image_dimension=128,
    )
    report = Pipeline(config).run()
    assert isinstance(report, dict)
    assert report["summary"]["total_scanned"] == 8


def test_pipeline_selects_files(photo_collection):
    source, output = photo_collection
    config = Config(
        source_dir=source,
        output_dir=output,
        copy_mode=True,
        dry_run=False,
        score_weights={"sharpness": 0.50, "composition": 0.50, "brisque": 0.0, "exposure": 0.0},
        dbscan_eps=10.0,
        dbscan_min_samples=2,
        max_per_cluster=1,
        max_image_dimension=128,
    )
    Pipeline(config).run()

    selected = list(output.glob("*.jpg"))
    assert len(selected) >= 1


def test_dry_run_moves_nothing(photo_collection):
    source, output = photo_collection
    config = Config(
        source_dir=source,
        output_dir=output,
        copy_mode=False,
        dry_run=True,
        score_weights={"sharpness": 0.50, "composition": 0.50, "brisque": 0.0, "exposure": 0.0},
        dbscan_eps=10.0,
        dbscan_min_samples=2,
        max_per_cluster=2,
        max_image_dimension=128,
    )
    Pipeline(config).run()

    # Output dir should not have been created (or be empty)
    if output.exists():
        assert len(list(output.glob("*"))) == 0


def test_report_summary_keys(photo_collection):
    source, output = photo_collection
    config = Config(
        source_dir=source,
        output_dir=output,
        copy_mode=True,
        dry_run=False,
        score_weights={"sharpness": 0.50, "composition": 0.50, "brisque": 0.0, "exposure": 0.0},
        dbscan_eps=10.0,
        dbscan_min_samples=2,
        max_per_cluster=2,
        max_image_dimension=128,
    )
    report = Pipeline(config).run()

    summary_keys = {"total_scanned", "pre_filtered", "clusters_formed", "photos_selected", "elapsed_seconds"}
    assert summary_keys.issubset(report["summary"].keys())
