"""Tests for src/output/mover.py"""

from pathlib import Path

import pytest

from src.models.cluster import Cluster
from src.models.photo import PhotoRecord
from src.models.score import ScoreBreakdown
from src.output.mover import move_selected, _unique_name


def _make_image_file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"FAKE_IMAGE_DATA")
    return path


def _selected_cluster(tmp_path: Path, names: list) -> Cluster:
    photos = []
    for name in names:
        filepath = _make_image_file(tmp_path / name)
        p = PhotoRecord(
            filepath=filepath,
            filename=name,
            file_size=100,
            width=10,
            height=10,
        )
        p.scores = ScoreBreakdown(final_score=0.8)
        p.selected = True
        photos.append(p)
    cluster = Cluster(cluster_id=0, photos=photos, selected=photos)
    return cluster


def test_move_creates_output_dir(tmp_path: Path):
    output_dir = tmp_path / "output" / "selected_photoes"
    cluster = _selected_cluster(tmp_path / "src", ["photo.jpg"])

    move_selected([cluster], output_dir, copy_mode=False)

    assert output_dir.is_dir()


def test_move_transfers_file(tmp_path: Path):
    output_dir = tmp_path / "out"
    cluster = _selected_cluster(tmp_path / "src", ["img.jpg"])
    source = cluster.selected[0].filepath

    move_selected([cluster], output_dir, copy_mode=False)

    assert (output_dir / "img.jpg").exists()
    assert not source.exists()  # moved, not copied


def test_copy_keeps_original(tmp_path: Path):
    output_dir = tmp_path / "out"
    cluster = _selected_cluster(tmp_path / "src", ["img.jpg"])
    source = cluster.selected[0].filepath

    move_selected([cluster], output_dir, copy_mode=True)

    assert (output_dir / "img.jpg").exists()
    assert source.exists()  # still there after copy


def test_collision_handling(tmp_path: Path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    # Pre-create a file with the same name in output
    (output_dir / "img.jpg").write_bytes(b"existing")

    cluster = _selected_cluster(tmp_path / "src", ["img.jpg"])
    move_selected([cluster], output_dir, copy_mode=True)

    # Should have created img_1.jpg instead
    assert (output_dir / "img_1.jpg").exists()


def test_unique_name_no_collision():
    assert _unique_name("photo.jpg", set()) == "photo.jpg"


def test_unique_name_with_collision():
    used = {"photo.jpg", "photo_1.jpg"}
    assert _unique_name("photo.jpg", used) == "photo_2.jpg"
