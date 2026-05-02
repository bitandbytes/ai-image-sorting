"""Tests for src/ingestion/scanner.py"""

from pathlib import Path

import pytest

from src.ingestion.scanner import scan_directory


def test_finds_jpg_files(tmp_path: Path):
    (tmp_path / "a.jpg").write_bytes(b"")
    (tmp_path / "b.jpeg").write_bytes(b"")
    (tmp_path / "c.txt").write_bytes(b"")

    results = scan_directory(tmp_path, {".jpg", ".jpeg"})
    names = [p.name for p in results]

    assert "a.jpg" in names
    assert "b.jpeg" in names
    assert "c.txt" not in names


def test_recursive_scan(tmp_path: Path):
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "nested.png").write_bytes(b"")

    results = scan_directory(tmp_path, {".png"})
    assert any(p.name == "nested.png" for p in results)


def test_sorted_by_name(tmp_path: Path):
    (tmp_path / "z.jpg").write_bytes(b"")
    (tmp_path / "a.jpg").write_bytes(b"")
    (tmp_path / "m.jpg").write_bytes(b"")

    results = scan_directory(tmp_path, {".jpg"})
    names = [p.name for p in results]
    assert names == sorted(names, key=str.lower)


def test_empty_directory(tmp_path: Path):
    results = scan_directory(tmp_path, {".jpg"})
    assert results == []


def test_missing_directory():
    with pytest.raises(FileNotFoundError):
        scan_directory(Path("/nonexistent/path"), {".jpg"})
