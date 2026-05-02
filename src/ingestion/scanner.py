"""Discovers image files in a source directory."""

import logging
from pathlib import Path
from typing import List, Set

logger = logging.getLogger(__name__)


def scan_directory(source: Path, extensions: Set[str]) -> List[Path]:
    """Recursively find all image files in source directory.

    Args:
        source: Root directory to scan.
        extensions: Set of lowercase extensions including dot (e.g., {".jpg", ".png"}).

    Returns:
        Sorted list of absolute paths to image files.
    """
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")

    images = []
    for path in source.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            images.append(path.resolve())

    images.sort(key=lambda p: p.name.lower())
    logger.info(f"Found {len(images)} images in {source}")
    return images
