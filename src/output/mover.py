"""Moves or copies selected photos to the output directory."""

import logging
import shutil
from pathlib import Path
from typing import List

from src.models.cluster import Cluster

logger = logging.getLogger(__name__)


def move_selected(
    clusters: List[Cluster],
    output_dir: Path,
    copy_mode: bool = False,
) -> List[dict]:
    """Move or copy selected photos to the output directory.

    Handles filename collisions by appending _1, _2, etc.

    Args:
        clusters: Clusters with selected photos.
        output_dir: Destination directory.
        copy_mode: If True, copy instead of move.

    Returns:
        List of operation records with source, destination, and action.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    operations = []
    action = "copy" if copy_mode else "move"
    # Seed with files already present in the output directory
    used_names: set = {p.name for p in output_dir.iterdir() if p.is_file()}

    for cluster in clusters:
        for photo in cluster.selected:
            dest_name = _unique_name(photo.filepath.name, used_names)
            used_names.add(dest_name)
            dest_path = output_dir / dest_name

            try:
                if copy_mode:
                    shutil.copy2(str(photo.filepath), str(dest_path))
                else:
                    shutil.move(str(photo.filepath), str(dest_path))

                operations.append({
                    "source": str(photo.filepath),
                    "destination": str(dest_path),
                    "action": action,
                })
                logger.debug(f"{action}: {photo.filepath} -> {dest_path}")
            except Exception as e:
                logger.error(f"Failed to {action} {photo.filepath}: {e}")
                operations.append({
                    "source": str(photo.filepath),
                    "destination": str(dest_path),
                    "action": "error",
                    "error": str(e),
                })

    logger.info(
        f"{action.capitalize()}d {sum(1 for o in operations if o['action'] != 'error')} "
        f"photos to {output_dir}"
    )
    return operations


def _unique_name(name: str, used: set) -> str:
    """Generate a unique filename by appending _N suffix if needed."""
    if name not in used:
        return name

    stem = Path(name).stem
    suffix = Path(name).suffix
    counter = 1
    while True:
        candidate = f"{stem}_{counter}{suffix}"
        if candidate not in used:
            return candidate
        counter += 1
