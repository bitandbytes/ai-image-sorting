"""Generates summary reports of the sorting process."""

import json
import logging
from pathlib import Path
from typing import List, Optional

from src.models.cluster import Cluster

logger = logging.getLogger(__name__)


def generate_report(
    clusters: List[Cluster],
    operations: List[dict],
    total_scanned: int,
    total_pre_filtered: int,
    elapsed_seconds: float,
) -> dict:
    """Generate a JSON-serializable summary report.

    Args:
        clusters: All clusters with selected photos.
        operations: File operation records from mover.
        total_scanned: Total number of image files found.
        total_pre_filtered: Images rejected by the pre-filter stage.
        elapsed_seconds: Total pipeline execution time.

    Returns:
        Report dictionary.
    """
    total_selected = sum(len(c.selected) for c in clusters)
    successful_ops = sum(1 for o in operations if o["action"] != "error")
    failed_ops = sum(1 for o in operations if o["action"] == "error")

    return {
        "summary": {
            "total_scanned": total_scanned,
            "pre_filtered": total_pre_filtered,
            "total_loaded": sum(c.size for c in clusters),
            "clusters_formed": len(clusters),
            "multi_photo_clusters": sum(1 for c in clusters if c.size > 1),
            "singleton_clusters": sum(1 for c in clusters if c.size == 1),
            "photos_selected": total_selected,
            "files_moved": successful_ops,
            "errors": failed_ops,
            "elapsed_seconds": round(elapsed_seconds, 2),
        },
        "clusters": [c.to_dict() for c in clusters],
        "operations": operations,
    }


def print_summary(report: dict) -> None:
    """Print a human-readable summary to stdout."""
    s = report["summary"]
    print("\n" + "=" * 50)
    print("  AI Image Sorting — Summary")
    print("=" * 50)
    print(f"  Images scanned:       {s['total_scanned']}")
    if s.get("pre_filtered", 0) > 0:
        print(f"  Pre-filter rejected:  {s['pre_filtered']}")
    print(f"  Images loaded:        {s['total_loaded']}")
    print(f"  Clusters formed:      {s['clusters_formed']}")
    print(f"    Multi-photo:        {s['multi_photo_clusters']}")
    print(f"    Singletons:         {s['singleton_clusters']}")
    print(f"  Photos selected:      {s['photos_selected']}")
    print(f"  Files moved/copied:   {s['files_moved']}")
    if s["errors"] > 0:
        print(f"  Errors:               {s['errors']}")
    print(f"  Time elapsed:         {s['elapsed_seconds']}s")
    print("=" * 50 + "\n")


def save_report(report: dict, path: Path) -> None:
    """Save report as JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"Report saved to {path}")
