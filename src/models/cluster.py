from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from src.models.photo import PhotoRecord


@dataclass
class Cluster:
    """A group of visually similar photos."""
    cluster_id: int
    photos: List[PhotoRecord] = field(default_factory=list)
    selected: List[PhotoRecord] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.photos)

    def to_dict(self) -> dict:
        return {
            "cluster_id": self.cluster_id,
            "size": self.size,
            "photos": [p.to_dict() for p in self.photos],
            "selected": [p.to_dict() for p in self.selected],
        }
