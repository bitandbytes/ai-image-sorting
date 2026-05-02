from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from src.models.score import ScoreBreakdown


@dataclass
class PhotoRecord:
    """Represents a single photo with its metadata, embedding, and scores."""
    filepath: Path
    filename: str
    file_size: int
    width: int
    height: int
    exif: dict = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None  # L2-normalized float32 vector
    _cached_image: Optional[np.ndarray] = field(default=None, repr=False)
    scores: Optional[ScoreBreakdown] = None
    cluster_id: Optional[int] = None
    selected: bool = False
    rejection_reason: Optional[str] = None  # "blur" | "closed_eyes" | None
    open_eye_count: int = 0  # open eyes detected; 0 = no faces / uncertain

    def to_dict(self) -> dict:
        return {
            "filepath": str(self.filepath),
            "filename": self.filename,
            "file_size": self.file_size,
            "width": self.width,
            "height": self.height,
            "cluster_id": self.cluster_id,
            "selected": self.selected,
            "rejection_reason": self.rejection_reason,
            "open_eye_count": self.open_eye_count,
            "scores": self.scores.to_dict() if self.scores else None,
        }
