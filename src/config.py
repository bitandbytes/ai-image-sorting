"""Configuration loading and validation."""

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Set

import yaml

logger = logging.getLogger(__name__)

DEFAULT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".heic", ".webp", ".bmp"}

DEFAULT_WEIGHTS = {
    "sharpness": 0.30,
    "composition": 0.20,
    "brisque": 0.35,
    "exposure": 0.15,
}


@dataclass
class Config:
    """Application configuration with defaults, YAML overrides, and CLI overrides."""
    source_dir: Optional[Path] = None
    output_dir: Optional[Path] = None
    copy_mode: bool = False
    dry_run: bool = False
    supported_extensions: Set[str] = field(default_factory=lambda: DEFAULT_EXTENSIONS.copy())
    embedding_model: str = "clip"
    dbscan_eps: float = 0.30
    dbscan_min_samples: int = 2
    max_per_cluster: int = 2
    diversity_threshold: float = 0.10
    score_weights: Dict[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())
    max_image_dimension: int = 2048
    log_level: str = "INFO"
    log_file: Optional[Path] = None
    report_path: Optional[Path] = None
    pre_filter: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        """Load configuration from a YAML file."""
        config = cls()

        if not path.exists():
            logger.debug(f"Config file not found: {path}")
            return config

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        if data.get("source_dir"):
            config.source_dir = Path(data["source_dir"])
        if data.get("output_dir"):
            config.output_dir = Path(data["output_dir"])
        if "copy_mode" in data:
            config.copy_mode = bool(data["copy_mode"])
        if "dry_run" in data:
            config.dry_run = bool(data["dry_run"])
        if "supported_extensions" in data:
            config.supported_extensions = set(data["supported_extensions"])
        if "embedding_model" in data:
            config.embedding_model = str(data["embedding_model"])
        if "dbscan_eps" in data:
            config.dbscan_eps = float(data["dbscan_eps"])
        if "dbscan_min_samples" in data:
            config.dbscan_min_samples = int(data["dbscan_min_samples"])
        if "max_per_cluster" in data:
            config.max_per_cluster = int(data["max_per_cluster"])
        if "diversity_threshold" in data:
            config.diversity_threshold = float(data["diversity_threshold"])
        if "score_weights" in data:
            config.score_weights = data["score_weights"]
        if "max_image_dimension" in data:
            config.max_image_dimension = int(data["max_image_dimension"])
        if "log_level" in data:
            config.log_level = str(data["log_level"]).upper()
        if data.get("log_file"):
            config.log_file = Path(data["log_file"])
        if data.get("report_path"):
            config.report_path = Path(data["report_path"])
        if "pre_filter" in data:
            config.pre_filter = data["pre_filter"] or {}

        return config

    def merge_cli(self, args: argparse.Namespace) -> "Config":
        """Merge CLI arguments into this config. CLI values take precedence."""
        if hasattr(args, "source") and args.source:
            self.source_dir = Path(args.source)
        if hasattr(args, "output") and args.output:
            self.output_dir = Path(args.output)
        if hasattr(args, "copy") and args.copy:
            self.copy_mode = True
        if hasattr(args, "dry_run") and args.dry_run:
            self.dry_run = True
        if hasattr(args, "max_per_cluster") and args.max_per_cluster is not None:
            self.max_per_cluster = args.max_per_cluster
        if hasattr(args, "dbscan_eps") and args.dbscan_eps is not None:
            self.dbscan_eps = args.dbscan_eps
        if hasattr(args, "min_cluster_size") and args.min_cluster_size is not None:
            self.dbscan_min_samples = args.min_cluster_size
        if hasattr(args, "report") and args.report:
            self.report_path = Path(args.report)
        if hasattr(args, "verbose") and args.verbose:
            self.log_level = "DEBUG"

        return self

    def validate(self) -> None:
        """Validate configuration. Raises ValueError on invalid config."""
        if self.source_dir is None:
            raise ValueError("source_dir is required. Provide via CLI or config file.")
        if not self.source_dir.is_dir():
            raise ValueError(f"Source directory does not exist: {self.source_dir}")
        if self.output_dir is None:
            self.output_dir = self.source_dir / "selected_photoes"
        if self.dbscan_eps <= 0:
            raise ValueError(f"dbscan_eps must be > 0, got {self.dbscan_eps}")

        weight_sum = sum(self.score_weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            raise ValueError(
                f"score_weights must sum to 1.0, got {weight_sum}: {self.score_weights}"
            )
