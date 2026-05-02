"""Command-line interface for AI Image Sorting."""

import argparse
import logging
import sys
from pathlib import Path

from src.config import Config
from src.pipeline import Pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-image-sort",
        description="Sort and curate photos by clustering similar images and selecting the best representatives.",
    )
    parser.add_argument(
        "source",
        help="Source directory containing photos to sort",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output directory for selected photos (default: ./selected_photoes)",
    )
    parser.add_argument(
        "-c", "--config",
        default=None,
        help="Path to YAML config file (default: ./config.yaml)",
    )
    parser.add_argument(
        "--max-per-cluster",
        type=int,
        default=None,
        help="Max photos to select per cluster (default: 2)",
    )
    parser.add_argument(
        "--dbscan-eps",
        type=float,
        default=None,
        help="DBSCAN epsilon cosine distance threshold (default: 0.30)",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=None,
        help="DBSCAN min_samples (default: 2)",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of moving them",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and report without moving files",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Path to write JSON report",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose/debug logging",
    )
    return parser


def setup_logging(level: str, log_file: Path = None) -> None:
    """Configure logging for the application."""
    handlers = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(str(log_file)))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )


def main() -> int:
    """CLI entry point. Returns exit code."""
    parser = build_parser()
    args = parser.parse_args()

    # Load config from file, then merge CLI overrides
    config_path = Path(args.config) if args.config else Path("config.yaml")
    config = Config.from_yaml(config_path)
    config.merge_cli(args)

    # Setup logging
    setup_logging(config.log_level, config.log_file)

    # Validate
    try:
        config.validate()
    except ValueError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 1

    # Run pipeline
    try:
        pipeline = Pipeline(config)
        pipeline.run()
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as e:
        logging.getLogger(__name__).error(f"Pipeline failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
