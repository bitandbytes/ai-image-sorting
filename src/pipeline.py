"""Main pipeline orchestrator."""

import logging
import time

from src.clustering.dbscan import cluster_photos
from src.config import Config
from src.filtering.prefilter import build_pre_filter_config, pre_filter
from src.hashing.distance import compute_distance_matrix
from src.hashing.embeddings import configure as configure_embedding_model
from src.ingestion.loader import compute_embeddings, load_images
from src.ingestion.scanner import scan_directory
from src.output.mover import move_selected
from src.output.report import generate_report, print_summary, save_report
from src.scoring.aggregator import ScoreAggregator
from src.selection.selector import select_representatives

logger = logging.getLogger(__name__)


class Pipeline:
    """Orchestrates the full photo sorting pipeline."""

    def __init__(self, config: Config):
        self.config = config

    def run(self) -> dict:
        """Execute the full pipeline and return the report.

        Steps:
            1. Scan source directory for images
            2. Load all photos (pixels + EXIF, no embedding)
            2b. Pre-filter: reject blurry / closed-eye images
            2c. Compute CLIP embeddings for survivors
            3. Compute pairwise distance matrix
            4. Cluster with DBSCAN
            5. Score all photos
            6. Select representatives from each cluster
            7. Move/copy selected to output
            8. Generate and return report
        """
        start_time = time.time()

        # Step 1: Scan
        logger.info(f"Scanning {self.config.source_dir}...")
        filepaths = scan_directory(
            self.config.source_dir, self.config.supported_extensions
        )
        total_scanned = len(filepaths)

        if total_scanned == 0:
            logger.warning("No images found in source directory")
            report = generate_report([], [], total_scanned, 0, 0.0)
            print_summary(report)
            return report

        # Step 2: Load (pixels + EXIF; no embedding yet)
        configure_embedding_model(self.config.embedding_model)
        logger.info("Loading images...")
        photos = load_images(filepaths)

        if len(photos) == 0:
            logger.warning("No photos could be loaded")
            report = generate_report([], [], total_scanned, 0, 0.0)
            print_summary(report)
            return report

        # Step 2b: Pre-filter (blur / eye detection) — before expensive CLIP embedding
        pf_config = build_pre_filter_config(self.config)
        rejected_photos: list = []
        if pf_config.blur_enabled or pf_config.eye_enabled:
            logger.info("Running pre-filters...")
            photos, rejected_photos = pre_filter(photos, pf_config)
            if len(photos) == 0:
                logger.warning("All photos rejected by pre-filters")
                report = generate_report([], [], total_scanned, len(rejected_photos), 0.0)
                print_summary(report)
                return report

        # Step 2c: Compute CLIP embeddings for surviving photos
        logger.info(
            f"Computing embeddings for {len(photos)} photos "
            f"(model: {self.config.embedding_model})..."
        )
        photos = compute_embeddings(photos)

        if len(photos) == 0:
            logger.warning("No photos remained after embedding")
            report = generate_report([], [], total_scanned, len(rejected_photos), 0.0)
            print_summary(report)
            return report

        # Step 3: Distance Matrix
        logger.info("Computing distance matrix...")
        distance_matrix = compute_distance_matrix(photos)

        # Step 4: Cluster
        logger.info("Clustering photos...")
        clusters = cluster_photos(
            photos,
            distance_matrix,
            eps=self.config.dbscan_eps,
            min_samples=self.config.dbscan_min_samples,
        )

        # Step 5: Score
        logger.info("Scoring photos...")
        aggregator = ScoreAggregator(
            weights=self.config.score_weights,
            max_dimension=self.config.max_image_dimension,
        )
        all_photos = [p for c in clusters for p in c.photos]
        aggregator.score_all(all_photos)
        # Free cached images to release memory
        for p in all_photos:
            p._cached_image = None

        # Step 6: Select
        logger.info("Selecting best photos...")
        clusters = select_representatives(
            clusters,
            max_per_cluster=self.config.max_per_cluster,
            diversity_threshold=self.config.diversity_threshold,
        )

        # Step 7: Move/Copy
        operations = []
        if not self.config.dry_run:
            logger.info(
                f"{'Copying' if self.config.copy_mode else 'Moving'} "
                f"selected photos to {self.config.output_dir}..."
            )
            operations = move_selected(
                clusters,
                self.config.output_dir,
                copy_mode=self.config.copy_mode,
            )
        else:
            logger.info("Dry run — skipping file operations")

        # Step 8: Report
        elapsed = time.time() - start_time
        report = generate_report(clusters, operations, total_scanned, len(rejected_photos), elapsed)
        print_summary(report)

        if self.config.report_path:
            save_report(report, self.config.report_path)

        return report
