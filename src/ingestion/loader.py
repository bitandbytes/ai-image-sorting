"""Loads images, extracts EXIF metadata, and computes embeddings."""

import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.hashing.embeddings import compute_embedding
from src.models.photo import PhotoRecord

logger = logging.getLogger(__name__)


def extract_exif(filepath: Path) -> dict:
    """Extract EXIF metadata from an image file.

    Returns dict with available fields: timestamp, gps, camera_model, orientation.
    Returns empty dict on failure.
    """
    try:
        import piexif

        exif_dict = piexif.load(str(filepath))
        result = {}

        # Timestamp
        if piexif.ExifIFD.DateTimeOriginal in exif_dict.get("Exif", {}):
            raw = exif_dict["Exif"][piexif.ExifIFD.DateTimeOriginal]
            result["timestamp"] = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)

        # GPS
        gps_data = exif_dict.get("GPS", {})
        if gps_data:
            result["gps"] = {str(k): str(v) for k, v in gps_data.items()}

        # Camera model
        if piexif.ImageIFD.Model in exif_dict.get("0th", {}):
            raw = exif_dict["0th"][piexif.ImageIFD.Model]
            result["camera_model"] = raw.decode("utf-8").strip("\x00") if isinstance(raw, bytes) else str(raw)

        # Orientation
        if piexif.ImageIFD.Orientation in exif_dict.get("0th", {}):
            result["orientation"] = exif_dict["0th"][piexif.ImageIFD.Orientation]

        return result
    except Exception as e:
        logger.debug(f"EXIF extraction failed for {filepath}: {e}")
        return {}


def load_photo_record(filepath: Path) -> Optional[PhotoRecord]:
    """Load a single image, compute embedding, and create a PhotoRecord.

    Returns None if the image cannot be loaded.
    """
    try:
        with Image.open(filepath) as img:
            img.load()
            width, height = img.size
            embedding = compute_embedding(img)
            # Cache as BGR array for scoring step (avoids second disk read)
            rgb_array = np.array(img.convert("RGB"))
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        exif = extract_exif(filepath)
        file_size = filepath.stat().st_size

        return PhotoRecord(
            filepath=filepath,
            filename=filepath.name,
            file_size=file_size,
            width=width,
            height=height,
            exif=exif,
            embedding=embedding,
            _cached_image=bgr_array,
        )
    except Exception as e:
        logger.warning(f"Failed to load {filepath}: {e}")
        return None


def _load_image_record(filepath: Path) -> Optional[PhotoRecord]:
    """Load pixel data and EXIF for a single image; no embedding computed."""
    try:
        with Image.open(filepath) as img:
            img.load()
            width, height = img.size
            rgb_array = np.array(img.convert("RGB"))
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        exif = extract_exif(filepath)
        file_size = filepath.stat().st_size

        return PhotoRecord(
            filepath=filepath,
            filename=filepath.name,
            file_size=file_size,
            width=width,
            height=height,
            exif=exif,
            embedding=None,
            _cached_image=bgr_array,
        )
    except Exception as e:
        logger.warning(f"Failed to load {filepath}: {e}")
        return None


def load_images(filepaths: List[Path]) -> List[PhotoRecord]:
    """Load pixel data and EXIF for all images. No embeddings computed yet."""
    photos = []
    for fp in tqdm(filepaths, desc="Loading images", unit="img"):
        record = _load_image_record(fp)
        if record is not None:
            photos.append(record)

    logger.info(f"Loaded {len(photos)}/{len(filepaths)} images successfully")
    return photos


def compute_embeddings(photos: List[PhotoRecord]) -> List[PhotoRecord]:
    """Compute and attach CLIP embeddings for all PhotoRecords.

    Re-opens each file from disk because _cached_image is BGR numpy (not PIL).
    Photos that fail to embed are removed and logged. Returns the surviving list.
    """
    survivors: List[PhotoRecord] = []
    for photo in tqdm(photos, desc="Computing embeddings", unit="img"):
        try:
            with Image.open(photo.filepath) as img:
                img.load()
                photo.embedding = compute_embedding(img)
            survivors.append(photo)
        except Exception as e:
            logger.warning(f"Embedding failed for {photo.filepath}, skipping: {e}")
    return survivors


def load_all_photos(filepaths: List[Path]) -> List[PhotoRecord]:
    """Load all images (pixels + EXIF + embeddings). Skips files that fail to load."""
    photos = load_images(filepaths)
    return compute_embeddings(photos)
