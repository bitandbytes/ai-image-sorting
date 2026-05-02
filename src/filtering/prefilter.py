"""Pre-filter stage: hard-rejects blurry images and closed-eye face photos
before the expensive CLIP embedding step."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from src.models.photo import PhotoRecord

logger = logging.getLogger(__name__)

# Lazy-loaded Haar cascades (bundled with opencv-python)
_face_cascade: Optional[cv2.CascadeClassifier] = None
_eye_cascade: Optional[cv2.CascadeClassifier] = None


@dataclass
class PreFilterConfig:
    blur_enabled: bool = False
    blur_threshold: float = 100.0
    eye_enabled: bool = False
    eye_open_threshold: float = 0.3   # MediaPipe probability; below = closed
    face_scale_factor: float = 1.1
    face_min_neighbors: int = 5
    face_min_size: tuple = field(default_factory=lambda: (30, 30))
    eye_min_neighbors: int = 10


def _get_face_cascade() -> cv2.CascadeClassifier:
    global _face_cascade
    if _face_cascade is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(path)
        if _face_cascade.empty():
            raise RuntimeError(f"Failed to load face cascade from {path}")
    return _face_cascade


def _get_eye_cascade() -> cv2.CascadeClassifier:
    global _eye_cascade
    if _eye_cascade is None:
        path = cv2.data.haarcascades + "haarcascade_eye.xml"
        _eye_cascade = cv2.CascadeClassifier(path)
        if _eye_cascade.empty():
            raise RuntimeError(f"Failed to load eye cascade from {path}")
    return _eye_cascade


def _is_blurry(image: np.ndarray, threshold: float) -> bool:
    """Return True if Laplacian variance is below threshold (image is too blurry)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < threshold


def _count_open_eyes_mediapipe(image_bgr: np.ndarray, threshold: float) -> Tuple[int, bool]:
    """Count open eyes using MediaPipe Face Mesh blendshape probabilities.

    Returns (open_eye_count, faces_detected).
    Only available when mediapipe is installed.
    """
    import mediapipe as mp

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=10,
        refine_landmarks=True,
    )
    results = face_mesh.process(image_rgb)
    face_mesh.close()

    if not results.multi_face_landmarks:
        return 0, False

    # Blendshape indices for eye openness (requires refine_landmarks=True)
    # MediaPipe Face Mesh provides LEFT_EYE_BLINK and RIGHT_EYE_BLINK blendshapes.
    # We check face_blendshapes via the FaceMesh solution with attention mesh.
    # Fallback: use landmark geometry (eye aspect ratio) when blendshapes unavailable.
    open_count = 0
    for face_landmarks in results.multi_face_landmarks:
        # Eye Aspect Ratio from MediaPipe landmarks (indices for left/right eye)
        # Left eye: 362, 385, 387, 263, 373, 380
        # Right eye: 33, 160, 158, 133, 153, 144
        left_ear = _eye_aspect_ratio(face_landmarks.landmark, [362, 385, 387, 263, 373, 380])
        right_ear = _eye_aspect_ratio(face_landmarks.landmark, [33, 160, 158, 133, 153, 144])

        # EAR threshold: typically < 0.2 = closed, > 0.25 = open
        # Map eye_open_threshold (0.3 default) as a probability-like boundary:
        # we use 0.2 as closed boundary regardless of threshold config since EAR
        # is a geometric ratio, not a probability.
        ear_open_threshold = 0.20
        if left_ear > ear_open_threshold:
            open_count += 1
        if right_ear > ear_open_threshold:
            open_count += 1

    return open_count, True


def _eye_aspect_ratio(landmarks: list, indices: List[int]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 landmark points.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    where landmarks are: [corner_l, top1, top2, corner_r, bot1, bot2]
    """
    pts = [(landmarks[i].x, landmarks[i].y) for i in indices]

    def dist(a: tuple, b: tuple) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    vertical1 = dist(pts[1], pts[5])
    vertical2 = dist(pts[2], pts[4])
    horizontal = dist(pts[0], pts[3])
    if horizontal < 1e-6:
        return 0.0
    return (vertical1 + vertical2) / (2.0 * horizontal)


def _count_open_eyes_haar(image_bgr: np.ndarray, cfg: PreFilterConfig) -> Tuple[int, bool]:
    """Count open eyes using Haar cascades (conservative fallback).

    Per user requirement: if no eyes are detected (uncertain — could be sunglasses,
    profile face, occlusion), treat as PASS. Only reports eyes we can positively
    confirm are open.

    Returns (open_eye_count, faces_detected).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = _get_face_cascade()
    eye_cascade = _get_eye_cascade()

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=cfg.face_scale_factor,
        minNeighbors=cfg.face_min_neighbors,
        minSize=cfg.face_min_size,
    )

    if len(faces) == 0:
        return 0, False

    open_count = 0
    for (x, y, w, h) in faces:
        # Upper 60% of face bounding box = eye region (avoids mouth false positives)
        roi = gray[y: y + int(h * 0.6), x: x + w]
        eyes = eye_cascade.detectMultiScale(roi, minNeighbors=cfg.eye_min_neighbors)
        open_count += len(eyes)

    return open_count, True


def count_open_eyes(image_bgr: np.ndarray, cfg: PreFilterConfig) -> Tuple[int, bool]:
    """Count open eyes in image. Returns (open_eye_count, faces_detected).

    Uses MediaPipe if installed (accurate, detects closed eyes), otherwise falls
    back to conservative Haar cascade mode (counts positive open-eye detections
    only; uncertain cases return 0 without triggering rejection).
    """
    try:
        import mediapipe  # noqa: F401
        return _count_open_eyes_mediapipe(image_bgr, cfg.eye_open_threshold)
    except ImportError:
        logger.debug("mediapipe not installed; using conservative Haar eye detection")
        return _count_open_eyes_haar(image_bgr, cfg)



def pre_filter(
    photos: List[PhotoRecord],
    cfg: PreFilterConfig,
) -> Tuple[List[PhotoRecord], List[PhotoRecord]]:
    """Apply pre-filters to a list of photos. Returns (passed, rejected).

    Blur is checked first (cheap). Eye count is only computed when blur passes
    (eye count is stored on the photo for later use by the selector).
    Rejected photos have rejection_reason set before being moved to rejected list.
    """
    passed: List[PhotoRecord] = []
    rejected: List[PhotoRecord] = []

    for photo in tqdm(photos, desc="Pre-filtering", unit="img"):
        if photo._cached_image is None:
            logger.warning(f"No cached image for {photo.filename}, passing through")
            passed.append(photo)
            continue

        image = photo._cached_image
        rejection: Optional[str] = None

        # Blur check first — cheap, and if rejected we skip the more expensive eye check
        if cfg.blur_enabled and _is_blurry(image, cfg.blur_threshold):
            rejection = "blur"
        elif cfg.eye_enabled:
            # Compute and store eye count for cluster selection ranking
            open_count, faces_detected = count_open_eyes(image, cfg)
            photo.open_eye_count = open_count
            # Hard-reject only when mediapipe confirms faces exist but all eyes closed
            if faces_detected and open_count == 0:
                try:
                    import mediapipe  # noqa: F401
                    rejection = "closed_eyes"
                except ImportError:
                    pass  # Haar-only: uncertain = pass (conservative rule)

        if rejection is None:
            passed.append(photo)
        else:
            photo.rejection_reason = rejection
            rejected.append(photo)
            logger.info(f"Pre-filter rejected {photo.filename}: {rejection}")

    blur_count = sum(1 for r in rejected if r.rejection_reason == "blur")
    eye_count = sum(1 for r in rejected if r.rejection_reason == "closed_eyes")
    logger.info(
        f"Pre-filter: {len(passed)} passed, {len(rejected)} rejected "
        f"(blur={blur_count}, closed_eyes={eye_count})"
    )
    return passed, rejected


def build_pre_filter_config(config) -> PreFilterConfig:
    """Build a PreFilterConfig from the application Config."""
    pf = config.pre_filter
    blur = pf.get("blur", {}) or {}
    eye = pf.get("eye_detection", {}) or {}
    min_size_raw = eye.get("face_min_size", [30, 30])
    return PreFilterConfig(
        blur_enabled=bool(blur.get("enabled", False)),
        blur_threshold=float(blur.get("threshold", 100.0)),
        eye_enabled=bool(eye.get("enabled", False)),
        eye_open_threshold=float(eye.get("eye_open_threshold", 0.3)),
        face_scale_factor=float(eye.get("face_scale_factor", 1.1)),
        face_min_neighbors=int(eye.get("face_min_neighbors", 5)),
        face_min_size=tuple(min_size_raw),
        eye_min_neighbors=int(eye.get("eye_min_neighbors", 10)),
    )
