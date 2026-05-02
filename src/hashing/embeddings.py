"""CLIP-based image embedding for semantic similarity clustering."""

import logging
from typing import Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_SUPPORTED_MODELS = {"clip", "clip-large"}

_configured_model: str = "clip"
_model = None
_preprocess = None
_model_large = None
_preprocess_large = None


def configure(model_name: str) -> None:
    """Set the embedding model to use. Must be called before the first compute_embedding().

    Args:
        model_name: One of the supported model names:
            - "clip"       — ViT-B-32-quickgelu (faster, CPU-friendly, 512-dim)
            - "clip-large" — ViT-L-14 (better quality, GPU recommended, 768-dim)

    Raises:
        ValueError: If model_name is not a supported model.
    """
    global _configured_model, _model, _preprocess, _model_large, _preprocess_large
    if model_name not in _SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported embedding_model '{model_name}'. "
            f"Supported: {sorted(_SUPPORTED_MODELS)}"
        )
    if model_name != _configured_model:
        # Reset all cached models so they reload with the new config
        _model = None
        _preprocess = None
        _model_large = None
        _preprocess_large = None
        logger.info(f"Embedding model switched to '{model_name}'")
    _configured_model = model_name


def _load_clip() -> Tuple:
    """Lazy-load CLIP ViT-B-32-quickgelu. Raises ImportError if open_clip not installed."""
    global _model, _preprocess
    if _model is None:
        import open_clip  # noqa: PLC0415
        import torch  # noqa: PLC0415

        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained="openai"
        )
        _model.eval()
        logger.info("CLIP ViT-B-32-quickgelu model loaded")
    return _model, _preprocess


def _load_clip_large() -> Tuple:
    """Lazy-load CLIP ViT-L/14. Raises ImportError if open_clip not installed."""
    global _model_large, _preprocess_large
    if _model_large is None:
        import open_clip  # noqa: PLC0415
        import torch  # noqa: PLC0415

        _model_large, _, _preprocess_large = open_clip.create_model_and_transforms(
            "ViT-L-14-quickgelu", pretrained="openai"
        )
        _model_large.eval()
        logger.info("CLIP ViT-L-14-quickgelu model loaded")
    return _model_large, _preprocess_large


def _pixel_fallback(image: Image.Image) -> np.ndarray:
    """Deterministic pixel-downsample embedding when open_clip is unavailable.

    Resizes to 8x8 RGB (192 values) and L2-normalizes. Fast and always available.
    Sufficient for test correctness; not suitable for production similarity.
    """
    arr = np.array(image.resize((8, 8)).convert("RGB"), dtype=np.float32).flatten()
    norm = np.linalg.norm(arr)
    return (arr / norm).astype(np.float32) if norm > 0 else arr.astype(np.float32)


def compute_embedding(image: Image.Image) -> np.ndarray:
    """Compute a normalized embedding vector for the given PIL image.

    Uses the model configured via configure() (default: "clip").
    CLIP ViT-B/32 produces 512-dim embeddings; falls back to a pixel
    downsample embedding (192-dim) if open_clip is not installed.

    The returned vector is always L2-normalized so cosine distance equals
    half squared Euclidean distance.

    Args:
        image: PIL Image (any mode; converted internally).

    Returns:
        float32 numpy array, L2-normalized.
    """
    if _configured_model == "clip":
        try:
            model, preprocess = _load_clip()
            import torch  # noqa: PLC0415

            tensor = preprocess(image).unsqueeze(0)
            with torch.no_grad():
                vec = model.encode_image(tensor).squeeze().numpy()
            norm = np.linalg.norm(vec)
            return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)
        except Exception as e:
            logger.error(f"CLIP unavailable ({e}), using pixel fallback")
            return _pixel_fallback(image)

    if _configured_model == "clip-large":
        try:
            model, preprocess = _load_clip_large()
            import torch  # noqa: PLC0415

            tensor = preprocess(image).unsqueeze(0)
            with torch.no_grad():
                vec = model.encode_image(tensor).squeeze().numpy()
            norm = np.linalg.norm(vec)
            return (vec / norm).astype(np.float32) if norm > 0 else vec.astype(np.float32)
        except Exception as e:
            logger.error(f"clip-large unavailable ({e}), using pixel fallback")
            return _pixel_fallback(image)

    # Should not reach here — configure() validates model names
    raise RuntimeError(f"No loader implemented for embedding_model='{_configured_model}'")
