# AI Image Sorting Tool

## Project Overview
Automated photo curation tool that clusters visually similar photos and selects
the best representatives based on quality metrics. Designed for on-device processing.

## Quick Start
```bash
pip install -r requirements.txt
pip install -e .
python src/cli.py /path/to/photos
```

`pip install -e .` registers the `src` package so imports resolve correctly when
running scripts directly. Only needed once after cloning.

Alternatively, without installing:
```bash
python -m src /path/to/photos
```

## Architecture
- **Pipeline pattern**: scan → hash → cluster → score → select → output
- **Modular scorers**: each quality metric is an independent scorer class extending `BaseScorer`
- **Configurable**: YAML config + CLI overrides for all parameters

## Key Design Decisions
- CLIP ViT-B/32 embeddings (via `open-clip-torch`) for rotation-tolerant semantic similarity
- Fallback to pixel-downsample embedding (8×8 RGB) when open_clip not installed — keeps tests runnable
- DBSCAN clustering on cosine distance matrix — no predefined cluster count, handles outliers naturally
- Noise points from DBSCAN become singleton clusters (always selected)
- `pyiqa` BRISQUE lazy-loaded to avoid torch import cost when weight=0
- All scores normalized to [0.0, 1.0] where 1.0 = best quality
- One image in memory at a time during scoring — no batch loading
- Output folder defaults to `selected_photoes/` inside the source directory; override with `--output` or `output_dir` in config
- `pathlib.Path` used throughout for Windows compatibility

## Score Weights (configurable in config.yaml)
- Sharpness: 0.30 — Laplacian variance, sigmoid-normalized
- Composition: 0.20 — Canny edge density at rule-of-thirds power points
- BRISQUE: 0.35 — No-reference perceptual quality via pyiqa
- Exposure: 0.15 — Brightness, clipping, dynamic range, color cast

## Development Guidelines
- All scorers extend `BaseScorer` (src/scoring/base.py) and return [0.0, 1.0]
- Use type hints everywhere
- Every module has a corresponding test file in tests/
- Run tests: `pytest tests/ -v`
- Run specific: `pytest tests/test_sharpness.py -v`

## Configuration
See `config.yaml` for all options. CLI flags override config file values.

## Dependencies
Core: open-clip-torch, opencv-python, Pillow, piexif, scikit-learn, pyiqa, numpy, scipy, tqdm, PyYAML

## Common Development Tasks
- Add new quality metric: see `.claude/skills/add-quality-metric.md`
- Add clustering method: see `.claude/skills/add-clustering-method.md`
- Debug pipeline issues: see `.claude/skills/debug-pipeline.md`
- Add CLI command: see `.claude/skills/add-cli-command.md`
- Run tests: see `.claude/skills/run-tests.md`
