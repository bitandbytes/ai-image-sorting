# AI Image Sorting

Automated photo curation tool that clusters visually similar photos and selects the best representative from each group based on image quality. Designed for on-device processing — no cloud upload required.

## What it does

Given a folder of photos (e.g. a burst, a shoot, or a holiday dump), it:

1. **Clusters** visually similar images together using CLIP embeddings + DBSCAN
2. **Pre-filters** obviously bad shots — blurry/shaken images and face photos where eyes are closed
3. **Scores** each image on sharpness, composition, exposure, and perceptual quality (BRISQUE)
4. **Selects** the best representative(s) from each cluster
5. **Moves or copies** the selected photos to an output folder

The result is a curated subset that removes duplicates, blurry shots, blinks, and poor exposures.

## Installation

Python 3.9+ required.

```bash
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` registers the `src` package so scripts resolve imports correctly. Only needed once.

**Optional — better eye detection:**
```bash
pip install mediapipe
```
Without this, the eye filter still runs but in conservative mode (see [Eye Detection](#eye-detection)).

## Quick start

```bash
# Sort photos in a folder (moves selected to selected_photoes/ inside the source)
python src/cli.py /path/to/photos

# Copy instead of move
python src/cli.py /path/to/photos --copy

# Specify output folder
python src/cli.py /path/to/photos --output /path/to/output

# Preview without touching any files
python src/cli.py /path/to/photos --dry-run

# Save a JSON report
python src/cli.py /path/to/photos --report report.json
```

Or via module:
```bash
python -m src /path/to/photos
```

## Configuration

All options live in `config.yaml`. CLI flags override config values.

```yaml
# Clustering — controls how "similar" photos need to be to group together
dbscan_eps: 0.06          # cosine distance threshold (lower = stricter grouping)
dbscan_min_samples: 2     # min photos to form a cluster

# Selection
max_per_cluster: 1        # max photos to keep from each cluster

# Embedding model
embedding_model: clip-large   # clip (faster) or clip-large (better quality)

# Scoring weights (must sum to 1.0)
score_weights:
  sharpness:   0.15
  composition: 0.25
  brisque:     0.35
  exposure:    0.25
```

Full reference: see `config.yaml`.

## Pre-filters

Pre-filters run **before** the expensive CLIP embedding step, saving compute on large batches. Both are disabled by default.

### Blur / shake rejection

Rejects images below a Laplacian variance threshold — catches motion blur, camera shake, and out-of-focus shots.

```yaml
pre_filter:
  blur:
    enabled: true
    threshold: 100.0   # raise to 200 for stricter rejection
```

Typical values: `< 50` = severely blurred, `100` = moderately soft, `200` = only sharp images pass.

### Eye detection

For photos containing faces, prefers images where more eyes are open. Within each cluster, photos with more detected open eyes rank higher when quality scores are close.

With `mediapipe` installed, it also **hard-rejects** face photos where all eyes are confirmed closed (e.g. blinks). Without it, the filter runs in conservative mode: it counts open eyes for ranking but never rejects uncertain cases (sunglasses, profile faces, partial occlusion always pass through).

```yaml
pre_filter:
  eye_detection:
    enabled: true
    eye_open_threshold: 0.3   # Eye Aspect Ratio threshold (mediapipe path)
```

**Behaviour by case:**

| Scenario | Result |
|---|---|
| No faces in photo | Always passes (landscape, objects, etc.) |
| Face with open eyes | Passes; eye count used for ranking |
| Face with closed eyes (blink) | Rejected — requires `pip install mediapipe` |
| Sunglasses / profile / occlusion | Passes (uncertain → conservative) |
| Multiple faces, ≥1 has open eyes | Passes |

## Scoring

Each image is scored 0–1 on four metrics (1 = best):

| Metric | Weight | Method |
|---|---|---|
| Sharpness | 0.15 | Laplacian variance, sigmoid-normalized |
| Composition | 0.25 | Canny edge density at rule-of-thirds power points |
| BRISQUE | 0.35 | No-reference perceptual quality via `pyiqa` |
| Exposure | 0.25 | Brightness, highlight clipping, dynamic range, colour cast |

Weights are configurable in `config.yaml` and must sum to 1.0.

## Pipeline

```
scan → load → pre-filter → embed (CLIP) → cluster (DBSCAN) → score → select → output
```

- **Scan** — finds all supported image files recursively
- **Load** — reads pixels and EXIF metadata
- **Pre-filter** — rejects blurry / closed-eye images early (optional)
- **Embed** — computes CLIP ViT-L/14 (or ViT-B/32) embeddings for survivors
- **Cluster** — DBSCAN on cosine distance matrix; noise points become singletons (always selected)
- **Score** — runs all four quality scorers; one image in memory at a time
- **Select** — picks top-ranked photo(s) per cluster; uses open-eye count as tiebreaker for face photos
- **Output** — moves or copies selected files; prints summary

## Supported formats

`.jpg` `.jpeg` `.png` `.tiff` `.tif` `.heic` `.webp` `.bmp`

## Development

```bash
# Run all tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_sharpness.py -v
```

See `.claude/skills/` for guides on adding quality metrics, clustering methods, and CLI commands.

## Dependencies

| Package | Purpose |
|---|---|
| `open-clip-torch` | CLIP embeddings for semantic similarity |
| `opencv-python` | Image processing, Haar cascade eye detection |
| `Pillow` | Image loading and format support |
| `scikit-learn` | DBSCAN clustering |
| `pyiqa` | BRISQUE no-reference quality metric |
| `piexif` | EXIF metadata extraction |
| `numpy` / `scipy` | Numerical operations |
| `tqdm` | Progress bars |
| `PyYAML` | Config file parsing |
| `mediapipe` *(optional)* | Accurate eye-open/closed detection |
