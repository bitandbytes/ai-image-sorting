# Debugging the Pipeline

## Common Issues

### Too many or too few clusters
- Adjust `dbscan_eps` in config. Lower eps = more clusters (stricter similarity).
- Run with `--dry-run --verbose` to see cluster stats without moving files.

### Wrong photos selected
- Check score breakdowns in JSON report (`--report report.json`).
- Look at individual scorer outputs. Adjust `score_weights` in config.

### BRISQUE model fails
- `pyiqa` requires `torch`. Check torch installation.
- Fallback: set brisque weight to 0 and redistribute to other scorers.

### HEIC files not loading
- Install `pillow-heif`: `pip install pillow-heif`

### Out of memory
- Reduce `max_image_dimension` in config.

### Slow processing
- Reduce `hash_size`. Disable BRISQUE (set weight to 0).

## Debugging Steps
1. Set `log_level` to `DEBUG` in config.yaml
2. Use `--dry-run` to test without file operations
3. Use `--report report.json` to get per-photo score breakdowns
