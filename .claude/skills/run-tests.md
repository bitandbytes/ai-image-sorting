# Running and Writing Tests

## Running Tests
- All: `pytest tests/ -v`
- Single file: `pytest tests/test_sharpness.py -v`
- Single test: `pytest tests/test_sharpness.py::test_blurry_image_low_score -v`
- With coverage: `pytest tests/ --cov=src --cov-report=html`

## Writing Tests
- Test files go in `tests/` with `test_` prefix
- Use fixtures from `tests/conftest.py` for sample images
- Fixtures available: `sample_sharp_image`, `sample_blurry_image`,
  `sample_overexposed_image`, `tmp_source_dir`, `tmp_output_dir`
- Generate test images programmatically with numpy/PIL (don't commit binaries)
- Each scorer test should verify: output in [0,1], sharp > blurry, etc.

## Test Patterns
- **Scorer test**: Create synthetic image, assert score in expected range
- **Clustering test**: Create known-similar hashes, assert they cluster together
- **Pipeline test**: End-to-end with temp dirs, assert files moved correctly
