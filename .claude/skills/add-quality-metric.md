# Adding a New Quality Metric

## Steps

1. Create a new file in `src/scoring/` (e.g., `src/scoring/my_metric.py`)
2. Define a class extending `BaseScorer` from `src/scoring/base.py`
3. Implement the `score(self, filepath, image) -> float` method
4. Ensure output is normalized to [0.0, 1.0] where 1.0 = best
5. Register the scorer in `src/scoring/aggregator.py` `__init__` method
6. Add a weight entry to `config.yaml` under `score_weights`
7. Update `Config` class in `src/config.py` to validate new weight
8. Write tests in `tests/test_<metric_name>.py`

## Reference Files
- `src/scoring/base.py` — BaseScorer ABC
- `src/scoring/sharpness.py` — Example implementation
- `src/scoring/aggregator.py` — Scorer registration
- `config.yaml` — Score weights configuration
