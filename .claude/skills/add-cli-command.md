# Adding a New CLI Argument

## Steps

1. Add argument to parser in `src/cli.py`
2. Add corresponding field to `Config` class in `src/config.py`
3. Handle merging in `Config.merge_cli()`
4. Wire into `src/pipeline.py` if it affects processing
5. Update `config.yaml` with the new option and default
6. Add test in `tests/test_cli.py`

## Reference Files
- `src/cli.py` — argparse setup
- `src/config.py` — Config dataclass
- `src/pipeline.py` — Pipeline orchestrator
