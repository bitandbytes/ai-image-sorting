# Adding a New Clustering Method

## Steps

1. Create a new file in `src/clustering/` (e.g., `src/clustering/agglomerative.py`)
2. Implement same signature as `cluster_photos()` in `dbscan.py`:
   - Accept `photos`, `distance_matrix`, and config parameters
   - Return `List[Cluster]`
3. Handle noise/outlier points consistently — place in singleton clusters
4. Add a config option `clustering_method` to `config.yaml`
5. Update `src/pipeline.py` to select clustering method based on config
6. Write tests in `tests/test_<method>.py`

## Reference Files
- `src/clustering/dbscan.py` — Reference implementation
- `src/models/cluster.py` — Cluster dataclass
- `src/pipeline.py` — Orchestration layer
