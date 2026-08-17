# California Housing — K-Means

Reproducible implementation of the 4Geeks K-Means house-grouping project. It uses only `Latitude`, `Longitude`, and `MedInc`, learns six clusters on the training split, predicts the test clusters, trains a supervised approximation, and saves both models.

```bash
uv sync
uv run python -m src.train
uv run pytest -q
```

Artifacts are written to `data/eval/` and `models/`. See `ANALYSIS.md` for interpretation.
