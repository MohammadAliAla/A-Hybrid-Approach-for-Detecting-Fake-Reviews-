# Working on the Persian review experiment

Use [README.md](README.md) for current commands and [README_UPDATE_SUMMARY.md](README_UPDATE_SUMMARY.md) for historical limitations.

- Run `python -m unittest -v` from the repository root. Install the neural environment to exercise all neural variants.
- Start with `python train_production_model.py --output runs/baseline`. Choose a fresh output directory each time.
- Keep product groups disjoint. Fit transformations only on training records. Select thresholds and epochs only on validation.
- The bundled labels come from text rules. Keep independently adjudicated records separate. Never infer truth from the file name or the `is_fake` column.
- Preserve all historical datasets and model artifacts. Do not regenerate them in place during tests. Do not commit private reviews, local model directories or row-level run outputs.
