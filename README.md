# A hybrid approach to detecting fake reviews in Persian

This repository studies whether language patterns can help flag Persian product reviews for investigation. The bundled CSV contains **rule-generated flags**. Detecting confirmed deception requires independent evidence about the reviews.

> **Correction to the original results.** The historical neural checkpoint scored 518/520 (99.62%) on generated numeric vectors with oversampling before splitting. Accuracy on independently verified Persian reviews is unknown. See the [audit and patch notes](README_UPDATE_SUMMARY.md) for the corrected confusion matrix, leakage analysis and migration details.

## Run the baseline

Use Python 3.11 from the repository root in a fresh environment. On Windows activate the environment with `.venv\Scripts\Activate.ps1`. On Linux or macOS use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment, then run
python -m pip install -r requirements.txt
python -m unittest -v
python train_production_model.py --output runs/baseline
```

The baseline requires no GPU, model download or historic pickle. Choose a new output directory for every run. Open `runs/baseline/summary.html` to inspect the test metrics. The raw counts, decision thresholds and split fingerprints are in `report.json`. Each model also writes its test decisions, keyed by one-based CSV record number. `split.csv` records partition membership. Keep these files private when working with external data.

## What the bundled labels mean

[Data Preparation.py](Data%20Preparation.py) assigns `is_fake` using estimated sentiment, length and phrases. A value of 1 means that the rule fired. A value of 0 means that the review passed the rule. Neither establishes the author's intent.

The CSV contains 98,326 reviews and 293 flags. The training path keeps the first occurrence of each whitespace-normalized cleaned text and rejects conflicting labels. This leaves 95,417 texts with 292 flags. Product IDs are used for grouping only. We hold out 20% of products for testing and 20% of the remaining products for validation. Related reviewers or campaigns could still cross partitions because their identifiers are unavailable.

### Measured rule agreement

With split seed 42, the training, validation and test sets contain 61,392, 15,156 and 18,869 texts respectively. The test set has 61 flags. The [measured run](benchmarks/rule-flags.json) uses a single product split and model seed 42. It includes a short two-epoch CPU check of the hybrid with learned word embeddings.

| Model | Accuracy | Flag precision | Flag recall | Flag F1 | Average precision |
|---|---:|---:|---:|---:|---:|
| Majority | 99.68% | Undefined | 0% | 0% | 0.32% |
| TF–IDF + logistic regression | 99.51% | 31.33% | 42.62% | 36.11% | 31.58% |
| CNN–BiLSTM · two epochs | 99.62% | 30.77% | 13.11% | 18.39% | 22.28% |

The linear classifier recovered 26 flags, missed 35 and raised 57 additional flags. The short hybrid run recovered 8 flags, missed 53 and raised 18 additional flags. Its accuracy happens to round to the same percentage as the old synthetic score. The experiments use different data and denominators. The majority classifier found no flags. Use minority-class metrics and review the errors. This split has already been examined. Reserve fresh data for confirmatory claims.

## Token-level CNN–BiLSTM

```sh
python -m pip install -r requirements-neural.txt
python -m unittest -v
python train_production_model.py --neural hybrid --epochs 2 --batch-size 128 --output runs/hybrid
python attention_visualization.py runs/hybrid/hybrid.pt "کیفیت محصول خوب بود"
```

The default neural model learns a word vocabulary on training text. It uses up to 96 token positions, parallel width-3 and width-5 convolutions, a bidirectional LSTM, masked four-head self-attention and mean pooling. A second branch uses log word and character counts, vocabulary diversity and mean word length. The attention inspector shows weights received by tokens. Those weights do not establish causal importance.

The optional frozen encoder accepts a **local** ParsBERT directory with its tokenizer, configuration and safetensors weights. Retain the original model revision with your run. A missing encoder stops the experiment.

```sh
python -m pip install -r requirements-parsbert.txt
python train_production_model.py --neural hybrid --parsbert /path/to/parsbert --output runs/encoder
```

CPU is the default. Use `--device cuda` only with a compatible PyTorch build. Dependencies and the original feature artifacts are described in [environment notes](PACKAGE_STATUS.md).

### Compare variants

```sh
python run_ablation_studies.py --seed 42 --output runs/seed42
python run_ablation_studies.py --seed 43 --output runs/seed43
python ablation_studies.py runs/seed42 runs/seed43
```

The experiment compares the hybrid against matched variants without attention and without lexical features. The model seed varies while `--split-seed` stays fixed. The summary reports paired differences over seeds. Repeated seeds on one split do not measure uncertainty across products.

Vocabulary, feature scaling and loss weights use training data only. Epoch selection uses validation average precision with patience three. The classifier threshold maximizes positive-class validation F1. Scoring uses the held-out partition at its observed prevalence. Do not choose hyperparameters from test results.

## Evaluate independent adjudications

Prepare a UTF-8 CSV in `private-data/` with these columns. Keep any evidence and sensitive identifiers outside the repository.

| Column | Meaning |
|---|---|
| `product_id` | Stable grouping ID |
| `cleaned_comment` | Persian text, preprocessed without labels |
| `adjudicated_label` | 1 for independently confirmed manipulation, 0 for a trusted negative |
| `evidence_id` | Nonempty reference to a separately maintained evidence record |

```sh
python train_production_model.py --csv private-data/reviews.csv --label-source independent --output runs/adjudicated
```

This mode never reads `is_fake` as its target. It checks schema and label consistency. The person supplying the data must verify provenance, independence and representative sampling. Keep ambiguous cases outside the scored set and document exclusions.

## Historical materials

The folders `models/production`, `data/processed`, `Figures`, `dashboard_results`, `clean_visualizations` and `ablation_results` predate this evaluation protocol. Some figures use simulated inputs. They are retained for traceability. Run `python final_explainability_report.py` to verify the old JSON arithmetic. For new runs, `python clean_visualizations.py runs/baseline` regenerates the local summary from measured values.

## Citation

```bibtex
@software{persian_fake_review_detection,
  title={A Hybrid Approach for Detecting Fake Reviews in Persian},
  author={Mohammad Ali Alaei Yeganeh},
  year={2025},
  url={https://github.com/MohammadAliAla/A-Hybrid-Approach-for-Detecting-Fake-Reviews-}
}
```
