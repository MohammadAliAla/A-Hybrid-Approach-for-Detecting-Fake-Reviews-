# Patch notes · Review evaluation

## Why the historical number changed meaning

The original [September 2025 evaluation](models/production/evaluation_report.json) contains 518 correct predictions out of 520. The [original training script](https://github.com/MohammadAliAla/A-Hybrid-Approach-for-Detecting-Fake-Reviews-/blob/616f0f83a34857c130f59514228b3f4e2047ab2c/train_production_model.py#L143-L191) attempted to read a small feature file and switched to generated data below 100 samples. The [bundled processed sample](data/processed/processed_reviews_professional.csv) has three reviews. Reconstructing the generator matched every training mean, variance and scale and all 520 test labels in order.

| Generated label | Predicted real | Predicted fake |
|---|---:|---:|
| Real | 260 | 0 |
| Fake | 2 | 258 |

The previous README matrix implied five errors. The saved predictions show two. Their accuracy is 99.6154%, fake recall is 99.2308% and ROC AUC is 1.0. The historical model classified simulated vectors. Its accuracy on independently verified reviews remains unknown.

The original generator produced 1,300 negatives and 700 positives. [SMOTE ran before partitioning](https://github.com/MohammadAliAla/A-Hybrid-Approach-for-Detecting-Fake-Reviews-/blob/616f0f83a34857c130f59514228b3f4e2047ab2c/train_production_model.py#L455-L489), creating 600 more positives. Of the 129 interpolated test rows, 120 shared at least one original source with training. A logistic regression control scored 400/400 on a separate split of the original generated data without oversampling. Neither experiment establishes an advantage for the neural architecture.

## What changed

- **Data.** The default experiment reads the review CSV and identifies rule labels explicitly. Missing data, one-class partitions, malformed records, conflicting duplicate labels and unavailable requested encoders raise errors. The numeric generator and random feature fallback are out of the research path.
- **Evaluation.** Remove duplicate cleaned texts, split by product, learn vocabulary and scaling on training, weight the loss using training counts, choose model and threshold on validation, then score the held-out products. There is no SMOTE. The test loader is never used for early stopping.
- **Model.** The neural path now uses actual token positions. It combines convolutions, packed bidirectional recurrence, four-head attention, masked pooling and a separate lexical branch. Dropout stops in evaluation. AdamW receives every trainable parameter. The best validation checkpoint is deep-copied and rechecked before testing.
- **Ablations.** The same model can disable attention or lexical features. Compare repeated runs with a fixed split. The historical “no sentiment” slice retained the simulated sentiment columns. The failed attention variant did not measure attention’s value. The original positive–unlabeled objective discarded the negative risk at its default settings. That objective has been retired pending a separately validated implementation and a suitable positive–unlabeled dataset.
- **Plots.** The report uses measured predictions and history only. Old figures include simulated training curves, confidence distributions and feature importance. They are historical illustrations. The new attention inspector uses the saved weights and actual input tokens.
- **Compatibility.** This replaces the old vector training API. Old pickles, model weights, figures and quick ablations are preserved as historical artifacts. Use the [original snapshot](https://github.com/MohammadAliAla/A-Hybrid-Approach-for-Detecting-Fake-Reviews-/tree/616f0f83a34857c130f59514228b3f4e2047ab2c) for historical code. Use a new output directory for each experiment.

## Evidence still needed

Define whether the outcome is deceptive intent, a confirmed policy violation or a rule flag. Collect independently reviewed cases with evidence and trusted negatives. Keep ambiguous cases separate. Document the sampling process, adjudicator agreement and class prevalence. Reserve future products or dates and group linked reviewers or campaigns when those identifiers exist. Never tune on the test labels.

This repository contains rule flags. A perfect reproduction of those flags would only establish that the rules were learned.
