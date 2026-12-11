# Environment and artifact status

Use a fresh Python 3.11 environment. The [README](README.md) has the commands.

| File | Use |
|---|---|
| requirements.txt | CPU text baseline and non-neural tests |
| requirements-neural.txt | Baseline plus PyTorch for training and inspecting token models |
| requirements-parsbert.txt | Optional Transformers support for an existing local directory containing a tokenizer and safetensors |
| requirements-legacy.txt | Separate environment for earlier preparation and feature scripts |

There is no bundled pretrained ParsBERT model. The three-row historical combined feature sample contains a 768-column block that matches the previous random fallback exactly. Do not use the old feature cache or historical checkpoint for a new experiment. The revised trainer builds its inputs directly from CSV records.

The frozen encoder is external to the checkpoint. Keep the exact tokenizer, model directory and its revision alongside the run. The CPU baseline needs neither a GPU nor an encoder. PyTorch and GPU results may vary across environments.
