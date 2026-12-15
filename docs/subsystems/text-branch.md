---
title: Text branch (writing-style model)
type: subsystem
created: 2026-12-16
updated: 2026-12-16
sources:
  - code: apps/api/branches/text.py
  - code: apps/api/explain/text_shap.py
  - code: apps/api/explain/text_lime.py
  - code: ml/text/prepare.py
  - code: ml/text/train.py
  - code: ml/text/baseline.py
  - code: ml/text/compare.py
  - code: ml/text/dataset.py
  - code: ml/text/eval.py
  - code: ml/explain/compare_xlmr.py
  - code: docs/results/text_style_comparison.md
  - code: docs/results/explain_xlmr.md
verified_at: a5f3a3d
---

# Text branch (writing-style model)

Gives a "does this read like a misleading claim" probability and highlighted words. It is shown
as experimental and **has weight 0 in the score** ([[adr-0005-style-model-weight-zero]]).

## At run time

`TextBranch` (`apps/api/branches/text.py:41`) loads a Hugging Face classifier from
`text.model_dir` in `config/models.yaml` (`models/style_xlmr`), on GPU when available, with the
temperature fitted at training time (`_load_temperature`, `apps/api/branches/text.py:33`). Inputs are cut at 128 tokens. Class 0 is credible.

> ⚠️ If `models/style_xlmr/config.json` is missing the branch falls back to TF-IDF + logistic
> regression trained on the 50-row smoke fixtures, and only logs a warning
> (`apps/api/branches/text.py:17`). Its `model_name` then reads "tfidf-lr (smoke data only)":
> check `model_versions` in a response before quoting the text branch.

Highlighted words come from single-word removal (`explain_text_shap`,
`apps/api/explain/text_shap.py:19`): on 60 X-Fact claims it is close to LIME and the SHAP library
on deletion drop and 4 to 26 times faster (`docs/results/explain_xlmr.md`).

## Training (offline)

1. `python -m ml.text.prepare --xfact`: balanced X-Fact splits (`ml/text/prepare.py`).
2. `python -m ml.text.train --config ml/text/configs/style_xlmr.yaml` (`ml/text/configs/style_muril.yaml`
   for MuRIL; `--baseline-only` for TF-IDF).
3. `python -m ml.text.compare` writes `docs/results/text_style_comparison.md`.

XLM-R: test macro-F1 0.584, chance 0.50, 33% of real claims flagged.

> ⚠️ `make train-text` (configs `ml/text/configs/text_hi.yaml`,
> `ml/text/configs/text_mr.yaml`, `ml/text/configs/text_multi.yaml`) trains and
> validates on the same 10-row sample: a smoke test whose scores mean nothing. So is
> `docs/results/text_summary.md`.

> ⚠️ Before training on a new text dataset, run the TF-IDF baseline on it first: Zenodo
> 11408513 reached 0.99 macro-F1 from genre alone ([[verdict-and-evidence]], History of the data).
