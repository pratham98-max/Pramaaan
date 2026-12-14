# Writing-style model comparison (X-Fact cross-language claims)

**XLM-RoBERTa wins on val (0.584), but its test macro-F1 is 0.584, below the 0.60 bar. The app shows it as experimental; it has no effect on the verdict.**

Trained on 10124 X-Fact claims in ar, de, es, id, it, ka, pl, pt, ro, sr, ta, tr,
balanced 1:1 per (language, site). Val 1352 rows, test 2088 rows, seed 42.
Chance is 0.50. Temperature is fitted on val.

Rebuild: `python -m ml.text.prepare --xfact`, then `python -m ml.text.train --config
ml/text/configs/style_xlmr.yaml` (and `style_muril.yaml`; add `--baseline-only` for TF-IDF), then
`python -m ml.text.compare`.

| Metric | TF-IDF + LR | MuRIL | XLM-RoBERTa |
|---|---|---|---|
| Val mean per-language macro-F1 (selection) | 0.560 | 0.334 | 0.584 |
| Test mean per-language macro-F1 | 0.563 | 0.334 | 0.584 |
| Test overall macro-F1 | 0.595 | 0.334 | 0.594 |
| Test real claims flagged misleading | 0.403 | 0.002 | 0.329 |
| Test ECE (calibrated) | 0.023 | 0.003 | 0.012 |
| Temperature | 1.859 | 0.227 | 1.302 |
| Training seconds | 1.5 | 332.3 | 368.0 |

## Macro-F1 per language

Some languages have very few test rows (ar 18, de 28, sr 42), so their scores are noise.

| Lang | val rows | test rows | TF-IDF + LR val | MuRIL val | XLM-RoBERTa val | TF-IDF + LR test | MuRIL test | XLM-RoBERTa test |
|---|---|---|---|---|---|---|---|---|
| ar | 22 | 18 | 0.545 | 0.333 | 0.681 | 0.550 | 0.333 | 0.550 |
| de | 14 | 28 | 0.429 | 0.333 | 0.571 | 0.354 | 0.333 | 0.530 |
| es | 110 | 158 | 0.435 | 0.333 | 0.476 | 0.551 | 0.333 | 0.575 |
| id | 32 | 74 | 0.750 | 0.333 | 0.656 | 0.622 | 0.333 | 0.703 |
| it | 120 | 184 | 0.557 | 0.333 | 0.625 | 0.619 | 0.333 | 0.599 |
| ka | 170 | 242 | 0.512 | 0.341 | 0.502 | 0.566 | 0.339 | 0.550 |
| pl | 130 | 202 | 0.560 | 0.333 | 0.598 | 0.525 | 0.333 | 0.514 |
| pt | 526 | 772 | 0.591 | 0.333 | 0.584 | 0.632 | 0.333 | 0.613 |
| ro | 38 | 86 | 0.521 | 0.333 | 0.438 | 0.568 | 0.333 | 0.593 |
| sr | 14 | 42 | 0.641 | 0.333 | 0.626 | 0.524 | 0.333 | 0.595 |
| ta | 76 | 124 | 0.565 | 0.333 | 0.671 | 0.718 | 0.333 | 0.717 |
| tr | 100 | 158 | 0.619 | 0.333 | 0.578 | 0.532 | 0.333 | 0.475 |

## Misleading recall on Hindi, Marathi and Bangla (X-Fact, never trained on)

Credible claims in these sets: 1. So only recall is reported. Read it next to the
"real claims flagged misleading" row above: a model that flags everything would score 1.0 here.

| Lang | misleading rows | TF-IDF + LR | MuRIL | XLM-RoBERTa |
|---|---|---|---|---|
| bn | 567 | 0.011 | 0.000 | 0.711 |
| hi | 1507 | 0.090 | 0.000 | 0.631 |
| mr | 87 | 0.058 | 0.000 | 0.575 |
| all | 2161 | 0.068 | 0.000 | 0.650 |

## Notes

- XLM-RoBERTa's overall test macro-F1 (0.594) is no better than TF-IDF's (0.595).
- Each transformer was run once, at one untuned 3-epoch setting. These numbers do not show what
  tuning would reach.
- MuRIL did not learn: it calls almost every claim credible. It covers Indian languages and English,
  while most training languages are neither; that is a likely cause, not a tested one.
- No model comes near the 0.97 leak-stop line.
- Tamil is the only Indic training language. Hindi's only X-Fact site is all false, and Marathi and
  Bangla have no X-Fact training split.
- The result JSONs record `git_sha` 806247a, which predates `206d5cb`, the commit that added the
  training code for these runs.

## Why the training data changed

The first version trained on Zenodo 11408513 (hi, mr) and BanFakeNews-2.0 (bn) with X-Fact Tamil.
In those sets "real" and "fake" are different genres. A character TF-IDF baseline before cleaning
(random 80/20 split, quoted from the design spec):

| Data | Full text | Headline only |
|---|---|---|
| Zenodo Hindi | 0.992 | 0.942 |
| Zenodo Marathi | 0.978 | 0.808 |
| BanFakeNews-2.0 (content) | 0.827 | 0.748 |

After removing fact-check words, MuRIL still scored 0.967 (hi) and 0.971 (mr) on test, above
the 0.97 stop line for Marathi: real Marathi rows were clickbait headlines, fake rows descriptions
of videos and photos. Those result files are replaced by the X-Fact runs; they remain in git at
commit `aa51c1c`. Their scores measured genre and must not be quoted as detection accuracy.
