# Design: real models and real evidence for Pramaan

Status: approved 2026-12-14, including the data-check change to step 1

## Why

The app, API and extension run, but no model is trained and the evidence index is empty.
CDAC Sr. No. 24 asks for fine-tuned multilingual text models, image checks, fusion, source
cross-referencing and explanations. Goal: each of those is real and measured, or stated as missing.

**Constraints:** RTX 4060 Laptop (8 GB). Submission date not yet given, so every step below
leaves a working, demonstrable system.

**Non-goals:** video/audio, new UI features, training a large language model, scraping private content.

**Failure even if it "works":** a high score that comes from writing style; a number we did not
compute; a result shown as a model's when a rule produced it.

## Approaches considered

| Approach | Gains | Costs |
|---|---|---|
| A. Classifier first (text, image, fusion) | Follows the problem statement | Risks learning writing style, not truth |
| B. Evidence search first, ready-made models | Strongest demo | Skips the "fine-tune a model" objective |
| **C. Both (chosen)** | Defensible after step 2; meets objective 1 | More work than either |

## Steps

### 1. Text model

- Environment: Python 3.11 via `uv`, CUDA build of PyTorch (the machine's Python 3.13 does not suit the pinned versions).
- One converter script turns each dataset into the existing `{text, lang, label, source}` JSONL
  (0 = credible, 1 = misleading), with fixed train/validation/test splits and duplicates removed
  before splitting. Today the configs train and test on the same file.

| Data | Languages | Role |
|---|---|---|
| Zenodo 11408513 (CC-BY-4.0) | hi, mr | Train and test |
| BanFakeNews-2.0 (Apache-2.0) | bn | Train and test |
| X-Fact Tamil (MIT) | ta | Train and test |
| X-Fact hi, mr, bn | hi, mr, bn | **Test only**, a different source |

- X-Fact's label `partly true/misleading` is missing from the current mapping, so those rows would
  be silently dropped. Count it as misleading.
- Gaps: English has no training set chosen; Tamil has only about 1,460 examples.
- Compare TF-IDF baseline, MuRIL and XLM-RoBERTa. mBERT too if time allows (the deck names it).
- **First check:** open the Zenodo data and look for give-aways (source names, length, boilerplate).
  If the simple baseline scores near 100%, treat it as leakage and clean before going on.
- Save the calibration temperature with the model and apply it at run time (not done today).
- The API loads the winner from a path in `config/models.yaml`.

**Targets (from the PRD):** macro-F1 ≥ 0.85 Hindi, ≥ 0.80 others; Marathi fake recall ≥ 0.75.
The X-Fact test has almost no "true" items (Tamil aside), so for hi/mr/bn report fake recall only.
No target there; report what happens.

### 2. Evidence search

- Corpus: FactDrill (13 Indian languages; no licence stated, so use for research and do not redistribute).
- Search with `multilingual-e5-base` and FAISS, replacing the character-hash stand-in.
- Judge agreement with a ready-made multilingual NLI model
  (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`), claim against evidence, replacing word matching.
- FactDrill is older (2013-2020); live fact-check and news lookup stays for newer claims.
- **Target:** Recall@5 ≥ 0.70 on held-out claim-to-article pairs, if FactDrill's fields allow building them.
  Plus a hand-written set of about 30 agree/disagree pairs, including denials.

### 3. Image-text match

Wire in the existing multilingual CLIP scorer. Check it on a small set of matched and mismatched
Marathi and Hindi pairs and set the threshold from that. Its Marathi quality is unverified.

### 4. Image tampering

Fine-tune ViT on CASIA v2, test on CASIA v1 and report the drop. Feed the model into Grad-CAM,
which today is never given one. The download source for CASIA is not yet verified.

### 5. Fusion and explanations

- Train fusion only if paired text-image data with labels is obtained (MMIFND's published link is dead).
  Otherwise keep the rules, call them rules in the report, and tune their weights on validation data.
- Replace the word-removal attribution with the `shap` library, or rename it in docs and UI.

## Data check results (2026-12-14) and approved change to step 1

A character TF-IDF + logistic regression baseline, random 80/20 split after removing exact duplicates:

| Data | Full text | Headline only | Finding |
|---|---|---|---|
| Zenodo Hindi | 0.992 | 0.942 | "Fake" items are fact-check articles about rumours; "real" items are ordinary news |
| Zenodo Marathi | 0.978 | 0.808 | Same; "real" has only 707 distinct articles in 10,000; many "fake" items look machine-translated |
| BanFakeNews-2.0 | 0.827 (content) | 0.748 | No comparable give-away seen; still check for satire and source effects |

X-Fact Tamil has true and false claims from one site (youturn.in), so it is usable but small.
FactDrill has `claim` and `title` fields, so claim-to-article pairs for Recall@5 can be built.

**Change (replaces the step 1 text above where they differ):**
1. Evidence search and agreement checking (step 2) moves first and decides the verdict.
2. The text model is trained on Hindi, Marathi, Bengali and Tamil, but is described as a
   *writing-style signal*, given a small weight, and reported with these leakage results and its
   drop on X-Fact claims. Hindi and Marathi use headlines with fact-check words removed
   (still 0.93 and 0.80 on the baseline, so the leak is reduced, not gone).

## Report

Every number comes from a script in the repo, per language, with the test set named.
`docs/results/` smoke numbers are removed or clearly labelled.

## Downloads for steps 1 and 2

| File | From | Size |
|---|---|---|
| `Marathi_F&R_News.zip`, `Hindi_F&R_News.zip` | zenodo.org/records/11408513 | 106 MB |
| `All60Kdataset.csv` | huggingface.co/datasets/hrshihab/BanFakeNews-2.0 | 305 MB |
| X-Fact CSV files (all languages, Tamil, hi, mr, bn) | huggingface.co/datasets/utahnlp/x-fact | under 80 MB |
| FactDrill `.xlsx` files | zenodo.org/records/5854856 | about 50 MB |
| MuRIL, XLM-RoBERTa base models | huggingface.co | about 2 GB |
| e5-base, mDeBERTa NLI models (step 2) | huggingface.co | about 1.7 GB |
| PyTorch with CUDA and Python packages | PyPI, pytorch.org | about 3 GB |

Datasets go in `data/raw/`, models in `models/`; both are ignored by git.

## Left to the builder

Hyperparameters, script names, index type, how the converters are organised.

## Later, if time allows

A small hand-labelled Marathi set scraped from fact-checkers (the guide suggested it); a user study.

## Agreement checking: measured, gate failed, not used (2026-12-14)

This replaces "Judge agreement with a ready-made multilingual NLI model" in step 2.
`python -m ml.text.eval_evidence --stance` ran `mDeBERTa-v3-base-mnli-xnli`
(`docs/results/stance_eval.json`):

| Check | Needed | Measured |
|---|---|---|
| Hand-written pairs (30, hi/mr/en) | - | 26 correct |
| Post denying a claim judged "supports" | 0 | 0 of 9 |
| Fact-check of a similar event elsewhere judged "contradicts" | 0 | 4 of 6 |
| FactDrill claim / own article judged "contradicts" (300, best premise) | >= 70% | 12.7% |
| FactDrill claim / own article judged "supports" | <= 5% | 5.0% |

**Decision (user):** matched FactDrill fact-checks are shown as "related" and never judged; the NLI
model is not used at run time. Evidence that is only "related" is scored like no evidence: the band
is "uncertain" and the reason shown is "We found related fact-checks. Read them before trusting this
post." Image flags are unaffected. So FactDrill search finds reading material; it does not decide
the verdict, which changes "Evidence search ... decides the verdict" above.

## Only a fact-checker's rating moves the verdict (2026-12-14)

**Decision (user):** word matching never moves the verdict; only a real rating from a fact-checker
may. This replaces every earlier rule that let news or wording support or contradict a post.

- A result is "supports" or "contradicts" only with a rating (Google Fact Check, or a labelled
  stored document). News (NewsAPI, RSS) and unrated fact-checks are at most "related". The RSS hint
  "credible" is not a rating.
- The stance comes from the rating alone. Word overlap only drops off-topic results.
- A post with a denial or refute word that the checked claim lacks gets "related".
- Ratings that disagree give "uncertain".

Cost: without `GOOGLE_FACTCHECK_API_KEY` nearly every post reads "uncertain". Limits: the denial
check is a word list, so it misses negation written as a suffix (common in Tamil) and it also
withholds a rating from a post that uses "not" for something else.
