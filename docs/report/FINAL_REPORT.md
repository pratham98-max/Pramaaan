# Pramaan — Final Project Report

> CDAAC Industry Project (Sr. No. 24) · Multimodal Regional-Language Misinformation Verification
>
> **Status 2026-12-15:** the text model, evidence search, API and extension are built and tested. The image
> model, image-text matching and learned fusion are **not** trained, and several PRD targets were missed or
> could not be measured. This report states what was measured and where. Plain-language summary: README,
> section "What is measured, and what is not".

---

## 1. Problem

Social-media misinformation across Indian regional languages (**Marathi, Hindi, Tamil, Bengali**) and Indian English frequently combines a caption with an out-of-context or manipulated image and misleading date/source metadata. Existing detectors exhibit three key gaps:

1. **English bias**: Models evaluated primarily on English benchmarks suffer high false-negative rates on Devanagari, Tamil, Bengali, and code-mixed posts.
2. **Unimodal blind spots**: A caption and an old photo may each look plausible alone, while the contradiction between claimed date/location and earliest visual appearance (`STALE_IMAGE`) is the strongest signal.
3. **Opaque verdicts**: Returning a bare `"Fake"` label without corroborating evidence or token/region attributions erodes user trust.

---

## 2. Related Work

- **Multilingual fact verification**: `XLM-RoBERTa`, `mBERT`, and `MuRIL` trained on `HinFakeNews`, `FactDrill`, `X-Fact`, `BanFakeNews`, and `MuMiN`.
- **Image manipulation & out-of-context detection**: `CASIA v1/v2`, `Columbia`, and `COVER` for splicing/copy-move forensics; Error Level Analysis (`ELA`) + EXIF provenance; `COSMOS` / `NewsCLIPpings` with multilingual CLIP alignment.
- **Explainable verification**: Post-hoc token attributions (`SHAP`, `LIME`), Vision Transformer saliency (`Grad-CAM`), and evidence-grounded retrieval-augmented verification.

---

## 3. Datasets & Justification

Full dataset cards, unified schemas (`RawPost`, `GoldItem`), binary label mappings, and licence-verification gates are documented in [docs/datasets.md](../datasets.md).

- **Multilingual coverage**: Combining `HinFakeNews` (`hi`), `BanFakeNews` (`bn`), `FactDrill` (13 Indian languages), `X-Fact`, and the Combined Indic Set covers all 5 target languages (`mr, hi, ta, bn, en`).
- **Custom Marathi/Hindi pipeline (`scraper/`)**: Offline crawler targeting regional fact-checkers (`BOOM Marathi`, `Alt News`) and public APIs (`Reddit`, `YouTube`, public `Telegram`, `Mastodon`), enforcing `robots.txt`, $\ge 1.5\text{ s}$ delay, PII scrubbing, salted author hashing, MinHash deduplication, and two-annotator review ($\kappa$).
- **Cross-dataset discipline**: Training image forensics on `CASIA v2.0` and evaluating on `CASIA v1.0 / Columbia / COVER` explicitly exposes dataset overfitting.
- **What was actually used**: `X-Fact` (style model) and `FactDrill` (evidence search). `HinFakeNews`, the IEEE Indic set, `MuMiN`, `COSMOS` and `CASIA` were not obtained (login or access needed). No Pramaan gold set exists: the scraper was never run on live sites. Status per dataset: [docs/datasets.md](../datasets.md) section 8.
- **Finding: two datasets that look ideal leak the label.** Zenodo 11408513 (Hindi, Marathi, real and fake) and BanFakeNews-2.0 were downloaded and tested. In the Zenodo sets the "fake" items are fact-check articles about rumours and the "real" items ordinary news, so a character TF-IDF baseline reaches **0.99 (Hindi) and 0.98 (Marathi)** macro-F1 on full text. Marathi "real" has only 707 distinct articles out of 10,000. After cleaning, MuRIL still scored 0.97 on Marathi, because the classes differ in genre (clickbait headlines against descriptions of videos and photos). These scores measure genre, not misinformation, and were not used. Details: [text_style_comparison.md](../results/text_style_comparison.md).
- **Most fact-check data holds only false claims.** X-Fact Hindi, Marathi and Bangla have almost no true claims, so a real-versus-fake model cannot be trained or fully scored for them.

---

## 4. Method (as built)

1. **Text branch (`ml/text/`, `apps/api/branches/text.py`)**: `xlm-roberta-base` fine-tuned on 10,124 X-Fact claims in 12 languages, balanced per (language, site), with temperature scaling fitted on validation data. Compared with a TF-IDF baseline and MuRIL. It is shown in the app as an *experimental writing-style signal* with highlighted words and **has no effect on the verdict**.
2. **Image branch (`ml/image/`, `apps/api/branches/image.py`)**: ELA statistics, EXIF extraction (before stripping), 64-bit dHash and the `STALE_IMAGE` check (flagged only when the post has a claimed date, more than 30 days after the earliest appearance). A ViT classifier can be trained with `ml/image/vit_train.py` but **no weights exist**. The multilingual CLIP consistency branch is **not loaded** and reports "unavailable".
3. **Verdict (`apps/api/fusion/early.py`)**: hand-set rules, not a trained or calibrated model. Only a fact-checker's rating (Google Fact Check, or a labelled stored document) can mark a post supported or contradicted; news and unrated fact-checks are "related". Without a confirming rating, or a reused image, or the optional AI model flagging the image, the result is "uncertain" (score at most 59). The learned fusion code in `ml/fusion/` was tested on synthetic data only and is not used at run time.
4. **Evidence engine (`retrieval/`, `apps/api/evidence/`)**: `multilingual-e5-base` embeddings of 22,371 FactDrill fact-checks, searched with FAISS (NumPy fallback); live Google Fact Check and allowlisted news and RSS lookups; SSRF-safe link validation against [config/sources.yaml](../../config/sources.yaml); optional Gemini verifier (`USE_MM_LLM=false` by default). Stored matches are displayed but not judged.

---

## 5. Experiments and results

| Area | Result | Reading |
|---|---|---|
| Evidence search | 22,371 documents. Whole claim text: Recall@1 0.607, Recall@5 0.837. First sentence only (what the live lookups send): Recall@1 0.343, Recall@5 0.525 | PRD target 0.70 met only for whole text. 2,000 sampled claims in the fact-checker's wording, so optimistic for real posts ([retrieval_factdrill.json](../results/retrieval_factdrill.json)) |
| Similarity cut-off | 0.8467. 95% of claims' own articles clear it for whole text, 48% for one sentence; the best *other* article clears it 97% / 63% of the time | The cut-off does not reject near misses: matches are often about other stories |
| Agreement model (mDeBERTa NLI) | **Gate failed.** On the fact-check of the claim itself it said "contradicts" 12.7% of the time (needed 70%); 4 of 6 similar-event pairs wrongly "contradicts"; 26 of 30 hand-written pairs right | Not used; stored matches shown as "related" ([stance_eval.json](../results/stance_eval.json)) |
| Writing-style model | XLM-R mean per-language macro-F1 0.584, TF-IDF 0.563, MuRIL 0.334 (chance 0.50). 33% of real test claims flagged misleading | Weak; overall macro-F1 0.594 is no better than TF-IDF's 0.595. One untuned 3-epoch run each ([text_style_comparison.md](../results/text_style_comparison.md)) |
| Hindi / Marathi / Bangla misleading recall (X-Fact, never trained on) | XLM-R 0.631 / 0.575 / 0.711 | Marathi target of 0.75 was on the PRD gold set, which does not exist: **not measured there**, and below 0.75 on X-Fact. False alarms are not measurable (one true claim in these sets) |
| Link validation | In a 40-claim sample, 28 of 141 links were dropped: 16 were `hindi.boomlive.in` returning 403, 11 were not on the allowlist, 1 failed | 21% of indexed documents are not on the allowlist at all |
| API speed | Median 0.83 s, p95 3.3 s per request on a laptop with the real model, mostly link checks (implementer measurement, not in `docs/results/`) | 40 claims only; text-only and text-plus-image requests were not timed separately, so the PRD P1/P2 targets are not formally checked |
| Tests | 159 Python tests and 8 extension tests pass; ruff, black, mypy clean | Also pass without the models and index |
| **Not done** | ViT cross-dataset results, CLIP AUC on COSMOS, learned-fusion ablations on real data, MM-LLM ablation, user study (n >= 15) | `make eval` and the `*_sample*` files in `docs/results/` are smoke tests on tiny or synthetic data: do not quote them as results |

Known measurement flaws are listed in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

---

## 6. Explainability (as built)

- **Text attributions**: word-removal attribution (`text_shap.py`; not the SHAP library) shown as highlighted words with the experimental model; a LIME-style surrogate (`text_lime.py`) exists but is not wired into the API. Deletion/insertion checks ([explain_fidelity.json](../results/explain_fidelity.json)) come from a 10-text smoke run on a toy model.
- **Image saliency**: no ViT weights exist, so the overlay is an ELA saliency map, not Grad-CAM, with alt text and an opacity slider.
- **Localized reasons**: up to 5 plain-language bullets in `en, mr, hi, ta, bn`. The Hindi, Marathi, Tamil and Bengali wording has not been checked by a native speaker.
- **User study (n >= 15)**: not done.

---

## 7. System Architecture & UI

- **Backend**: FastAPI (`apps/api/main.py`) loading branches and indexes once at lifespan startup, executing CPU inference in threadpools and external lookups asynchronously in parallel, with 24 h TTL LRU caching, per-IP rate limiting (`429`), SQLAlchemy persistence (salted post hashes only), and bearer-protected `/v1/admin/feedback`.
- **Extension**: Chrome MV3 extension (`apps/extension/`) built with React 18, TypeScript (`strict: true`), Vite, locally bundled `@fontsource` Latin/Devanagari/Tamil/Bengali fonts, CSS design tokens ([DESIGN_SYSTEM.md](../../DESIGN_SYSTEM.md)), 5-language `i18next`, content-script DOM extractors (`X`, `Facebook`, `OpenGraph`), `Dropzone`, `HeatmapOverlay`, `ImageCompare`, `FeedbackSheet`, and offline demo presets.

---

## 8. Ethics, Privacy & Limitations

- **Privacy**: Raw post text is never stored in `verifications` or logs; only salted SHA-256 hashes are persisted unless a user explicitly submits feedback.
- **Security**: SSRF IP blocking, 5 s external timeout, 5 MB upload limits, EXIF stripping after extraction, and server-side-only API keys.
- **Limitations**:
  - Social platforms (X, Facebook) restrict automated scraping; dataset collection prioritizes fact-checkers and public APIs.
  - `COSMOS` / `NewsCLIPpings` are English-centric and require caption translation for Indic evaluation.
  - `STALE_IMAGE` depends on EXIF availability or prior indexing of archival visuals in local pHash / external reverse search, and on the post having a claimed date.
  - Without a Google Fact Check API key nearly every post reads "uncertain"; the verdict rests on fact-checker ratings, which is a deliberate choice after word-matching produced confidently wrong verdicts (see ERROR_ANALYSIS EA-13).
  - A rating for a similar but different claim can still set the verdict, and negation handling is one-way and English-centred.
  - Evidence from FactDrill covers 2013-2020 only, and 21% of its documents are on sites outside the allowlist.

---

## 9. Future Work

- Train and test the ViT tampering model on CASIA, and wire the multilingual CLIP match; both need dataset downloads that were not approved or available.
- Build a hand-labelled Marathi set with true and false claims in the same style (the only proper fix for the writing-style model), with inter-annotator kappa.
- Replace word matching in the stance step with a model that passes the test in `ml/text/eval_evidence.py --stance`; the first candidate failed.
- Tune the XLM-R run (learning rate, epochs, more Indic data); the reported numbers are one untuned run.
- Fix the allowlist gap (needs approval to change `config/sources.yaml`) and the `hindi.boomlive.in` 403.
- Add Telugu, Kannada, Malayalam; quantized ONNX exports; keyframes for short video.
