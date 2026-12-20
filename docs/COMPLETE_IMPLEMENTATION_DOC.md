# Pramaan — Complete Project Implementation Document

> **CDAC Problem Statement Sr. No. 24:** *Multimodal AI Framework for Regional Language Misinformation Detection and Content Verification*  
> **Domain:** Artificial Intelligence | Natural Language Processing | Computer Vision | Multilingual AI  
> **Target Languages:** Marathi (`mr`), Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), and English (`en`)  
> **Team Members (4 Equal Parts):** **Pratham (Team Leader)** · **Pranav** · **Hunain** · **Pushkar**

---

## Executive Overview & Guide Review-1 Compliance Matrix

**Pramaan** (Hindi/Marathi: *"proof, evidence"*) is an end-to-end **Chrome Extension (Manifest V3) + FastAPI Multimodal Backend** that verifies social-media posts and online articles across **text, image, and metadata**, returning a **0–100 veracity score**, **5 verdict bands**, **plain-language localized reasons**, **visual & token-level explainability**, and **HTTP-verified credible source links**.

### Compliance Matrix Against Problem Statement & Guide Instructions

| # | Guide Review-1 Instruction / Objective | Implementation Status in Pramaan | Key Modules & Mechanisms |
|---|---|---|---|
| 1 | **Use a multimodal LLM if college/professor allows it** | **Implemented (Feature-Flagged & Verified Live)** | `apps/api/llm/mm_verifier.py` behind `USE_MM_LLM` flag (`config/models.yaml`: `gemini-3.1-flash-lite` with automatic fallback to `gemini-3-flash-preview` and `gemini-2.5-flash`). Resizes images (`_compact_image_for_llm`), cross-checks post text + image strictly against retrieved snippets, classifies image integrity (`authentic`, `ai_generated`, `manipulated`, `mismatch`, `unclear`), and strips any hallucinated URLs (`strip_urls`). |
| 2 | **Add proper/correct news source links for the claim** | **Implemented** | `config/sources.yaml` (30 allowlisted fact-checkers & news outlets across `en, mr, hi, ta, bn`), `apps/api/evidence/live_lookup.py` (Google Fact Check API, key-less Bing News RSS `lookup_allowlisted_bing_news`, NewsAPI, allowlisted RSS feeds), and SSRF-safe live URL verification (`apps/api/evidence/link_check.py`). |
| 3 | **Verify image–text mismatch (e.g., current news using an old image)** | **Implemented** | Three complementary signals: (a) **Multilingual CLIP** (`clip-ViT-B-32-multilingual-v1` + `clip-ViT-B-32`, threshold `0.2127` on `en, hi, mr`) in `apps/api/branches/consistency.py`; (b) **Perceptual 64-bit dHash + EXIF date comparison** against `158` indexed FactDrill images (`apps/api/evidence/reverse_image.py`, `STALE_IMAGE` flag if `> 30` days older than `claimed_date`); (c) Gemini MM-LLM `image_assessment: "mismatch"`. |
| 4 | **Add cross-referencing / evidence retrieval so prediction isn't the only evidence** | **Implemented** | Hybrid retrieval over `22,371` FactDrill fact-check documents encoded with `multilingual-e5-base` (`FAISS` with NumPy fallback in `apps/api/evidence/retrieve.py`), merged with live Google Fact Check / Bing News / RSS lookups. Enforced by a strict **Evidence Gate** (`config/thresholds.yaml`: `min_evidence_count: 1`, `uncertain_score_cap: 59`) so standalone classifiers cannot output high-confidence verdicts without corroborating or refuting sources. |
| 5 | **Use a multilingual dataset & give a strong justification** | **Implemented & Documented** | `docs/datasets.md` justifies combining `X-Fact` (12 balanced languages + held-out Indic `hi, mr, bn`), `FactDrill` (22,371 fact-check records in 13 Indian languages), and `CASIA v2.0` (image manipulation), alongside an empirical rejection audit proving `Zenodo 11408513` (`hi, mr`) and `BanFakeNews-2.0` (`bn`) leaked editorial genre rather than factual truth. |
| 6 | **Scrape own social-media dataset if feasible; otherwise use existing dataset** | **Offline Scraper Built + Curated Dataset Fallback** | Complete ethical offline scraper framework built under `scraper/` supporting **Reddit**, **YouTube**, **public Telegram**, **Mastodon/Bluesky**, and **regional fact-check sites** (BOOM, Alt News, Vishvas News, Factly, Newschecker), complete with `robots.txt` enforcement, `>= 1.5s` rate limiting, MinHash deduplication, salted author-ID PII hashing, and annotation CSV export (`scraper/cli.py`). Because large-scale automated scraping of login-walled platforms (`X`, `Facebook`) violates platform ToS, training and indexing cleanly use curated public datasets (`X-Fact`, `FactDrill`, `CASIA v2.0`) as guided. |
| 7 | **Explainability using SHAP / Grad-CAM** | **Implemented** | `apps/api/explain/text_shap.py` (fast word-removal token attribution benchmarked against `SHAP` library and `LIME`), `apps/api/explain/gradcam.py` (`pytorch-grad-cam` on ViT + Error Level Analysis map rendered in `HeatmapOverlay.tsx`), side-by-side archival photo comparison (`ImageCompare.tsx`), and 5-language plain reason bullets (`apps/api/explain/reasons.py`). |
| 8 | **Community reporting & moderation loop** | **Implemented** | Extension `FeedbackSheet.tsx` submits user corrections (`POST /v1/feedback`) to SQLite/PostgreSQL; Bearer-authenticated moderator endpoints (`GET /v1/admin/feedback`, `POST /v1/admin/feedback/{id}/review`) approve or reject submissions for retraining export. |

---

## Complete Technology Stack

| Layer | Technology & Pinned Version | Role in Pramaan |
|---|---|---|
| **Backend Web Framework** | Python `3.11`, FastAPI `0.115.6`, Uvicorn `0.34.0`, Pydantic v2 `2.10.4`, `pydantic-settings` `2.7.1`, `httpx` `0.28.1` | Async request orchestration, multipart upload handling, strict API contracts, async external HTTP lookups, threadpool ML inference |
| **NLP & Transformers** | PyTorch `2.5.1`, `transformers` `4.48.3`, `accelerate` `1.3.0`, `sentencepiece` `0.2.0`, `scikit-learn` `1.6.1` | Fine-tuned `xlm-roberta-base` (primary style model), `bert-base-multilingual-cased`, `google/muril-base-cased`, TF-IDF baseline |
| **Vision & Cross-Modal ML** | `torchvision` `0.20.1`, `google/vit-base-patch16-224`, `sentence-transformers` `3.4.1` (`clip-ViT-B-32-multilingual-v1` + `clip-ViT-B-32`), Pillow `11.1.0` | ViT forgery detector, Error Level Analysis (ELA), EXIF provenance extraction, 64-bit perceptual dHash, multilingual caption–image similarity |
| **Evidence Vector Search** | `multilingual-e5-base`, `faiss-cpu` `1.16.1`, NumPy `2.2.3` | Semantic retrieval over 22,371 FactDrill documents (`IndexFlatIP` / normalized cosine fallback) + live news/fact-check merge |
| **Explainability** | `grad-cam` `1.5.7`, `shap` `0.51.0`, custom perturbation/LIME evaluators | Token-level text highlights (`text_shap.py`), ViT Grad-CAM / ELA saliency overlays (`gradcam.py`), localized reason builder (`reasons.py`) |
| **Multimodal LLM (Flagged)** | Google Gemini REST API (`gemini-3.1-flash-lite` primary; `gemini-3-flash-preview`, `gemini-2.5-flash` fallbacks) | Evidence-grounded claim verification and multimodal AI/morph/mismatch detection behind `USE_MM_LLM` |
| **Database & Caching** | SQLite (dev) / PostgreSQL 16 (`psycopg[binary]` `3.2.13`), SQLAlchemy `2.0.36`, Alembic `1.14.0`, 24 h in-memory LRU cache | Salted post-hash verification logs (`verifications`), moderation queue (`feedback`), URL check TTL cache (`evidence_cache`), corpus metadata (`corpus_docs`) |
| **Chrome Extension (MV3)** | React `18.3.1`, TypeScript `5.7.3` (`strict: true`), Vite `6.0.11`, Tailwind CSS `3.4.17`, `i18next` `24.2.1`, `lucide-react` `0.474.0`, `@fontsource/*` (Inter, Source Serif 4, JetBrains Mono, Noto Sans Devanagari/Tamil/Bengali) | DOM post extraction (`X`, `Facebook`, `OpenGraph`), 5-language reactive UI (`en, mr, hi, ta, bn`), interactive heatmap/compare controls, feedback sheet |
| **MLOps, QA & Tooling** | `datasets` `3.2.0`, `wandb` `0.19.6`, `huggingface-hub` `0.28.1`, `pytest`, `vitest` `3.0.4`, `ruff`, `black`, `mypy`, `eslint`, Docker, GitHub Actions | Reproducible training/evaluation scripts, experiment tracking, static analysis, unit/integration testing (`207` Python + `9` TS tests) |

---

## System Architecture Diagram

```mermaid
flowchart LR
    Ext["Chrome Extension (MV3)<br/>Popup + Content Extractors<br/>(en, mr, hi, ta, bn)"] -->|"POST /v1/verify<br/>multipart: text, image, meta"| API["FastAPI Lifespan App<br/>(apps/api/main.py)"]

    subgraph Parallel["Parallel Execution (Threadpool ML + Async I/O)"]
        T["Text Branch<br/>XLM-R + Word Removal"]
        I["Image Branch<br/>ViT + ELA + EXIF + 64-bit dHash"]
        C["Consistency Branch<br/>Multilingual CLIP"]
        M["Metadata Branch<br/>Allowlist + Date Delta + URL Rules"]
        E["Evidence Engine<br/>E5 FAISS + Google Fact Check<br/>+ Bing News RSS + Allowlisted RSS"]
        R["Stale-Image Check<br/>pHash Index (158 FactDrill images)<br/>+ Reverse Image Lookup"]
    end

    API --> T & I & C & M & E & R
    T & I & C & M & E & R --> LLM["Optional MM-LLM (USE_MM_LLM)<br/>Gemini 3.1 Flash Lite<br/>Grounded strictly on snippets + image"]
    LLM --> Fusion["Rule-Based Fusion & Evidence Gate<br/>(apps/api/fusion/early.py)"]
    Fusion --> Explain["Explainability Engine<br/>Token Highlights + Grad-CAM/ELA<br/>+ 5-Lang Reasons + URL Validation"]
    Explain -->|"JSON VerifyResponse<br/>(0–100 score, band, sources)"| Ext
    API --> DB[("SQLite / PostgreSQL<br/>Salted Hashes + Feedback Queue")]
```

---

## Work Distribution — 4 Equal Parts

| Team Member | Assigned Ownership Area | Core Code & Deliverable Modules |
|---|---|---|
| **1. Pratham (Team Leader)** | Problem Alignment, System Architecture, FastAPI Orchestration, Fusion Rules, Dataset Strategy & QA | `apps/api/main.py`, `apps/api/routers/verify.py`, `apps/api/schemas/`, `apps/api/fusion/`, `config/thresholds.yaml`, `docs/datasets.md`, CI/testing |
| **2. Pranav** | Multilingual NLP Branch, X-Fact / MuRIL / TF-IDF Experiments, Text Explainability (`SHAP` / `LIME`), & 5-Language Localization | `apps/api/branches/text.py`, `ml/text/*`, `apps/api/explain/text_shap.py`, `text_lime.py`, `reasons.py`, `ml/explain/*`, `apps/extension/src/i18n/*` |
| **3. Hunain** | Computer Vision Forensics (`ViT`, `ELA`, `EXIF`, `Grad-CAM`), CLIP Consistency, Stale-Image Forensics, & Gemini MM-LLM Verifier | `apps/api/branches/image.py`, `consistency.py`, `ml/image/*`, `ml/consistency/*`, `apps/api/explain/gradcam.py`, `apps/api/evidence/reverse_image.py`, `apps/api/llm/mm_verifier.py` |
| **4. Pushkar** | Cross-Referencing Evidence Engine (`FAISS` + Live News/Fact-Checks), Offline Social-Media Scraper, Chrome MV3 Extension, & Feedback Loop | `retrieval/*`, `apps/api/evidence/retrieve.py`, `live_lookup.py`, `link_check.py`, `config/sources.yaml`, `scraper/*`, `apps/extension/*`, `routers/feedback.py`, `admin.py` |

---

# Part 1 — Pratham (Team Leader): System Architecture, Orchestration, Datasets & Quality Engineering

## 1.1 Problem Statement Alignment & Architecture Design

Pramaan directly addresses all five objectives and expected outputs from **CDAC Problem Statement Sr. No. 24**:
1. **Multilingual NLP coverage** across **Marathi (`mr`), Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), and English (`en`)** (`O1`, `O4`).
2. **Computer vision forensics** detecting tampered pixels, stripped/altered EXIF metadata, and archival photo recycling (`O2`).
3. **Cross-modal text–image–metadata fusion** surfacing semantic contradictions when caption text and image context diverge (`O3`).
4. **Source-backed 0–100 veracity scoring** eliminating black-box verdicts (`O5`).
5. **End-to-end deliverable loop**: Chrome MV3 extension, evidence cross-referencing engine, XAI visual/textual explanations, and moderator feedback capture.

### Backend Lifecycle & Concurrency (`apps/api/main.py` & `apps/api/routers/verify.py`)
- **Single Startup Loading (`lifespan`)**: Heavy model artifacts (`models/style_xlmr`, `models/image_vit`, `clip-ViT-B-32-multilingual-v1`, `clip-ViT-B-32`, `multilingual-e5-base` FAISS index, 158-image pHash lookup) are loaded once into `app.state` during FastAPI startup—never per request—preventing request-time memory spikes. Graceful fallback stubs allow API startup even in minimal CPU-only or unit-test environments (`models_loaded: true/false` exposed via `GET /health`).
- **Hybrid Parallel Execution**: Inside `POST /v1/verify`, synchronous PyTorch/NumPy branch computations (`TextBranch`, `ImageBranch`, `ConsistencyBranch`, local FAISS lookup) run inside worker threadpools (`asyncio.to_thread`), concurrently with asynchronous `httpx` external lookups (`lookup_google_factcheck`, `lookup_allowlisted_bing_news`, `lookup_allowlisted_rss`, `lookup_allowlisted_news`).
- **Input Validation, Privacy & Security (`apps/api/core/`)**:
  - Text capped at `5,000` characters, Unicode NFC-normalized (`normalize_text`), and language-identified (`detect_language`).
  - Image uploads validated by MIME type (`image/jpeg`, `image/png`, `image/webp`) and byte limit (`5 MB` / `5,242,880` bytes); EXIF timestamps are extracted prior to stripping metadata (`strip_exif_bytes`).
  - **Privacy by design (`PRD PS1`)**: Raw post text and user-visited URLs are never logged or persisted in `verifications`; only salted SHA-256 hashes (`hash_text`), detected language, score/band, model versions, and timestamps are stored.
  - Per-IP sliding-window rate limiting (`enforce_rate_limit`) prevents abuse.
  - In-memory 24-hour TTL cache avoids duplicate external API calls on identical text/image hashes.

## 1.2 Multimodal Datasets & Strong Empirical Justification

Per the project guide's instruction to select a multilingual regional dataset with strong empirical justification, Pramaan audited **11 candidate benchmarks** (`docs/datasets.md`) and enforced strict contamination/licence checks:

| Dataset | Scope & Size Used | Purpose in Pramaan | Empirical Justification & Audit Notes |
|---|---|---|---|
| **X-Fact (MIT)** | `10,124` train / `1,352` val / `2,088` test rows across 12 languages + `2,162` Indic `test_xfact` (`hi, mr, bn`) | Multilingual claim style classifier (`ml/text/prepare.py --xfact`) | Balanced 1:1 inside `(language, fact-check site)` groups so neither language nor publisher name leaks the label. Avoids synthetic translation artifacts; provides genuine professional fact-checker ground truth and regional Indic evaluation coverage (`ta` in-domain; `hi, mr, bn` zero-shot recall). |
| **FactDrill** | `22,371` fact-check documents across 13 Indian languages + `158` downloaded fact-check images | Semantic retrieval corpus (`retrieval/factdrill.py`) & `clip_factdrill` / `image_index` | Specifically curated on Indian social-media rumours in **Hindi, Marathi, Tamil, Bengali, English**, and 8 other Indian scripts. Ideal for grounding regional claims in real Indian fact-checker reporting (BOOM, Alt News, Vishvas News, Factly, Fact Crescendo). |
| **CASIA v2.0** | Held-out split of `1,108` images (`365` with pixel tamper masks) | ViT forgery detector (`ml/image/train_casia.py`) & Grad-CAM pointing eval | Industry-standard splicing/copy-move tampering benchmark. **Data-leakage hygiene applied**: every image is re-saved as JPEG before training/testing (removing TIFF-vs-JPEG file-extension shortcuts) and split strictly by **source scene ID** so no original image appears in both train and test. |
| **Rejected: Zenodo 11408513 (`hi, mr`) & BanFakeNews-2.0 (`bn`)** | Evaluated experimentally, excluded from production model | Contamination audit (`text_style_comparison.md`) | **Strong Empirical Reason for Exclusion**: Character TF-IDF achieved `0.99 (hi)` and `0.98 (mr)` macro-F1 on Zenodo—even after stripping fact-check keywords, `MuRIL` hit `0.97` on Marathi because "fake" samples were editorial fact-check descriptions while "real" samples were mainstream news headlines (and Marathi "real" had only 707 unique articles across 10,000 rows). Excluding them prevents false confidence from genre leakage. |

## 1.3 Fusion Logic, Evidence Gate & Score Calibration

To satisfy **PRD R4** (prediction alone must never decide a verdict) and **Guide Review-1**:
- **5 Verdict Bands (`config/thresholds.yaml`)**: `Credible (80–100)`, `Likely credible (60–79)`, `Uncertain (40–59)`, `Likely misleading (20–39)`, `Misleading / False (0–19)`.
- **Updated Rule-Based Fusion (`apps/api/fusion/early.py`)**:
  - `retrieval_score` carries `0.35` weight whenever corroborating/contradicting evidence exists; otherwise unjudged `"related"` context caps retrieval weight at `0.10` (`retrieval_score = 0.50`) and enforces the **Evidence Gate** (`insufficient_evidence = True`, max score capped at **`59 · Uncertain`**).
  - **Latest Local Enhancement (`news_corroborated`, `mm_supported`, `mm_contradicted`)**: Previously, allowlisted news articles (`Indian Express`, `Times of India`, `Hindustan Times`, `BBC`) only returned `"related"`, causing verified real breaking news to stall at `59 Uncertain`. The updated fusion logic unlocks high-confidence credible scoring (`68–92`, e.g., `88 · Credible` in live testing) when allowlisted news coverage (`>= 2` sources or `>= 1` on an allowlisted publisher URL) and Gemini evidence verification agree (`mm_supported` / `news_corroborated`) with zero contradictions, zero AI/manipulation flags, and zero stale-image reuse.
  - Conversely, verified contradicting fact-checks (`refuted`), Gemini refutation (`mm_contradicted`), stale reused images (`STALE_IMAGE`), or AI-generated/manipulated image findings immediately pull scores down into `Likely misleading` / `Misleading` (`18–28`).
  - Experimental `XLM-R` text-style scores receive **`0.0` fusion weight** in production verdicts while remaining visible via token highlights so weak classifier variance (`0.584` macro-F1) never causes false positives on real news.

## 1.4 Verification & Software Engineering Standards
- **Automated Test Suite**: `207` Python unit & integration tests (`pytest -q -m "not slow"`) + `9` extension component/extractor tests (`vitest run`).
- **Static Quality Gates**: Strictly typed Python (`mypy apps/api` clean across `43` files, `ruff`, `black`) and `TypeScript strict: true` (`eslint`, `tsc --noEmit`).

---

# Part 2 — Pranav: Multilingual NLP, Model Comparisons, Text XAI & Localization

## 2.1 Multilingual Text Representation & Preprocessing (`apps/api/core/lang.py` & `ml/text/`)

Regional social-media posts mix Unicode scripts (Devanagari for Marathi/Hindi, Tamil, Bengali, Latin) with code-mixed phrasing, emojis, and broken punctuation.
- **Normalization (`normalize_text`)**: Applies Unicode **NFC** canonicalization so multi-codepoint Devanagari/Bengali/Tamil matras hash and tokenize identically across Android, Windows, and Chrome DOM extractions.
- **Script + Lexical Language Detection (`detect_language`)**: Combines Unicode block histograms (Devanagari `U+0900–U+097F`, Bengali `U+0980–U+09FF`, Tamil `U+0B80–U+0BFF`) with high-frequency function-word discriminators separating **Marathi** (e.g., `आहे`, `नाही`, `येथे`, `यांनी`, `पुणे`) from **Hindi** (`है`, `नहीं`, `और`, `किया`). Tolerates Romanized/code-mixed inputs by gracefully defaulting ambiguous Latin spans to `en`.
- **Claim Extraction (`apps/api/evidence/claim_extract.py`)**: Scores sentences (`_score_sentence`, `SENTENCE_SPLIT_RE`) using named-entity/number density, assertive verb cues, and length heuristics (`extract_claims(text, max_claims=3)`) so noisy multi-paragraph forwards yield crisp primary claims for retrieval.

## 2.2 Multilingual Model Benchmarking (`ml/text/`)

To meet Objective **O1** (*fine-tune multilingual NLP models for regional misinformation*), three distinct architectures were trained and evaluated cleanly with fixed seeding (`ml/common/seed.py`, seed `42`):
1. **Primary Transformer — `xlm-roberta-base` (`ml/text/configs/style_xlmr.yaml`)**: Cross-lingual 100-language RoBERTa backbone fine-tuned on the de-leaked `10,124`-row balanced X-Fact split (`models/style_xlmr`), calibrated post-hoc with validation temperature scaling (`calibration.json`, `_load_temperature`).
2. **Baseline Transformer — `bert-base-multilingual-cased` & `google/muril-base-cased` (`style_muril.yaml`)**: `MuRIL` (specifically pre-trained on 17 Indian languages + transliterated text) was evaluated alongside a character n-gram **TF-IDF + Logistic Regression** baseline (`--baseline-only`) via `python -m ml.text.compare`.

### Measured NLP Findings (`docs/results/text_style_comparison.md`)
- On the unbiased per-(language, site) `X-Fact` test split (`2,088` balanced rows across 12 languages):
  - **`xlm-roberta-base`**: Mean per-language **macro-F1 = `0.584`** (`overall = 0.594`)
  - **Character TF-IDF Baseline**: Mean per-language **macro-F1 = `0.563`** (`overall = 0.595`)
  - **`google/muril-base-cased`**: Mean per-language **macro-F1 = `0.334`** (degenerate under single-shot 3-epoch low-Indic split)
- **Zero-Shot Indic Misleading Recall (`test_xfact`, `2,162` rows)**: `xlm-roberta-base` achieved **`0.631` (Hindi)**, **`0.575` (Marathi)**, and **`0.711` (Bengali)**. Because `test_xfact` contains only 1 credible Indic row, Pramaan explicitly reports recall paired with the balanced false-alarm rate (`~33%`) and assigns XLM-R weight `0` in final verdict scoring so regional true news is never misclassified solely from writing style.

## 2.3 Word-Level Text Explainability (`apps/api/explain/text_shap.py`, `text_lime.py`, `ml/explain/compare_xlmr.py`)

To fulfill **Guide Review-1 Explainability (SHAP/LIME)** without blowing interactive browser latency budgets:
- **Implemented Methods**:
  - `explain_with_partition_shap` (`shap==0.51.0` Partition Explainer aggregating sub-word Shapley values onto word spans).
  - `explain_text_lime` (perturbation-based sparse linear surrogate over word presence masks).
  - `explain_text_shap` (single-word leave-one-out removal attribution mapping signed confidence shifts `[-1.0, +1.0]` directly to `TokenHighlight(token, weight, start, end)` character offsets).
- **Benchmarking (`60` X-Fact claims in `docs/results/explain_xlmr.md`)**:

| Attribution Method | Deletion Drop (higher = better faithfulness) | Insertion Gain (higher = better sufficiency) | Mean Latency per Claim |
|---|---|---|---|
| **SHAP Partition Explainer** | `0.099` | `0.110` | `2,917 ms` |
| **LIME Surrogate** | `0.109` | `0.117` | `438 ms` |
| **Fast Word-Removal (shipped in runtime)** | **`0.101`** | `0.084` | **`112 ms`** (4–26× faster) |

Word-removal matches SHAP's deletion drop (`0.101` vs. `0.099`) at **`112 ms`**, keeping total extension response times snappy on CPU servers while highlighting sensationalist vs. credible words directly inside the popup (`TextHighlight.tsx`).

## 2.4 5-Language Explanation Engine & UI Localization

- **Backend Reason Generator (`apps/api/explain/reasons.py`)**: Translates structured pipeline flag codes (`STALE_IMAGE`, `IMAGE_TAMPERED`, `LOW_CLIP_SIM`, `REFUTED_BY_SOURCES`, `SUPPORTED_BY_SOURCES`, `INSUFFICIENT_EVIDENCE`, `NO_DATE_OR_EXIF`, etc.) into up to 5 clear, non-accusatory bullets (`"Likely misleading / not supported by sources"`, complying with `PRD PS4`) localized across **`en`, `mr`, `hi`, `ta`, and `bn`**.
- **Frontend Translation Bundles (`apps/extension/src/i18n/{en,mr,hi,ta,bn}.json`)**: Powered by `i18next` and `react-i18next`; UI chrome, tabs (`Result / Why / Sources`, e.g., `निकाल / का? / स्रोत` in Marathi), accessibility labels, and verdict descriptions dynamically match the detected post language or manual selector (`LanguageSwitcher.tsx`).

---

# Part 3 — Hunain: Vision Forensics, Image–Text Mismatch, Stale-Image Provenance & Gemini MM-LLM

## 3.1 Image Tampering Forensics (`apps/api/branches/image.py`, `ml/image/`)

Social-media misinformation routinely spreads doctored, spliced, or manipulated photos stripped of original camera metadata. `ImageBranch` executes a four-part forensic pass in parallel:
1. **Vision Transformer (`google/vit-base-patch16-224`, `models/image_vit`)**: Fine-tuned on normalized JPEG exports from `CASIA v2.0` (`ml/image/prepare_casia.py`, `ml/image/train_casia.py`).
   - **Held-out CASIA v2 Evaluation (`1,108` images, `docs/results/image_casia.md`)**: Accuracy = **`0.781`**, Macro-F1 = **`0.753`**, Tampered Recall = **`0.677`**, False Positive Rate = **`0.168`**. At the runtime `0.60` alert threshold, ViT catches `49.9%` of tampered photos while holding real-photo false flags down to `11.0%`.
2. **Error Level Analysis (`ml/image/ela.py`)**: Re-compresses the submitted image at JPEG quality 90, computes pixel-wise residual error intensities (`mean`, `std`, `p95`, spatial quadrant ratios), and benchmarks an interpretable 6-feature ELA/EXIF baseline (which matched ViT at `0.781` accuracy / `0.753` F1, documented transparently in `FINAL_REPORT.md`).
3. **EXIF Extraction Before Stripping**: Parses `DateTimeOriginal`, camera `Make/Model`, and software tags (`Photoshop`, `GIMP`, AI tools) before calling `strip_exif_bytes` so privacy-sensitive metadata is never cached downstream.
4. **64-bit Difference Hash (`compute_dhash`)**: Generates a rotation/compression-resilient perceptual fingerprint used for archival image matching.

## 3.2 Visual Explainability (`apps/api/explain/gradcam.py` & `HeatmapOverlay.tsx`)

- **`generate_gradcam_overlay`**: Computes spatial **Grad-CAM** activations (`pytorch-grad-cam` `1.5.7`) over the fine-tuned ViT attention blocks for the `"tampered"` class when ViT is loaded, or falls back smoothly to an **ELA residual saliency map** (`_compute_ela_saliency`), encoding an RGBA heatmap overlay (`gradcam_png_base64`) plus textual peak-quadrant summary (`_describe_peak_region`).
- **Honest Localization Audit (`ml/image/gradcam_pointing.py`)**: On `365` masked CASIA test images, Grad-CAM peak attention aligned inside the ground-truth tamper mask `8.0%` of the time (`8.0%` chance baseline; ELA `11.0%`). Therefore, Pramaan explicitly labels the overlay (`gradcam_alt`) as showing *regions the model weighted* (rather than claiming exact edit pixel boundaries) and renders an interactive opacity slider + original toggle inside `HeatmapOverlay.tsx`.

## 3.3 Image–Text Mismatch & Old-Photo Reuse (`consistency.py` & `reverse_image.py`)

Directly answering Guide Review-1 (**"Verify image–text mismatch — e.g., current news using an old 2025 image"**):
1. **Multilingual CLIP Semantic Consistency (`apps/api/branches/consistency.py`)**:
   - Uses `clip-ViT-B-32-multilingual-v1` (text encoder) aligned with `clip-ViT-B-32` (image encoder) to compute caption–image cosine similarity.
   - **Measured on FactDrill Out-of-Context Pairs (`162` pairs / `81` images, `docs/results/clip_factdrill.md`)**: Overall ROC-AUC = **`0.765`**; **`en = 0.963`**, **`hi = 0.826`**, **`mr = 0.758`**, `ta = 0.386`. Across the three enabled languages (`en, hi, mr` in `config/thresholds.yaml`), ROC-AUC reaches **`0.852`** (95% CI `0.79–0.91`), catching **`63.5%`** of mismatched captions at **`0.2127`** similarity cut-off with only `9.5%` false alarms.
2. **Stale / Reused Image Detection (`apps/api/evidence/reverse_image.py` & `retrieval/image_index.py`)**:
   - Indexes **`158` archival fact-check visuals** from FactDrill via `LocalPHashBackend` (`hamming_distance_hex`), optionally paired with external reverse-image lookup (`ExternalReverseImageBackend`).
   - `evaluate_stale_image` compares the earliest `first_seen_date` (from reverse match or EXIF `DateTimeOriginal`) against the post's `claimed_date`. Any gap exceeding **`stale_days = 30`** triggers `STALE_IMAGE`, lowers the score into `Likely misleading`, attaches a `clock` reason alert, and populates `ImageComparison(earlier_url, source, first_seen_date)` for side-by-side viewing (`ImageCompare.tsx`).
   - **Live Verified Test Case**: Submitting Marathi flood text (`"पुणे येथे आज मोठा पूर आला आहे, हा फोटो आजचा आहे"`) with `claimed_date = 2026-12-20` and sample photo `324f3df85aec.png` detects the `2019-08-22` BOOM Live source (`> 7` years stale) + CLIP mismatch + ELA map, returning **`28 · Likely misleading` (`संभवतः दिशाभूल करणारे`)**.

## 3.4 Optional Evidence-Grounded Multimodal LLM (`apps/api/llm/mm_verifier.py`)

Directly answering Guide Review-1 (**"Use a multimodal LLM if your college/professor allows it"**):
- Controlled cleanly via `USE_MM_LLM` environment variable and `config/models.yaml` (`gemini-3.1-flash-lite` primary, auto-failing over on HTTP `404`/`429` to `gemini-3-flash-preview` and `gemini-2.5-flash`).
- **Anti-Hallucination & Multimodal Safety Guardrails**:
  - **Image Compaction (`_compact_image_for_llm`)**: Automatically thumbnails large uploads (`<= 768x768`, JPEG `q=82`) above `180 KB` so multimodal Gemini calls complete well inside the timeout budget.
  - **Evidence-Grounded Prompt (`build_grounded_prompt`)**: Instructs Gemini to evaluate core claim support strictly against retrieved `doc_id` snippets while simultaneously inspecting attached visuals for AI-generation artifacts, morphing/compositing, or caption–image mismatch (`image_assessment`).
  - **Strict Output Sanitization (`sanitize_mm_verifier_output`)**: Enforces Pydantic schema `MMVerifierOutput`, discards any `cited_doc_ids` not present in the retrieved candidate set, and strips any regex-matched URLs (`strip_urls`) so the LLM can never invent fake citations.
  - **Disagreement Safeguard (`detect_classifier_disagreement`)**: Flags conflicts between classifier/evidence signals and Gemini's rationale to widen uncertainty transparently.

---

# Part 4 — Pushkar: Cross-Referencing Engine, Social-Media Scraper, Chrome Extension & Feedback Loop

## 4.1 Hybrid Evidence Retrieval & Link Validation (`retrieval/` & `apps/api/evidence/`)

Directly fulfilling **Guide Review-1** (**proper/correct news source links** and **cross-referencing so model prediction is never the only evidence**):
1. **Local Dense Fact-Check Index (`retrieval/factdrill.py` & `apps/api/evidence/retrieve.py`)**:
   - Encodes **`22,371` FactDrill fact-check documents** using `multilingual-e5-base` into a FAISS `IndexFlatIP` vector store (with automatic NumPy cosine fallback).
   - **Evaluated Retrieval Quality (`2,000` sampled claims, `docs/results/retrieval_factdrill.json`)**: Whole-claim **`Recall@1 = 0.607`**, **`Recall@5 = 0.837`** (exceeding the `0.70` PRD target); single-sentence queries achieve `Recall@1 = 0.343`, `Recall@5 = 0.525` at cut-off `0.8467`.
   - **Post-Processing Noise Guard**: `verify.py` verifies significant content-word overlap (`query[:400]`) so unrelated high-density E5 neighbors do not drown real news hits.
2. **Multi-Source Live Lookup (`apps/api/evidence/live_lookup.py`)**:
   - Runs four live sources concurrently per request:
     - **Google Fact Check Tools API** (`lookup_google_factcheck`) with loose-rating filtering (`_drop_loose_ratings`) and two-way denial protection (`post_negates` in `stance.py`).
     - **Key-less Allowlisted Bing News RSS (`lookup_allowlisted_bing_news`)**: Queries Bing News scoped strictly via `_BING_SITE_FILTER` (`bbc.com`, `thehindu.com`, `indianexpress.com`, `ndtv.com`, `timesofindia.indiatimes.com`, `hindustantimes.com`, `reuters.com`, `apnews.com`, `altnews.in`, `boomlive.in`), resolves redirect URLs (`_extract_bing_target_url`), and ranks matching stories dynamically by query token overlap.
     - **Allowlisted Direct RSS Feeds (`lookup_allowlisted_rss`)**: Cached (`900s` TTL) feeds across BBC India, The Hindu, Indian Express, NDTV, Times of India, Hindustan Times, Alt News, and Vishvas News.
     - **NewsAPI (`lookup_allowlisted_news`)**: Optional live news search gated strictly to `config/sources.yaml`.
3. **Domain Allowlist & SSRF-Safe Link Check (`config/sources.yaml` & `apps/api/evidence/link_check.py`)**:
   - Strictly restricts displayed evidence links to **`30` vetted allowlisted domains** (`14` fact-checkers including BOOM Live, BOOM Marathi, Alt News, Factly, Newschecker, Vishvas News, Fact Crescendo, PIB Fact Check, AFP, India Today, WebQoof, NewsMobile, Full Fact, Snopes; `16` news outlets including Reuters, AP, BBC, The Hindu, Indian Express, NDTV, Times of India, Hindustan Times, Mint, ThePrint, Scroll, PTI, Lokmat, Maharashtra Times, Anandabazar Patrika).
   - `validate_evidence_url` strips UTM/tracking parameters, blocks private/loopback/link-local IP addresses (SSRF protection), enforces a `5 s` timeout, identifies cleanly with `User-Agent`, and caches link status for `24 h` (accepting `HTTP 403` strictly for Google Fact Check rated links where cloudflare/bot protection blocks automated HEAD checks).

## 4.2 Offline Social-Media & Fact-Checker Scraper Pipeline (`scraper/`)

Directly addressing **Guide Review-1** (**"Consider scraping your own dataset from social-media pages if feasible; if not, use an existing dataset"**):
- Built a modular, ethics-first **offline dataset acquisition & cleaning toolkit** (`scraper/`, strictly decoupled from `apps/api/`):
  - **Public Platform Connectors (`scraper/sources/`)**:
    - `reddit.py`: Public JSON subreddit crawler (`fetch_subreddit_public`, `parse_reddit_listing`).
    - `youtube.py`: Public video claim/caption collector (`search_youtube_public`, `parse_youtube_search_response`).
    - `mastodon_bluesky.py`: Decentralized public timeline harvester (`fetch_mastodon_public_timeline`, `parse_mastodon_statuses`).
    - `telegram.py`: Public channel message normalizer (`normalize_public_telegram_message`).
    - `factcheck_sites.py`: Regional fact-checker crawler (`crawl_site`, `parse_boom_listing_html`, `parse_altnews_listing_html`, `parse_vishvas_listing_html`) enforcing `RobotsGuard` (`robots.txt`) and `RateLimiter` (`>= 1.5 s` delay per domain).
  - **Cleaning, Ethics & Export Pipeline (`scraper/pipeline/`, `scraper/cli.py`)**:
    - `pii_hash.py`: Scrubs emails/phone numbers (`scrub_pii`) and replaces author handles with salted SHA-256 hashes (`hash_author_id`).
    - `lang_filter.py`: Retains `mr, hi, ta, bn, en` posts (`filter_by_language`).
    - `dedupe.py`: 64-permutation **MinHash** near-duplicate removal over 5-char shingles (`minhash_signature`, `dedupe_posts`).
    - `image_fetch.py`: SSRF-safe media download + 64-bit `compute_dhash`.
    - `annotate_export.py`: Exports structured annotation sheets (`export_annotation_csv`), computes inter-annotator agreement (`cohens_kappa`), and converts adjudicated labels into unified `GoldItem` JSONL (`import_annotations_to_gold`).
- **Dataset Fallback Decision**: Live authenticated scraping of closed feeds (`X`, `Facebook`) poses ToS and login-wall constraints; therefore, the scraper architecture stands ready and unit-tested while shipped training and retrieval responsibly rely on audited public datasets (`X-Fact`, `FactDrill`, `CASIA v2.0`).

## 4.3 Chrome Manifest V3 Extension UI (`apps/extension/`)

Built with **React 18 + TypeScript (`strict: true`) + Vite + Tailwind CSS + Design Tokens** (`DESIGN_SYSTEM.md`):
- **Content Extraction (`src/content/extractors.ts`)**: DOM extractors for `X` (`extractXPost`), `Facebook` (`extractFacebookPost`), and news articles (`extractGenericArticle`, updated to ignore navigation/header/footer/sidebar clutter). Sends extracted text, up to 3 image URLs, author, claimed date, and source URL to the popup—never mutating page DOM from popup code and holding minimal MV3 permissions (`activeTab`, `scripting`, `storage`).
- **Multimodal Verification Workspace (`src/popup/Popup.tsx` & `src/components/`)**:
  - **Inputs**: Claim editor (`5,000` chars), one-click *Read page post*, manual date picker (`claimed_date`), drag-and-drop `Dropzone` (verified against `5 MB` and JPEG/PNG/WebP limits; cross-origin URL fetches avoided cleanly via backend SSRF-safe download), language switcher (`en, mr, hi, ta, bn`), and instant offline-capable demo presets.
  - **Results (`Result` tab)**: Animated accessible `ScoreGauge` (`0–100`), color + icon + text `VerdictBadge`, localized `ReasonList` (including expandable Gemini AI cross-check rationale), and `BranchBreakdown`.
  - **Explainability (`Why` tab)**: Expandable token highlights (`TextHighlight.tsx`), interactive `HeatmapOverlay.tsx` with opacity slider (`Grad-CAM` / `ELA`), and side-by-side `ImageCompare.tsx` when `STALE_IMAGE` matches an archival photo.
  - **Cross-References (`Sources` tab)**: Clickable verified `EvidenceItem` cards displaying publisher, date, stance pill (`Supports` / `Contradicts` / `Related`), and semantic match percentage.
  - **Accessibility & States**: Complete loading skeletons (`Skeleton`), empty/error states (`EmptyState`, `ErrorState`), insufficient-evidence callouts, keyboard focus management, and verified `360px` / `400×600` popup layouts.

## 4.4 Human-in-the-Loop Feedback & Admin Moderation (`routers/feedback.py` & `routers/admin.py`)

- **Community Reporting (`FeedbackSheet.tsx` → `POST /v1/feedback`)**: Users flag disagreements from any result card by choosing a corrected label (`credible`, `misleading`, `uncertain`) and an optional note, persisted to the `feedback` table with status `"pending"` and confirmed via a non-intrusive `Toast`.
- **Moderator Review Queue (`GET /v1/admin/feedback`, `POST /v1/admin/feedback/{feedback_id}/review`)**: Protected by Bearer-token authentication (`ADMIN_TOKEN` env var); moderators inspect queued entries and transition items to `"approved"` or `"rejected"` (`reviewer` + `reviewed_at` recorded) for future gold-set export and retraining.

---

## Verified End-to-End Test Matrix (Local Live System)

All checks below were executed live against the running FastAPI backend (`uvicorn apps.api.main:app`, `models_loaded: true`, `use_mm_llm: true`) and built extension (`apps/extension/dist/popup.html`), captured in the project demo walkthrough ([demo/pramaan_explainer.mp4](demo/pramaan_explainer.mp4)):

| Test Scenario | Input Summary | Live Verdict | Evidence / Key Finding Surfaced |
|---|---|---|---|
| **1. True Journalism (`en`)** | `"Ketan Agarwal murder case twist, witness says Siya, Chetan pushed him off Pune fort..."` | **`88 · Credible`** | Live Bing News + RSS corroborate via **Indian Express**, **Times of India**, and **Hindustan Times**; Gemini confirms core claim against snippets. |
| **2. Viral Hoax (`en`)** | `"UNESCO declared Jana Gana Mana the best national anthem in the world"` | **`18 · Misleading (false)`** | Google Fact Check & FactDrill return **FACTLY**, **Snopes**, and **Fact Crescendo** (`Contradicts`). |
| **3. Stale / Reused Flood Photo (`mr`)** | `"पुणे येथे आज मोठा पूर आला आहे, हा फोटो आजचा आहे"` + `324f3df85aec.png` + date `2026-12-20` | **`28 · Likely misleading`** | Detects **2019-08-22 BOOM Live** archival reuse (`> 30` days old `STALE_IMAGE`), CLIP caption mismatch, Marathi SHAP tokens, and ELA/saliency overlay. |
| **4. Feedback & Admin Review** | User submits correction on `pramaan-0ec6496a87de` via popup | **`approved`** | `POST /v1/feedback` (`200 OK`) queues item; `GET /v1/admin/feedback` + `POST /v1/admin/feedback/{id}/review` approves record cleanly. |

---

## Repository Quick-Reference Commands

```bash
# 1. Start Backend API (FastAPI + models + FAISS + optional Gemini)
uvicorn apps.api.main:app --reload --port 8000

# 2. Build & Test Chrome Extension (MV3)
cd apps/extension && npm ci && npm run build && npm test

# 3. Run Backend QA Suite
pytest -q -m "not slow"
ruff check . && black --check . && mypy apps/api

# 4. Run Offline Scraper Pipeline (Ethics-enforced fact-check crawl -> annotation CSV)
python -m scraper.cli --sites boom altnews vishvas --max-items 25

# 5. Re-run ML Training & Evaluations
python -m ml.text.prepare --xfact
python -m ml.text.train --config ml/text/configs/style_xlmr.yaml
python -m retrieval.factdrill
python -m ml.image.train_casia
python -m retrieval.image_index
```
