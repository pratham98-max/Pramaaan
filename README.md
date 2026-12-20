# Pramaan

> **CDAC Problem Statement Sr. No. 24:** *Multimodal AI Framework for Regional Language Misinformation Detection and Content Verification*  
> **Languages:** Marathi (`mr`), Hindi (`hi`), Tamil (`ta`), Bengali (`bn`), and English (`en`)  
> **Team (4 Equal Contributors):** **Pratham (Team Leader)** · **Pranav** · **Hunain** · **Pushkar**

**Pramaan** (Hindi/Marathi: *"proof, evidence"*) is an end-to-end **Chrome Extension (Manifest V3) + FastAPI Multimodal Backend** that verifies social-media posts and news articles across **text, image, and metadata**, returning a `0–100` veracity score, 5 verdict bands, plain-language localized reasons, token/visual explainability, and SSRF-validated credible source links.

- **Full Implementation Report (Markdown):** [docs/COMPLETE_IMPLEMENTATION_DOC.md](docs/COMPLETE_IMPLEMENTATION_DOC.md)
- **Full Implementation Report (PDF):** [docs/Pramaan_Complete_Implementation_Doc.pdf](docs/Pramaan_Complete_Implementation_Doc.pdf)
- **Live End-to-End Demo Video (Real Extension UI + Indian English VO):** [docs/demo/pramaan_explainer.mp4](docs/demo/pramaan_explainer.mp4)

---

## Documentation Index

- [PRD.md](PRD.md) — Product requirements, user flows, metrics, and scope
- [ARCHITECTURE.md](ARCHITECTURE.md) — Monorepo layout, data flow, and tech stack
- [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md) — Visual tokens, typography, components, and accessibility
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Phased roadmap and build status
- [docs/datasets.md](docs/datasets.md) — Dataset cards, unified schemas, licence gates, and justification
- [docs/index.md](docs/index.md) — Project wiki: request flow, branch details, API/config reference, and ADRs
- [docs/decisions/](docs/decisions/) — Architecture Decision Records (`ADR-0001` to `ADR-0010`)
- [docs/report/FINAL_REPORT.md](docs/report/FINAL_REPORT.md) and [docs/report/ERROR_ANALYSIS.md](docs/report/ERROR_ANALYSIS.md) — Measured benchmarks and failure analysis
- [docs/artifacts.md](docs/artifacts.md) — How to download datasets and rebuild model/index artifacts

---

## Guide Review-1 Compliance Summary

| # | Guide Review-1 Requirement | How It Is Implemented in Pramaan |
|---|---|---|
| 1 | **Multimodal LLM (if college/professor allows)** | Feature-flagged Gemini verifier ([`apps/api/llm/mm_verifier.py`](apps/api/llm/mm_verifier.py)) controlled via `USE_MM_LLM` (`gemini-3.1-flash-lite` with fallback to `gemini-3-flash-preview` and `gemini-2.5-flash` in `config/models.yaml`). Compacts uploaded images, cross-checks text + visuals strictly against retrieved `doc_id` snippets, detects AI-generated/manipulated/mismatched visuals, and strips any generated URLs. |
| 2 | **Proper, working credible news source links** | Allowlist of 30 fact-checkers & news outlets in [`config/sources.yaml`](config/sources.yaml), concurrent lookups across Google Fact Check API, key-less Bing News RSS (`lookup_allowlisted_bing_news`), allowlisted RSS feeds, and NewsAPI ([`apps/api/evidence/live_lookup.py`](apps/api/evidence/live_lookup.py)), verified with SSRF-safe URL checks ([`apps/api/evidence/link_check.py`](apps/api/evidence/link_check.py)). |
| 3 | **Image–text mismatch & stale-image detection** | Three checks: (1) Multilingual CLIP alignment (`clip-ViT-B-32-multilingual-v1` + `clip-ViT-B-32` for `en, hi, mr`, cut-off `0.2127`), (2) 64-bit dHash perceptual lookup against 158 FactDrill fact-check images + EXIF date comparison vs. `claimed_date` (`STALE_IMAGE` if `> 30` days older), and (3) Gemini `image_assessment == "mismatch"`. |
| 4 | **Cross-referencing / evidence retrieval** | `multilingual-e5-base` FAISS index over **22,371 FactDrill fact-checks** merged with live Google Fact Check / Bing News / RSS results, guarded by an Evidence Gate (`min_evidence_count: 1`, `uncertain_score_cap: 59`) so predictions alone never produce false certainty. |
| 5 | **Multilingual dataset & strong justification** | Combines `X-Fact` (12 balanced languages + Indic `test_xfact`), `FactDrill` (22,371 records across 13 Indian languages), and `CASIA v2.0` (source-split JPEG normalized), while empirically auditing and rejecting `Zenodo 11408513` (`hi, mr`) and `BanFakeNews-2.0` (`bn`) due to editorial genre leakage ([`docs/datasets.md`](docs/datasets.md)). |
| 6 | **Scrape social-media dataset if feasible; else fallback** | Modular offline scraper pipeline built under [`scraper/`](scraper/) (Reddit, YouTube, Mastodon/Bluesky, public Telegram, BOOM, Alt News, Vishvas News) with `robots.txt` checks, `>= 1.5s` delay, salted PII hashing, MinHash deduplication, and annotation CSV export. Closed-platform ToS limits live social crawling, so shipped models fall back to audited public benchmarks (`X-Fact`, `FactDrill`, `CASIA v2.0`). |
| 7 | **Explainability (SHAP / Grad-CAM / local reasons)** | Fast word-removal token attribution (`text_shap.py`, benchmarked against `SHAP` library and `LIME`), ViT `Grad-CAM` / Error Level Analysis heatmap overlay (`gradcam.py`, `HeatmapOverlay.tsx`), side-by-side archival `ImageCompare.tsx`, and localized bullets in `en, mr, hi, ta, bn`. |

---

## System Architecture

```mermaid
flowchart LR
    Ext["Chrome Extension (MV3)<br/>Popup + Content Extractors<br/>(en, mr, hi, ta, bn)"] -->|"POST /v1/verify<br/>multipart: text, image, meta"| API["FastAPI Lifespan App<br/>(apps/api/main.py)"]

    subgraph Parallel["Parallel Execution (Threadpool ML + Async HTTP I/O)"]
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
    Fusion --> Explain["Explainability & Link Check<br/>Highlights + Grad-CAM / ELA<br/>+ 5-Lang Reasons + SSRF URL Check"]
    Explain -->|"JSON VerifyResponse<br/>(0–100 score, band, sources)"| Ext
    API --> DB[("SQLite / PostgreSQL 16<br/>Salted Hashes + Feedback Queue")]
```

---

## Complete Technology Stack

| Layer | Technologies & Versions |
|---|---|
| **Backend API** | Python `3.11`, FastAPI `0.115.6`, Uvicorn `0.34.0`, Pydantic v2 `2.10.4`, `httpx` `0.28.1` |
| **NLP & Transformers** | PyTorch `2.5.1`, Transformers `4.48.3`, `xlm-roberta-base`, `bert-base-multilingual-cased`, `google/muril-base-cased`, TF-IDF |
| **Vision & Cross-Modal** | `torchvision` `0.20.1`, `google/vit-base-patch16-224`, `sentence-transformers` `3.4.1` (`clip-ViT-B-32-multilingual-v1` + `clip-ViT-B-32`), Pillow `11.1.0`, ELA, EXIF, dHash |
| **Retrieval & Vector Search** | `multilingual-e5-base`, `faiss-cpu` `1.16.1`, NumPy `2.2.3` |
| **Explainability** | `grad-cam` `1.5.7`, `shap` `0.51.0`, LIME/word-removal evaluators, 5-language reason templates |
| **Multimodal LLM (Flagged)** | Gemini REST API (`gemini-3.1-flash-lite`, fallback `gemini-3-flash-preview` / `gemini-2.5-flash`) behind `USE_MM_LLM` |
| **Database & Caching** | SQLite / PostgreSQL 16 (`psycopg[binary]` `3.2.13`), SQLAlchemy `2.0.36`, Alembic `1.14.0`, 24 h LRU cache |
| **Chrome Extension (MV3)** | React `18.3.1`, TypeScript `5.7.3` (`strict: true`), Vite `6.0.11`, Tailwind CSS `3.4.17`, `i18next` `24.2.1`, `lucide-react` `0.474.0`, `@fontsource/*` (`Inter`, `Source Serif 4`, `JetBrains Mono`, `Noto Sans Devanagari/Tamil/Bengali`) |
| **MLOps & QA** | Weights & Biases `0.19.6`, `pytest`, `vitest` `3.0.4`, `ruff`, `black`, `mypy`, `eslint`, Docker, GitHub Actions |

---

## Team Implementation Breakdown (4 Equal Parts)

| Team Member | Owned Components | Summary of Implementation |
|---|---|---|
| **Pratham (Team Leader)** | Architecture, Backend Orchestration, Fusion Rules, Datasets & QA | Designed the FastAPI lifespan loader (`apps/api/main.py`) and hybrid threadpool + async verification router (`apps/api/routers/verify.py`), rule-based verdict combiner with live news/MM-LLM corroboration (`apps/api/fusion/early.py`), strict Evidence Gate (`uncertain_score_cap: 59`), salted hash privacy persistence, empirical dataset contamination audit (`docs/datasets.md`), and CI test/type gates (`207` Python + `9` extension tests). |
| **Pranav** | Multilingual NLP, Text XAI & 5-Language Localization | Implemented Unicode NFC + script/lexical language ID (`apps/api/core/lang.py`), sentence-level claim extraction (`claim_extract.py`), balanced X-Fact training & `XLM-R` / `MuRIL` / `TF-IDF` comparison (`ml/text/`), fast word-removal vs. `SHAP`/`LIME` faithfulness benchmarks (`apps/api/explain/text_shap.py`, `ml/explain/compare_xlmr.py`), and 5-language templates/i18n (`reasons.py`, `apps/extension/src/i18n/{en,mr,hi,ta,bn}.json`). |
| **Hunain** | Computer Vision Forensics, CLIP Consistency, Stale Images & MM-LLM | Built `ImageBranch` (`google/vit-base-patch16-224` fine-tuned on CASIA v2.0, ELA residuals, EXIF extraction before stripping, 64-bit dHash), ViT `Grad-CAM` + ELA saliency overlays (`apps/api/explain/gradcam.py`), multilingual CLIP consistency (`en, hi, mr` AUC `0.852`), `158`-image FactDrill pHash stale-image check (`reverse_image.py`), and the URL-stripped, image-compacted Gemini verifier (`apps/api/llm/mm_verifier.py`). |
| **Pushkar** | Cross-Referencing Engine, Social Scraper, Chrome MV3 UI & Feedback | Built the `22,371`-doc `multilingual-e5-base` FAISS retriever (`retrieval/factdrill.py`), concurrent live lookups (Google Fact Check API, key-less Bing News RSS, allowlisted RSS, NewsAPI) with SSRF-safe domain allowlist checking (`link_check.py`), offline ethical scraper (`scraper/` for Reddit, YouTube, Mastodon, Telegram, BOOM/Alt News/Vishvas), React/TS Chrome MV3 extension (`apps/extension/`), and user feedback + Bearer-protected admin moderation (`routers/feedback.py`, `admin.py`). |

---

## Quickstart

### 1. Backend (FastAPI)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn apps.api.main:app --reload --port 8000
```

> Put your own API keys (`GOOGLE_FACTCHECK_API_KEY`, optional `NEWS_API_KEY`, optional `GEMINI_API_KEY`, `USE_MM_LLM`, `ADMIN_TOKEN`) inside `.env` (git-ignored, never committed).

### 2. Chrome Extension (MV3)

```bash
cd apps/extension
npm ci
npm run build
```

Load `apps/extension/dist` as an unpacked extension in `chrome://extensions`.

---

## Models, Retrieval Index & Evaluations

The API boots cleanly even without local weights (falling back to lightweight stubs and an empty local index). To run full local models and evidence retrieval:

```bash
pip install -r requirements-ml.txt   # for GPU, install the CUDA build of torch 2.5.1 first
```

Place base pretrained models in `models/pretrained/` (`xlm-roberta-base`, `multilingual-e5-base`, `vit-base-patch16-224`, `clip-ViT-B-32-multilingual-v1`, `clip-ViT-B-32`) and raw datasets in `data/raw/` (`xfact/`, `factdrill/`, `casia_v2/`) — see [docs/artifacts.md](docs/artifacts.md).

```bash
# 1. Prepare & train multilingual writing-style classifier
python -m ml.text.prepare --xfact
python -m ml.text.train --config ml/text/configs/style_xlmr.yaml
python -m ml.text.compare

# 2. Build 22,371-doc FactDrill evidence index & evaluate
python -m retrieval.factdrill
python -m ml.text.eval_evidence --retrieval
python -m ml.text.eval_evidence --stance

# 3. Train image forensics ViT & build FactDrill pHash + CLIP evaluation
python -m ml.image.prepare_casia
python -m ml.image.train_casia
python -m ml.image.gradcam_pointing
python -m ml.consistency.factdrill_pairs
python -m retrieval.image_index

# 4. Benchmark SHAP / LIME / word-removal explanations
python -m ml.explain.compare_xlmr

# 5. Offline social & fact-check scraper (exports cleaned annotation CSV)
python -m scraper.cli --sites boom altnews vishvas --max-items 25
```

Tested demo posts and verification walkthrough steps are documented in [docs/operations/demo.md](docs/operations/demo.md) and demonstrated live in [docs/demo/pramaan_explainer.mp4](docs/demo/pramaan_explainer.mp4).

---

## What Is Measured, and What Is Not

| Part | Measured | Meaning |
|---|---|---|
| Evidence search | Whole claim text: Recall@5 `0.837`, Recall@1 `0.607`. First sentence only: Recall@5 `0.525`, Recall@1 `0.343` ([results](docs/results/retrieval_factdrill.json)) | Measured on 2,000 sampled FactDrill claims (`22,371` docs). Whole-claim recall clears the `0.70` PRD bar; single-sentence queries clear cut-off `0.8467` less often. |
| Agreement model (NLI) | **Gate failed** ([results](docs/results/stance_eval.json)) | Stored local FactDrill matches are displayed as `"related"` context; rated Google Fact Check items and corroborated news/MM-LLM checks carry stance. |
| Writing-style model | **Weak**: XLM-R mean per-language macro-F1 `0.584`, TF-IDF `0.563`, MuRIL `0.334` ([comparison](docs/results/text_style_comparison.md)) | Shown experimentally via highlighted tokens; receives `0` weight in the verdict score so writing style does not trigger false alarms on true news. |
| Marathi / Indic recall | Zero-shot `test_xfact` misleading recall: `hi 0.631`, `mr 0.575`, `bn 0.711` | `test_xfact` has only 1 credible row, so balanced Indic precision/false alarms await an audited social gold set. |
| Final 0–100 score | Rule-based combiner + Evidence Gate (`apps/api/fusion/early.py`) | Learned fusion (`ml/fusion/`) was tested on synthetic data only and is not used at runtime. |
| Image tampering (ViT) | Accuracy `0.781`, macro-F1 `0.753` on held-out CASIA v2 (`1,108` images; ELA baseline `0.781 / 0.753`) ([results](docs/results/image_casia.md)) | At `0.60` alert cut-off, catches `49.9%` of tampered images with `11.0%` false alarms. Grad-CAM peak lands inside masks at chance rate (`8.0%` vs ELA `11.0%`) ([results](docs/results/gradcam_casia.md)). |
| Image–caption match (CLIP) | ROC-AUC `0.852` (`95% CI 0.79–0.91`) across enabled `en, hi, mr` (`en 0.963`, `hi 0.826`, `mr 0.758`, `ta 0.386`) ([results](docs/results/clip_factdrill.md)) | Enabled strictly for `en, hi, mr` (`config/thresholds.yaml`, cut-off `0.2127`). Catches `63.5%` of mismatched FactDrill pairs at `9.5%` false alarms. |
| Text explanations | Deletion drop `0.101` (word removal, `112 ms`) vs LIME `0.109` (`438 ms`) vs SHAP `0.099` (`2,917 ms`) ([results](docs/results/explain_xlmr.md)) | Word removal achieves comparable faithfulness to SHAP at 4–26× faster runtime; user study (`n >= 15`) remains future work. |
| Live end-to-end demo | True news (`88 Credible`), viral hoax (`18 Misleading`), reused 2019 Marathi photo (`28 Likely misleading`), feedback & admin approval (`200 OK`) | Executed live with Google Fact Check, Bing News RSS, FactDrill FAISS/pHash, and Gemini enabled; details in [`COMPLETE_IMPLEMENTATION_DOC.md`](docs/COMPLETE_IMPLEMENTATION_DOC.md). |
