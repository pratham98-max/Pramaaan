# Pramaan

**Pramaan** (Hindi/Marathi: *"proof, evidence"*) is a Chrome Extension (MV3) and FastAPI backend that verifies social-media posts across text, image, and metadata in **Marathi, Hindi, Tamil, Bengali, and English**, returning a `0–100` veracity score, plain-language reasons, and validated credible source links.

## Documentation

- [PRD.md](PRD.md) — Product requirements, user flows, metrics, and scope
- [ARCHITECTURE.md](ARCHITECTURE.md) — Monorepo layout, data flow, and tech stack
- [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md) — Visual tokens, typography, components, and accessibility
- [AGENTS.md](AGENTS.md) — Engineering standards, security boundaries, and commands
- [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) — Phased roadmap, with a status table of what is built
- [docs/index.md](docs/index.md) — Project wiki (how verdicts are decided, and what must not change)
- [docs/report/FINAL_REPORT.md](docs/report/FINAL_REPORT.md) and [docs/report/ERROR_ANALYSIS.md](docs/report/ERROR_ANALYSIS.md) — Measured results and failure cases
- [docs/artifacts.md](docs/artifacts.md) — Where models, indexes and datasets live and how to rebuild them

## Quickstart

### Backend (FastAPI)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn apps.api.main:app --reload --port 8000
```

### Extension (Chrome MV3)

```bash
cd apps/extension
npm ci
npm run build
```

Load `apps/extension/dist` as an unpacked extension in `chrome://extensions`.

## Models and evidence

The API runs without any of this: with `models/` or `retrieval/index/` missing it falls back to a
smoke-data text classifier and an empty evidence index.

```bash
pip install -r requirements-ml.txt   # for a GPU, install the CUDA build of torch 2.5.1
```

Put the base models in `models/pretrained/` (`xlm-roberta-base`, `multilingual-e5-base`; also
`muril-base-cased` and `mDeBERTa-v3-base-mnli-xnli` to repeat the comparisons) and the datasets in
`data/raw/` (`xfact/{all_languages,hi,mr,bn}/*.csv`, `factdrill/*.xlsx`). All of these are
git-ignored. FactDrill states no licence: research use only, do not redistribute.

```bash
# 1. Prepare data
python -m ml.text.prepare --xfact
# 2. Train the writing-style model (writes models/style_xlmr and its calibration.json)
python -m ml.text.train --config ml/text/configs/style_xlmr.yaml
# Optional comparison: TF-IDF baseline, MuRIL, then the table
python -m ml.text.train --config ml/text/configs/style_xlmr.yaml --baseline-only
python -m ml.text.train --config ml/text/configs/style_muril.yaml
python -m ml.text.compare
# 3. Build the evidence index and measure it
python -m retrieval.factdrill
python -m ml.text.eval_evidence --retrieval
python -m ml.text.eval_evidence --stance
```

`config/models.yaml` (`text.model_dir`, `retrieval.embedder`) says what the API loads; each
response's `model_versions` says what actually ran.

### What is measured, and what is not

| Part | Measured | Meaning |
|---|---|---|
| Evidence search | Whole claim text: Recall@5 0.837, Recall@1 0.607. First sentence only: Recall@5 0.525, Recall@1 0.343 ([results](docs/results/retrieval_factdrill.json)) | How often a claim's own fact-check is in the top 5 (or first) of 22,371 FactDrill documents, on 2,000 sampled claims in the fact-checker's wording, so optimistic for real posts. 48% of own fact-checks clear the similarity cut-off for a first sentence, against 95% for the whole text. The app shows at most 3 stored fact-checks above that cut-off, and they are often about other stories |
| Agreement model (NLI) | **Gate failed** ([results](docs/results/stance_eval.json)) | It could not reliably tell whether a fact-check refutes a post, so it is not used. Matches are shown as "related" and do not change the verdict |
| Writing-style model | **Weak**: macro-F1 0.58, chance 0.50 ([comparison](docs/results/text_style_comparison.md)) | Calls 33% of real test claims misleading, and is no better overall than TF-IDF. Shown as experimental with its highlighted words; **no effect on score, band or reasons** |
| Marathi target | Not measured on the PRD gold set; on 87 X-Fact claims (all misleading) recall is 0.575, below 0.75 ([comparison](docs/results/text_style_comparison.md)) | False alarms in Marathi are not measured |
| Hindi / other language targets | **Not met or not measurable** | Hindi, Marathi and Bangla X-Fact data has almost no true claims, so no macro-F1 for them |
| Final 0-100 score | **Not measured** | It comes from hand-set rules, not a trained or calibrated model |
| Image checks, fusion | **Not measured on real data** | Files named `*_sample*`, `eval_summary.md` and `text_summary.md` in `docs/results/` are smoke tests on tiny or synthetic samples |

Only a fact-checker's rating (Google Fact Check, or a labelled stored document) can mark a post as
supported or contradicted. News reports and unrated fact-checks are shown as "related" and never
move the verdict, a post whose matching sentence contains a recognised denial word is not given the
checked rumour's rating (some forms are missed; see `docs/report/ERROR_ANALYSIS.md`, EA-14),
and ratings that disagree read "uncertain". **Without a Google Fact Check API key
(`GOOGLE_FACTCHECK_API_KEY`) nearly every post reads "uncertain".** Besides ratings, only two things
lift that: an attached image found to be reused from an earlier date, or the optional MM-LLM
finding the image AI-generated or manipulated. The local tampering check does not.
