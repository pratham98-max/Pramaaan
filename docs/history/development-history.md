---
title: Development history
type: history
created: 2026-12-16
updated: 2026-12-16
sources:
  - ext: https://github.com/pratham98-max/Pramaan/pull/9
  - raw: ../log.md
verified_at: a5f3a3d
---

# Development history

CDAC industry project 24, "Multimodal AI Framework for Regional Language Misinformation
Detection". Product scope: `PRD.md`; the design: `ARCHITECTURE.md`; the work log: `docs/log.md`.

## Before PR #9 (21 commits on `main`)

Phases 0 to 9 of `docs/IMPLEMENTATION_PLAN.md`, one commit each: monorepo and stubs, dataset docs
and the offline scraper, the text, image and consistency branches, fusion, retrieval and the
evidence engine, explainability, the API pipeline, the extension UI, and the evaluation suite
with a first report. PRs #2 to #8 then added live RSS and NewsAPI sources, Gemini claim analysis,
page auto-extraction in the extension, and stance and threshold tuning. Models were not trained,
so every published number was a smoke run on 8 to 12 rows.

## PR #9, `fix/verdict-bugs` (2026-12-14 to 2026-12-16)

1. **Verdict bugs.** Word-overlap stance made a death hoax look credible; replaced by the rating
   rule ([[adr-0001-rating-only-verdict]]). Docker build and demo sources fixed.
2. **Text model.** Leakage-controlled splits; MuRIL on Zenodo stopped when a TF-IDF baseline
   showed the genre leak; XLM-R on X-Fact trained and given weight 0
   ([[adr-0005-style-model-weight-zero]]). Design and plan:
   `docs/superpowers/specs/2026-12-14-models-and-evidence-design.md`.
3. **Evidence.** FactDrill indexed with e5 and searched with the full post
   ([[adr-0009-factdrill-evidence-corpus]]); the NLI stance model failed its gate.
4. **Images and captions.** ViT trained on CASIA v2 ([[adr-0006-vit-flag-threshold]]), Grad-CAM
   pointing test ([[adr-0008-gradcam-not-localisation]]), CLIP test set from FactDrill
   ([[adr-0007-clip-languages]]), reused-image index.
5. **Live lookup.** Google Fact Check fallback searches, six fact-checkers added to the
   allowlist, 403 accepted for rated hits ([[adr-0004-accept-403-for-used-ratings]]).
6. **Review rounds.** An independent review, then several CodeRabbit rounds: unrated clamp
   ([[adr-0002-unrated-score-clamp]]), rating overlap ([[adr-0003-rating-word-overlap]]),
   two-way denial check, majority-script language, image-index hardening, streamed downloads,
   honest heatmap wording, and the accepted index-rebuild risk
   ([[adr-0010-non-atomic-index-rebuild]]).
7. **Docs.** This wiki was started in grow mode, then completed.

## Lessons

- Run a trivial baseline on any new dataset before training: it exposed the Zenodo leak in
  minutes.
- Measure what the app does, not the model's default: the ViT row at 0.60 and the en/hi/mr CLIP
  row exist because the first reports described a different system.
- Live results move: Google's index changed several demo scores between runs, so the demo page
  gives ranges and the scripts record the date.

Still open: a native-speaker check of the hi/mr/ta/bn strings, a user study, a claim-matching
model, and a real gold set.
