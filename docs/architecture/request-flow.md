---
title: Request flow (one verification)
type: architecture
created: 2026-12-16
updated: 2026-12-16
sources:
  - code: apps/api/main.py
  - code: apps/api/routers/verify.py
  - code: apps/api/branches/base.py
  - code: apps/api/branches/metadata.py
  - code: apps/api/evidence/claim_extract.py
  - code: apps/api/explain/reasons.py
  - code: apps/api/llm/mm_verifier.py
verified_at: a5f3a3d
---

# Request flow (one verification)

The design diagram is in `ARCHITECTURE.md`; its status table says where the running system
differs. This page follows one `POST /v1/verify` through the code. Fields: [[api]].

## Startup

`lifespan` (`apps/api/main.py:64`) loads everything once: the database, the text, image,
consistency and metadata branches, the lexical stance classifier, the FactDrill retriever, the
local image-hash index, two 24-hour LRU caches (256 entries each) and a per-IP rate limiter
(60 requests a minute).

> ⚠️ `/health` reports `models_loaded: true` as soon as startup finishes
> (`apps/api/main.py:95`), whether or not a model folder was found: every branch falls back
> silently (TF-IDF for text, ELA for images, "unavailable" for CLIP). Check the startup log and
> the `model_versions` field of a response, not `/health`, to know what is loaded.

## One request (`apps/api/routers/verify.py:295`)

1. **Validate.** Text normalised to NFC; empty or over `max_text_chars` (5000) is rejected. An
   image must be JPEG, PNG or WebP and at most 5 MB; an `image_url` is fetched with the SSRF guard
   (`_fetch_image_from_url`, `apps/api/routers/verify.py:247`).
2. **Language and cache.** `detect_language` picks the script with the most letters
   ([[verdict-and-evidence]]). The cache key is the salted post hash, image dHash, reason language
   and claimed date.
3. **Claims.** `extract_claims` ranks sentences without an LLM and keeps up to three
   (`apps/api/evidence/claim_extract.py:46`). `claims[0]` is the Google search query.
4. **In parallel** (`asyncio.gather`): text branch ([[text-branch]]), image branch
   ([[image-branch]]), caption check ([[consistency-branch]]), metadata branch, evidence
   ([[evidence-index]] plus Google and news), and the reverse-image lookup. A branch that raises
   becomes "unavailable" instead of failing the request.
5. **Stale image.** Earlier matches of the image are compared with the claimed date.
6. **Optional MM-LLM** when `USE_MM_LLM` is on: Gemini sees only the retrieved evidence, its URLs
   are stripped and only retrieved doc ids are allowed (`apps/api/llm/mm_verifier.py`).
7. **Fusion and band.** Rule-based, [[verdict-and-evidence]] and
   [[adr-0001-rating-only-verdict]].
8. **Explain.** Word-removal attribution on the text model, the heatmap, and up to five reasons
   rendered in the user's language from templates (`apps/api/explain/reasons.py:158`).
9. **Persist.** Only the salted hash and the verdict summary are stored ([[storage-and-security]]),
   then the response is cached.

The **metadata branch** scores a given `source_url`: 0.85 on an allowlisted domain, 0.35 for a
link shortener, 0.55 otherwise (`apps/api/branches/metadata.py:25`).

> ⚠️ A repeated post returns the cached response for 24 hours (`apps/api/routers/verify.py:513`),
> including its old Google results. To re-test a post after a code or index change, restart the
> API or change the post.
