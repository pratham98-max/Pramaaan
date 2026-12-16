---
title: Scraper (offline dataset builder, never run live)
type: subsystem
created: 2026-12-16
updated: 2026-12-16
sources:
  - code: scraper/cli.py
  - code: scraper/schema.py
  - code: scraper/sources/factcheck_sites.py
  - code: scraper/sources/reddit.py
  - code: scraper/sources/youtube.py
  - code: scraper/sources/telegram.py
  - code: scraper/sources/mastodon_bluesky.py
  - code: scraper/pipeline/dedupe.py
  - code: scraper/pipeline/lang_filter.py
  - code: scraper/pipeline/pii_hash.py
  - code: scraper/pipeline/annotate_export.py
  - code: scraper/pipeline/image_fetch.py
verified_at: a5f3a3d
---

# Scraper (offline dataset builder, never run live)

Meant to build a Pramaan gold set of regional posts. **It was never run against live sites**, so
no gold set exists (EA-10 in `docs/report/ERROR_ANALYSIS.md`; `docs/datasets.md` section 8); its code is covered by unit tests
on saved HTML and JSON. Legal and ethics notes: `scraper/README.md`.

Pipeline (`scraper/cli.py`): crawl, then `lang_filter` (mr, hi, ta, bn, en), MinHash `dedupe`,
`pii_hash` (scrub PII, salted author hash), and `annotate_export` (annotation CSV, Cohen's kappa,
gold JSONL).

- **Fact-check sites** (`scraper/sources/factcheck_sites.py`): BOOM, Alt News and Vishvas News
  listing parsers, a robots.txt guard and a per-site rate limiter.
- **Public APIs**: Reddit, YouTube Data API v3 (`YOUTUBE_API_KEY`), public Telegram previews,
  Mastodon and Bluesky.
- **Images** (`scraper/pipeline/image_fetch.py`): SSRF-checked download that streams and stops
  past `MAX_IMAGE_BYTES`, then dHash.

> ⚠️ Keep the robots.txt check and the rate limiter on every new source: public content only,
> respect robots.txt, hash author ids, never private groups or logged-in content (`PRD.md` PS2,
> `AGENTS.md` scraper rules).

> ⚠️ Never commit scraped data: `data/raw`, `data/interim` and `data/gold` are gitignored on
> purpose (`AGENTS.md`).
