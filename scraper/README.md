# Pramaan Offline Scraper

> Offline dataset-building tools only. Never imported by `apps/api/`.

## Legal & Ethics Rules
- Scrape public content only; obey `robots.txt` and platform ToS.
- Rate-limit requests (`>= 1.5s` delay) and identify via `PramaanResearchBot/0.1`.
- Hash author IDs (`pii_hash.py`); never store phone numbers, emails, or private/login-walled content.
- Parsers and the cleaning pipeline are unit-tested on saved HTML fixtures. The scraper has **not** been run on live sites and no gold set was built with it (`docs/datasets.md`, section 8).
