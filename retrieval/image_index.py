"""Build the local index of fact-checked images used by the "old image reused" check.

For each FactDrill image already downloaded by `python -m ml.consistency.factdrill_pairs`, store
its 64-bit dHash with the fact-check's link and publish date. A post whose image matches one of
these, and whose claimed date is more than `stale_days` later, is flagged STALE_IMAGE.

Run: python -m retrieval.image_index   -> retrieval/index/image_hashes.jsonl
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ml.consistency.factdrill_pairs import image_url
from ml.image.ela import compute_dhash
from retrieval.factdrill import DATE

FACTDRILL = Path("data/raw/factdrill")
IMAGES = Path("data/raw/clip_eval/images")
OUT = Path("retrieval/index/image_hashes.jsonl")


def index_entry(row: dict[str, str], image_dir: Path) -> dict[str, str] | None:
    """One index entry for a FactDrill row whose image was downloaded, else None.

    Skipped: no downloaded image, no publish date, or a blank image (a flat image hashes to all
    zeros and would match every other flat image; ERROR_ANALYSIS EA-01).
    """
    url = image_url(row)
    link = row.get("article_link") or row.get("link", "")
    date = DATE.search(row.get("publish_date", ""))
    if not (url and link.startswith("http") and date):
        return None
    path = image_dir / f"{hashlib.sha256(url.encode()).hexdigest()[:12]}.png"
    if not path.exists():
        return None
    dhash = compute_dhash(path.read_bytes())
    if set(dhash) == {"0"}:
        return None
    return {
        "dhash": dhash,
        "url": link,
        "source": row.get("website", "FactDrill"),
        "first_seen_date": "-".join(date.groups()[::-1]),
    }


def main() -> None:
    """Write retrieval/index/image_hashes.jsonl from the downloaded FactDrill images."""
    import openpyxl

    entries: list[dict[str, str]] = []
    for path in sorted(FACTDRILL.glob("*.xlsx")):
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        rows = book.active.iter_rows(values_only=True)
        header = [str(h) for h in next(rows, ())]
        for values in rows:
            row = {k: str(v).strip() for k, v in zip(header, values, strict=False) if v}
            if entry := index_entry(row, IMAGES):
                entries.append(entry)
        book.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    print(f"Indexed {len(entries)} fact-checked images in {OUT}")


if __name__ == "__main__":
    main()
