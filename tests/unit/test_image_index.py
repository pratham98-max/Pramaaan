"""Fact-checked image index: entries carry the fact-check link and date; blank images skipped."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

from retrieval.image_index import index_entry

URL = "https://www.boomlive.in/img/flood.jpg"


def _save(folder: Path, url: str, blank: bool) -> None:
    img = Image.new("RGB", (64, 48), (40, 90, 160))
    if not blank:
        for x in range(0, 64, 7):  # columns: dHash compares horizontal neighbours
            ImageDraw.Draw(img).rectangle([x, 0, x + 2, 48], fill=(220, 230, 240))
    buf = BytesIO()
    img.save(buf, "PNG")
    (folder / f"{hashlib.sha256(url.encode()).hexdigest()[:12]}.png").write_bytes(buf.getvalue())


def test_an_entry_has_the_fact_check_link_and_date(tmp_path: Path) -> None:
    _save(tmp_path, URL, blank=False)
    row = {
        "top_image": URL,
        "link": "https://www.boomlive.in/fact-check/old-flood",
        "publish_date": "29-01-2019 13:55:00",
        "website": "boom_english",
    }
    entry = index_entry(row, tmp_path)
    assert entry is not None
    assert entry["url"] == row["link"] and entry["first_seen_date"] == "2019-01-29"
    assert len(entry["dhash"]) == 16


def test_blank_images_and_rows_without_a_date_are_skipped(tmp_path: Path) -> None:
    _save(tmp_path, URL, blank=True)
    row = {"top_image": URL, "link": "https://x.in/a", "publish_date": "29-01-2019"}
    assert index_entry(row, tmp_path) is None
    assert index_entry({"top_image": URL, "link": "https://x.in/a"}, tmp_path) is None
