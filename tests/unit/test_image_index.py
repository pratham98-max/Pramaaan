"""Fact-checked image index: entries carry the fact-check link and date; blank images skipped."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from apps.api.evidence.reverse_image import LocalPHashBackend, is_low_information
from retrieval.image_index import index_entry, write_index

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


def test_a_nearly_flat_hash_is_low_information() -> None:
    assert is_low_information("0000000000000000")
    assert is_low_information("0000000000000081")  # 2 bits: still within 8 of a flat image
    assert not is_low_information("f0f0f0f0f0f0f0f0")


@pytest.mark.asyncio
async def test_the_matcher_skips_bad_lines_and_flat_images(tmp_path: Path) -> None:
    good = {"dhash": "f0f0f0f0f0f0f0f0", "url": "https://x.in/a", "first_seen_date": "2019-01-01"}
    flat = {**good, "dhash": "0000000000000001", "url": "https://x.in/flat"}
    index = tmp_path / "image_hashes.jsonl"
    index.write_text(json.dumps(good) + "\n" + json.dumps(flat) + "\n" + '{"dhash": "f0', "utf-8")
    backend = LocalPHashBackend(index)  # a cut-off last line must not stop the API starting
    assert [e["url"] for e in backend.entries] == ["https://x.in/a"]
    assert await backend.search(b"", "0000000000000000") == []  # a flat upload matches nothing
    assert len(await backend.search(b"", "f0f0f0f0f0f0f0f0")) == 1


def test_an_empty_build_keeps_the_last_good_index(tmp_path: Path) -> None:
    out = tmp_path / "image_hashes.jsonl"
    out.write_text("old\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        write_index([], out)
    assert out.read_text(encoding="utf-8") == "old\n"
    write_index([{"dhash": "f0f0f0f0f0f0f0f0"}], out)
    assert json.loads(out.read_text(encoding="utf-8"))["dhash"] == "f0f0f0f0f0f0f0f0"
