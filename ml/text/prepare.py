"""Turn the raw text datasets into clean, balanced JSONL splits (``python -m ml.text.prepare``)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from ml.text.dataset import TextRecord

# Fact-check words that give away the Zenodo "fake" class (they are fact-check articles).
CUES = {
    "hi": "वायरल|दावा|दावे|दावों|तथ्य|झूठा|झूठे|झूठी|सच्चाई|फैक्ट|फ़ैक्ट|पड़ताल|फर्जी|फ़र्ज़ी|भ्रामक|झूठ|सच",
    "mr": "व्हायरल|दावा|दाव्या|तथ्य|फॅक्ट|पडताळणी|खोट|खोटे|खोटा|खोटी|खोट्या|बनावट|दिशाभूल|सत्य",
}
# Satire and fact-check signatures that appear only on fake BanFakeNews headlines.
BN_PHRASES = r"[|-]?\s*(?:Bengal Beats|দৈনিক মতিকণ্ঠ)|Fake News(?: Alert)?\s*:?|\*\*\*"
BN_CUES = ["মতিকণ্ঠ", "Beats", "Fake", "ভুয়ো"]

XFACT_LABELS = {
    "false": 1,
    "mostly false": 1,
    "partly true/misleading": 1,
    "true": 0,
    "mostly true": 0,
}

RAW = Path("data/raw")
OUT = Path("data/interim/text")
XFACT_OUT = Path("data/interim/text_xfact")


def _is_cue(token: str, cues: list[str]) -> bool:
    """Whole-token match: short cues must equal the token, longer cues may start it."""
    punct = "".join(c for c in set(token) if unicodedata.category(c)[0] in "PS")
    core = token.strip(punct)
    return any(core == c if len(c) <= 3 else core.startswith(c) for c in cues)


def clean_headline(text: str, lang: str) -> str:
    """Return the first non-empty line without ``[]`` and fact-check words."""
    text = unicodedata.normalize("NFC", text.replace("[]", "").replace("\r", "\n"))
    line = next((part for part in text.split("\n") if part.strip()), "")
    cues = unicodedata.normalize("NFC", CUES[lang]).split("|")
    words = []
    for token in line.split():
        # "का?व्हायरल" is two words; the "?" stays with the first one.
        parts = re.split(r"(?<=\?)", token)
        words.append("".join(part for part in parts if not _is_cue(part, cues)))
    return " ".join(word for word in words if word)


def clean_bangla(text: str) -> str:
    """Remove the source markers from a Bangla headline."""
    text = re.sub(unicodedata.normalize("NFC", BN_PHRASES), " ", unicodedata.normalize("NFC", text))
    cues = [unicodedata.normalize("NFC", c) for c in BN_CUES]
    marker = unicodedata.normalize("NFC", "দেখুন:")  # without the colon it is an ordinary word
    return " ".join(t for t in text.split() if t != marker and not _is_cue(t, cues))


def load_zenodo_indic(zip_path: Path, lang: str) -> list[TextRecord]:
    """Headline-only records from a Zenodo Hindi/Marathi zip; the folder name gives the label."""
    records = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if name.startswith("__MACOSX") or not name.endswith(".txt"):
                continue
            text = clean_headline(archive.read(name).decode("utf-8-sig", errors="replace"), lang)
            if text:
                records.append(TextRecord(text, lang, int("_fake_" in name), "zenodo_indic"))
    return records


def _csv_rows(path: Path) -> Iterator[dict[str, str]]:
    csv.field_size_limit(10**9)  # article bodies exceed the 128 KB default
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def load_banfakenews(csv_path: Path) -> list[TextRecord]:
    """Bangla headlines; the source labels 1 = authentic, 0 = fake."""
    labels = {"1": 0, "0": 1}
    records = []
    for row in _csv_rows(csv_path):
        label = labels.get(row["Label"].strip())
        text = clean_bangla(row["Headline"])
        if text and label is not None:
            records.append(TextRecord(text, "bn", label, "banfakenews"))
    return records


def load_xfact_claims(csv_path: Path, lang: str) -> list[TextRecord]:
    """X-Fact claims with a clear true/false verdict; other verdicts are skipped."""
    records = []
    for row in _csv_rows(csv_path):
        label = XFACT_LABELS.get(row["label"].strip().lower())
        claim = row["claim"].strip()
        if claim and label is not None:
            records.append(TextRecord(claim, lang, label, "xfact"))
    return records


def load_xfact_sites(csv_path: Path) -> list[TextRecord]:
    """X-Fact binary claims of every language; ``source`` records the fact-checking site."""
    records = []
    for row in _csv_rows(csv_path):
        label = XFACT_LABELS.get(row["label"].strip().lower())
        claim = row["claim"].strip()
        if claim and label is not None:
            source = f"xfact:{row['site'].strip()}"
            records.append(TextRecord(claim, row["language"].strip(), label, source))
    return records


def _dedupe(rows: list[tuple[str, TextRecord]]) -> list[tuple[str, TextRecord]]:
    """Keep the first copy of each text; drop texts that carry both labels."""
    unique: dict[str, tuple[str, TextRecord]] = {}
    labels: defaultdict[str, set[int]] = defaultdict(set)
    for part, r in rows:
        text = " ".join(r.text.split())[:5000]  # the loader truncates to this; dedupe what it sees
        bare = "".join(c for c in text.casefold() if unicodedata.category(c)[0] not in "PS")
        key = " ".join(bare.split())
        labels[key].add(r.label)
        unique.setdefault(key, (part, TextRecord(text, r.lang, r.label, r.source)))
    return [row for key, row in unique.items() if len(labels[key]) == 1]


def balance_by_site(
    splits: dict[str, list[TextRecord]], seed: int = 42
) -> dict[str, list[TextRecord]]:
    """Balance labels 1:1 per (language, site) inside each given split.

    Neither the language nor the site then predicts the label. Groups with one label vanish.
    """
    groups: defaultdict[tuple[str, str, str], tuple[list[TextRecord], list[TextRecord]]]
    groups = defaultdict(lambda: ([], []))
    for part, r in _dedupe([(part, r) for part, records in splits.items() for r in records]):
        groups[part, r.lang, r.source][r.label].append(r)

    rng = random.Random(seed)
    out: dict[str, list[TextRecord]] = {part: [] for part in splits}
    for key in sorted(groups):
        size = min(len(g) for g in groups[key])
        for group in groups[key]:
            out[key[0]] += rng.sample(group, size)
    for records in out.values():
        rng.shuffle(records)
    return out


def balance_and_split(
    records: list[TextRecord], seed: int = 42, cap: int = 7500
) -> dict[str, list[TextRecord]]:
    """Deduplicate, balance both labels within each language, split 80/10/10."""
    groups: defaultdict[str, tuple[list[TextRecord], list[TextRecord]]]
    groups = defaultdict(lambda: ([], []))
    for _, r in _dedupe([("", r) for r in records]):
        groups[r.lang][r.label].append(r)

    rng = random.Random(seed)
    out: dict[str, list[TextRecord]] = {"train": [], "val": [], "test": []}
    for lang in sorted(groups):
        size = min(cap, *(len(g) for g in groups[lang]))
        for group in groups[lang]:
            sample = rng.sample(group, size)
            train_end, val_end = size * 8 // 10, size * 9 // 10
            out["train"] += sample[:train_end]
            out["val"] += sample[train_end:val_end]
            out["test"] += sample[val_end:]
    for part in out.values():
        rng.shuffle(part)
    return out


def _zenodo_splits() -> dict[str, list[TextRecord]]:
    pool = load_zenodo_indic(RAW / "zenodo_indic" / "Hindi_F&R_News.zip", "hi")
    pool += load_zenodo_indic(RAW / "zenodo_indic" / "Marathi_F&R_News.zip", "mr")
    pool += load_banfakenews(RAW / "banfakenews2" / "All60Kdataset.csv")
    for path in sorted((RAW / "xfact" / "ta").glob("*.csv")):
        pool += load_xfact_claims(path, "ta")
    return balance_and_split(pool)


def _xfact_splits() -> dict[str, list[TextRecord]]:
    """X-Fact's own all-language train/dev/test splits (the ood/zeroshot files are not used)."""
    folder = RAW / "xfact" / "all_languages"
    names = {"train": "train", "val": "dev", "test": "test"}
    return balance_by_site(
        {
            part: load_xfact_sites(folder / f"{name}-00000-of-00001.csv")
            for part, name in names.items()
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xfact", action="store_true", help="cross-language X-Fact claims")
    xfact = parser.parse_args().xfact
    splits = _xfact_splits() if xfact else _zenodo_splits()
    splits["test_xfact"] = [
        record
        for lang in ("hi", "mr", "bn")
        for path in sorted((RAW / "xfact" / lang).glob("*.csv"))
        for record in load_xfact_claims(path, lang)
    ]

    out = XFACT_OUT if xfact else OUT
    out.mkdir(parents=True, exist_ok=True)
    for name, records in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for r in records:
                handle.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        counts = sorted(Counter((r.lang, r.label) for r in records).items())
        rows = ", ".join(f"{lang}/{label}={n}" for (lang, label), n in counts)
        print(f"{name}: {len(records)} rows ({rows})")


if __name__ == "__main__":
    main()
