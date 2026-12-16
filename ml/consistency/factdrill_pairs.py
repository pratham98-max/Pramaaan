"""A small Indian-language image-caption test set from FactDrill, and the mCLIP check on it.

Each fact-check has the image from the post it checked and a headline in its language. That
image with its own headline is a matched pair; with the headline of another fact-check in the
same language it is a mismatched pair. This measures whether mCLIP can tell a caption about
the image from an unrelated one. It is easier than real out-of-context posts (where the caption
is about a similar event), so it is an upper bound for that case.

The threshold (at most 10% of matched pairs flagged) is set on one half of the images and
reported on the other half.

Run: python -m ml.consistency.factdrill_pairs   (downloads ~200 public images, 1 request a second)
     python -m ml.consistency.factdrill_pairs --eval-only   (re-scores the saved pairs)
Writes data/raw/clip_eval/ and docs/results/clip_factdrill.{json,md}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FACTDRILL = Path("data/raw/factdrill")
OUT = Path("data/raw/clip_eval")
WANTED = ("hi", "mr", "ta", "bn", "en")
PER_LANG = 40
TEXT_MODEL = "models/pretrained/clip-ViT-B-32-multilingual-v1"
IMAGE_MODEL = "models/pretrained/clip-ViT-B-32"
# The languages the app checks (config/thresholds.yaml, consistency.languages); they were chosen
# from this test's per-language results, so their row below is optimistic.
CHECKED = ("en", "hi", "mr")
_URL = re.compile(r"https?://[^'\"\s,\]]+")


@dataclass(frozen=True)
class Item:
    """One fact-check: its headline and the image of the post it checked."""

    id: str
    lang: str
    caption: str
    image_url: str


def image_url(row: dict[str, str]) -> str | None:
    """The checked post's image: `top_image`, else the first of `image_links`."""
    for key in ("top_image", "image_links"):
        match = _URL.search(row.get(key, ""))
        if match:
            return match.group(0)
    return None


def make_pairs(items: list[Item], images: dict[str, str], seed: int = 42) -> list[dict[str, Any]]:
    """Per downloaded item: its image with its own headline (label 0) and with another (1)."""
    rng = random.Random(seed)
    by_lang: dict[str, list[Item]] = {}
    for item in items:
        if item.id in images:
            by_lang.setdefault(item.lang, []).append(item)
    pairs: list[dict[str, Any]] = []
    for lang, group in sorted(by_lang.items()):
        for item in group:
            others = [o for o in group if o.caption != item.caption]
            if not others:
                continue
            for label, caption in ((0, item.caption), (1, rng.choice(others).caption)):
                pairs.append(
                    {
                        "id": item.id,
                        "lang": lang,
                        "text": caption,
                        "label": label,
                        "image_path": images[item.id],
                    }
                )
    return pairs


def read_items(directory: Path = FACTDRILL) -> list[Item]:
    """Headline + image for every FactDrill row in the wanted languages."""
    import openpyxl

    from retrieval.factdrill import LANGS

    items, seen = [], set()
    for path in sorted(directory.glob("*.xlsx")):
        lang = next((LANGS[w] for w in path.stem.split("_") if w in LANGS), "en")
        if lang not in WANTED:
            continue
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        rows = book.active.iter_rows(values_only=True)
        header = [str(h) for h in next(rows, ())]
        for values in rows:
            row = {k: str(v).strip() for k, v in zip(header, values, strict=False) if v}
            url, title = image_url(row), " ".join(row.get("title", "").split())
            if url and title and url not in seen:
                seen.add(url)
                items.append(Item(hashlib.sha256(url.encode()).hexdigest()[:12], lang, title, url))
        book.close()
    return items


def _evaluate(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    from PIL import Image

    from ml.consistency.clip_score import MClipScorer, SentenceTransformerMClipBackend

    scorer = MClipScorer(SentenceTransformerMClipBackend(TEXT_MODEL, IMAGE_MODEL))
    images = [Image.open(p["image_path"]).convert("RGB") for p in pairs]
    return evaluate_similarities(pairs, scorer.score_batch([p["text"] for p in pairs], images))


def _tenth_percentile(values: list[float], what: str) -> float:
    if not values:
        raise SystemExit(f"No matched pairs to calibrate {what}: download more images")
    ordered = sorted(values)
    return ordered[int(0.10 * len(ordered))]


def evaluate_similarities(pairs: list[dict[str, Any]], sims: list[float]) -> dict[str, Any]:
    """Threshold from the calibration half; metrics on the report half, overall and per language.

    A group with no pairs or only one kind of pair has no ROC-AUC (None) rather than failing.
    """
    from ml.consistency.cosmos_eval import evaluate_consistency_scores

    calib = [i for i, p in enumerate(pairs) if int(p["id"], 16) % 2 == 0]
    report = [i for i, p in enumerate(pairs) if int(p["id"], 16) % 2 == 1]
    labels = [p["label"] for p in pairs]
    # The threshold flags at most 10% of correctly captioned images in the calibration half: a
    # warning on most real posts would be useless. (Best-F1 flagged 70% of matched pairs here.)
    threshold = _tenth_percentile([sims[i] for i in calib if labels[i] == 0], "the threshold")

    def scores(idx: list[int]) -> dict[str, Any]:
        pos = sum(labels[i] == 1 for i in idx)
        if pos in (0, len(idx)):
            return {
                "pairs": len(idx),
                "roc_auc": None,
                "roc_auc_95ci": [None, None],
                "mismatch_recall_at_threshold": None,
                "matched_flagged_at_threshold": None,
            }
        out = evaluate_consistency_scores([sims[i] for i in idx], [labels[i] for i in idx])
        low, high = _auc_interval([sims[i] for i in idx], [labels[i] for i in idx])
        flagged = [sims[i] < threshold for i in idx]
        tp = sum(f and labels[i] == 1 for f, i in zip(flagged, idx, strict=True))
        fp = sum(f and labels[i] == 0 for f, i in zip(flagged, idx, strict=True))
        return {
            "pairs": len(idx),
            "roc_auc": out["roc_auc"],
            "roc_auc_95ci": [low, high],
            "mismatch_recall_at_threshold": round(tp / max(1, pos), 4),
            "matched_flagged_at_threshold": round(fp / max(1, len(idx) - pos), 4),
        }

    langs = sorted({pairs[i]["lang"] for i in report})
    checked = [sims[i] for i in calib if labels[i] == 0 and pairs[i]["lang"] in CHECKED]
    return {
        "threshold_from_calibration_half": round(float(threshold), 4),
        "threshold_if_calibrated_on_checked_languages": round(
            float(_tenth_percentile(checked, "the checked languages")), 4
        ),
        "report_half": scores(report),
        "report_half_checked_languages": scores([i for i in report if pairs[i]["lang"] in CHECKED]),
        "report_half_by_language": {
            lang: scores([i for i in report if pairs[i]["lang"] == lang]) for lang in langs
        },
    }


def _auc_interval(sims: list[float], labels: list[int], rounds: int = 1000) -> tuple[float, float]:
    """95% bootstrap interval of ROC-AUC (low similarity = mismatch), resampling pairs."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    x, y = -np.asarray(sims), np.asarray(labels)
    aucs = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            aucs.append(roc_auc_score(y[idx], x[idx]))
    return round(float(np.percentile(aucs, 2.5)), 3), round(float(np.percentile(aucs, 97.5)), 3)


def render(results: dict[str, Any]) -> str:
    """The Markdown table for docs/results/clip_factdrill.md."""
    lines = [
        "# Image-caption match (multilingual CLIP) on FactDrill images",
        "",
        "Each fact-check's image with its own headline (matched) or another headline in the same",
        "language (mismatched). The threshold flags at most 10% of matched pairs in one half of",
        f"the images ({results['threshold_from_calibration_half']}); results use the other half.",
        "Easier than real out-of-context posts, where the caption is about a similar event.",
        "Rebuild: `python -m ml.consistency.factdrill_pairs`.",
        "",
        f"The app checks only {', '.join(CHECKED)}, chosen from this table, so their row is",
        "optimistic. Calibrated on those languages alone the threshold would be "
        f"{results['threshold_if_calibrated_on_checked_languages']}. The app scores a whole post,",
        "not a fact-checker's headline. Intervals: 95% bootstrap over pairs.",
        "",
        "| Language | Pairs | ROC-AUC (95% CI) | Mismatches caught "
        "| Matched pairs wrongly flagged |",
        "|---|---|---|---|---|",
    ]
    rows = {
        "all": results["report_half"],
        "+".join(CHECKED) + " (checked by the app)": results["report_half_checked_languages"],
        **results["report_half_by_language"],
    }
    for lang, m in rows.items():
        if m["roc_auc"] is None:
            lines.append(f"| {lang} | {m['pairs']} | n/a | n/a | n/a |")
            continue
        low, high = m["roc_auc_95ci"]
        lines.append(
            f"| {lang} | {m['pairs']} | {m['roc_auc']:.3f} ({low:.2f}-{high:.2f}) | "
            f"{m['mismatch_recall_at_threshold']:.3f} | {m['matched_flagged_at_threshold']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Download the sample images, build pairs, evaluate, write results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-only", action="store_true", help="re-score the saved pairs")
    if parser.parse_args().eval_only:
        lines = (OUT / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
        old = json.loads(Path("docs/results/clip_factdrill.json").read_text(encoding="utf-8"))
        counts = {k: old[k] for k in ("images_downloaded", "images_tried")}
        _write({**counts, **_evaluate([json.loads(line) for line in lines if line.strip()])})
        return
    from scraper.pipeline.image_fetch import download_and_hash_image

    rng = random.Random(42)
    items = read_items()
    chosen: list[Item] = []
    images: dict[str, str] = {}
    for lang in WANTED:  # old links are often dead: try up to 3x as many, keep PER_LANG
        group = [i for i in items if i.lang == lang]
        got = 0
        for item in rng.sample(group, min(3 * PER_LANG, len(group))):
            if got == PER_LANG:
                break
            chosen.append(item)
            dest = OUT / "images" / f"{item.id}.png"
            cached = dest.exists()
            try:
                ok = cached or bool(download_and_hash_image(item.image_url, dest))
            except Exception:  # a dead host or a bad image: try the next one
                ok = False
            if ok:
                images[item.id] = str(dest)
                got += 1
            if not cached:
                time.sleep(1.0)
    pairs = make_pairs(chosen, images)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8"
    )
    _write({"images_downloaded": len(images), "images_tried": len(chosen), **_evaluate(pairs)})


def _write(results: dict[str, Any]) -> None:
    Path("docs/results/clip_factdrill.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    Path("docs/results/clip_factdrill.md").write_text(render(results), encoding="utf-8")
    print(render(results))


if __name__ == "__main__":
    main()
