"""Compare text explanations on the trained XLM-R style model: SHAP library, LIME, word removal.

The API highlights words with word removal (`apps/api/explain/text_shap.py`, fast). This script
measures, on X-Fact test claims, how faithful each method is (deletion drop and insertion gain:
removing the top words should lower the predicted class; keeping only them should raise it) and
how long it takes. All three use the same model and prediction function.

Run: python -m ml.explain.compare_xlmr   (GPU recommended; needs models/style_xlmr and shap)
Writes docs/results/explain_xlmr.{json,md}.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from apps.api.explain.text_lime import explain_text_lime
from apps.api.explain.text_shap import (
    explain_text_shap,
    explain_with_partition_shap,
    tokenize_with_spans,
)
from apps.api.schemas.verify import TokenHighlight
from ml.explain.eval_explanations import evaluate_deletion_insertion

MODEL = Path("models/style_xlmr")
TEST = Path("data/interim/text_xfact/test.jsonl")
PER_LANG = 5


def sample_texts(path: Path, per_lang: int = PER_LANG, seed: int = 42) -> list[str]:
    """Up to `per_lang` test claims per language, chosen with a fixed seed."""
    by_lang: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        by_lang.setdefault(row["lang"], []).append(row["text"])
    rng = random.Random(seed)
    return [
        t
        for lang in sorted(by_lang)
        for t in rng.sample(by_lang[lang], min(per_lang, len(by_lang[lang])))
    ]


def to_words(text: str, pieces: list[TokenHighlight], top_k: int = 8) -> list[TokenHighlight]:
    """Sum sub-word attributions onto the whitespace words they overlap.

    SHAP scores the tokenizer's pieces; the faithfulness check removes whole words, matched by
    position. Without this, SHAP highlights rarely match a word and look unfaithful.
    """
    words = []
    for word, start, end in tokenize_with_spans(text):
        weight = sum(p.weight for p in pieces if p.start < end and p.end > start)
        words.append((word, start, end, weight))
    peak = max((abs(w[3]) for w in words), default=0.0) or 1.0
    words.sort(key=lambda w: abs(w[3]), reverse=True)
    return [
        TokenHighlight(token=w, weight=round(x / peak, 4), start=s, end=e)
        for w, s, e, x in words[:top_k]
        if abs(x) > 0
    ]


def compare(
    texts: list[str],
    predict: Callable[[str], float],
    methods: dict[str, Callable[[str], list[TokenHighlight]]],
) -> dict[str, dict[str, float]]:
    """Mean deletion drop, insertion gain and latency per method."""
    out: dict[str, dict[str, float]] = {}
    for name, explain in methods.items():
        drops, gains, times = [], [], []
        for text in texts:
            start = time.perf_counter()
            highlights = explain(text)
            ms = (time.perf_counter() - start) * 1000
            res = evaluate_deletion_insertion(text, predict, highlights, latency_ms=ms)
            drops.append(res.deletion_drop)
            gains.append(res.insertion_gain)
            times.append(ms)
        n = max(1, len(texts))
        out[name] = {
            "texts": float(len(texts)),
            "mean_deletion_drop": round(sum(drops) / n, 4),
            "mean_insertion_gain": round(sum(gains) / n, 4),
            "mean_latency_ms": round(sum(times) / n, 1),
        }
    return out


def render(results: dict[str, Any]) -> str:
    """The Markdown table for docs/results/explain_xlmr.md."""
    lines = [
        "# Text explanations on the XLM-R style model (X-Fact test claims)",
        "",
        f"{results['texts']} claims, {PER_LANG} per language. Higher deletion drop and insertion",
        "gain mean the highlighted words matter more to the model. The app uses word removal.",
        "Rebuild: `python -m ml.explain.compare_xlmr`.",
        "",
        "| Method | Deletion drop | Insertion gain | Time per post (ms) |",
        "|---|---|---|---|",
    ]
    for name, m in results["methods"].items():
        lines.append(
            f"| {name} | {m['mean_deletion_drop']:.4f} | {m['mean_insertion_gain']:.4f} | "
            f"{m['mean_latency_ms']:.0f} |"
        )
    lines += [
        "",
        "The model itself is weak (macro-F1 0.58), so these words show what it reacts to, not why",
        "a claim is true or false.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Load the model once, explain the sample with every method, write the results."""
    import torch
    from transformers import pipeline

    clf = pipeline(
        "text-classification",
        model=str(MODEL),
        tokenizer=str(MODEL),
        top_k=None,
        device=0 if torch.cuda.is_available() else -1,
        truncation=True,
        max_length=128,
    )
    credible_label = clf.model.config.id2label[0]

    def predict(text: str) -> float:
        if not text.strip():
            return 0.5
        scores = clf(text)[0]
        return float(next(s["score"] for s in scores if s["label"] == credible_label))

    texts = sample_texts(TEST)
    methods = {
        "Word removal (used in the app)": lambda t: explain_text_shap(t, predict),
        "LIME": lambda t: explain_text_lime(t, predict),
        "SHAP library (partition, summed per word)": lambda t: to_words(
            t, explain_with_partition_shap(t, clf, top_k=10_000)
        ),
    }
    results = {"texts": len(texts), "methods": compare(texts, predict, methods)}
    Path("docs/results/explain_xlmr.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    Path("docs/results/explain_xlmr.md").write_text(render(results), encoding="utf-8")
    print(render(results))


if __name__ == "__main__":
    main()
