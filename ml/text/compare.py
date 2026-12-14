"""Write the style-model comparison from the result JSONs (``python -m ml.text.compare``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.text.dataset import load_pramaan_jsonl
from ml.text.train import TrainConfig, _xfact_support

RESULTS = Path("docs/results")
MODELS = {"TF-IDF + LR": "baseline", "MuRIL": "muril", "XLM-RoBERTa": "xlmr"}
BAR = 0.60  # below this test macro-F1 the model has no say in the verdict


def _f(x: float) -> str:
    return f"{x:.3f}"


def _table(head: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def _false_alarm(payload: dict[str, Any]) -> float:
    """Share of real test claims that the model calls misleading."""
    (real_ok, flagged), _ = payload["metrics_by_lang"]["overall"]["confusion_matrix"]
    return float(flagged / (real_ok + flagged))


def render(results: dict[str, dict[str, Any]]) -> str:
    """Build the Markdown document; the winner is chosen by val mean per-language macro-F1."""
    names = list(results)
    win = max(names, key=lambda n: results[n]["val_mean_lang_f1"])
    w, base = results[win], results["TF-IDF + LR"]
    score = w["test_mean_lang_f1"]
    verdict = f"{win} wins on val ({_f(w['val_mean_lang_f1'])}), test macro-F1 {_f(score)}."
    if score < BAR:
        verdict = (
            f"{win} wins on val ({_f(w['val_mean_lang_f1'])}), but its test macro-F1 is "
            f"{_f(score)}, below the {BAR:.2f} bar. The app shows it as experimental; "
            "it has no effect on the verdict."
        )

    def row(label: str, values: list[str]) -> list[Any]:
        return [label, *values]

    summary = _table(
        ["Metric", *names],
        [
            row(
                "Val mean per-language macro-F1 (selection)",
                [_f(results[n]["val_mean_lang_f1"]) for n in names],
            ),
            row(
                "Test mean per-language macro-F1",
                [_f(results[n]["test_mean_lang_f1"]) for n in names],
            ),
            row(
                "Test overall macro-F1",
                [_f(results[n]["metrics_by_lang"]["overall"]["macro_f1"]) for n in names],
            ),
            row(
                "Test real claims flagged misleading", [_f(_false_alarm(results[n])) for n in names]
            ),
            row("Test ECE (calibrated)", [_f(results[n]["ece_calibrated"]) for n in names]),
            row("Temperature", [_f(results[n]["temperature"]) for n in names]),
            row("Training seconds", [str(results[n]["train_seconds"]) for n in names]),
        ],
    )

    langs = [k for k in w["metrics_by_lang"] if k != "overall"]
    tests = {lang: w["metrics_by_lang"][lang]["support"] for lang in langs}
    fewest = ", ".join(f"{lang} {tests[lang]}" for lang in sorted(langs, key=tests.__getitem__)[:3])
    per_lang = _table(
        ["Lang", "val rows", "test rows"]
        + [f"{n} val" for n in names]
        + [f"{n} test" for n in names],
        [
            [lang, w["val_metrics_by_lang"][lang]["support"], tests[lang]]
            + [_f(results[n]["val_metrics_by_lang"][lang]["macro_f1"]) for n in names]
            + [_f(results[n]["metrics_by_lang"][lang]["macro_f1"]) for n in names]
            for lang in langs
        ],
    )

    support = w["xfact_support"]  # {lang: [credible, misleading]}
    credible = sum(c for c, _ in support.values())
    misleading = sum(m for _, m in support.values())
    xfact = _table(
        ["Lang", "misleading rows", *names],
        [
            [lang, m, *(_f(results[n]["xfact_fake_recall"][lang]) for n in names)]
            for lang, (_, m) in support.items()
        ]
        + [["all", misleading, *(_f(results[n]["xfact_fake_recall"]["overall"]) for n in names)]],
    )

    mine = w["metrics_by_lang"]["overall"]["macro_f1"]
    theirs = base["metrics_by_lang"]["overall"]["macro_f1"]
    against = "is no better than" if mine <= theirs else "is above"
    shas = ", ".join(sorted({results[n]["git_sha"] for n in names}))
    return f"""# Writing-style model comparison (X-Fact cross-language claims)

**{verdict}**

Trained on {w["train_count"]} X-Fact claims in {", ".join(langs)},
balanced 1:1 per (language, site). Val {w["val_count"]} rows, test {w["test_count"]} rows, seed 42.
Chance is 0.50. Temperature is fitted on val.

Rebuild: `python -m ml.text.prepare --xfact`, then `python -m ml.text.train --config
ml/text/configs/style_xlmr.yaml` (and `style_muril.yaml`; add `--baseline-only` for TF-IDF), then
`python -m ml.text.compare`.

{summary}

## Macro-F1 per language

Some languages have very few test rows ({fewest}), so their scores are noise.

{per_lang}

## Misleading recall on Hindi, Marathi and Bangla (X-Fact, never trained on)

Credible claims in these sets: {credible}. So only recall is reported. Read it next to the
"real claims flagged misleading" row above: a model that flags everything would score 1.0 here.

{xfact}

## Notes

- {win}'s overall test macro-F1 ({_f(mine)}) {against} TF-IDF's ({_f(theirs)}).
- Each transformer was run once, at one untuned 3-epoch setting. These numbers do not show what
  tuning would reach.
- MuRIL did not learn: it calls almost every claim credible. It covers Indian languages and English,
  while most training languages are neither; that is a likely cause, not a tested one.
- No model comes near the 0.97 leak-stop line.
- Tamil is the only Indic training language. Hindi's only X-Fact site is all false, and Marathi and
  Bangla have no X-Fact training split.
- The result JSONs record `git_sha` {shas}, which predates `206d5cb`, the commit that added the
  training code for these runs.

## Why the training data changed

The first version trained on Zenodo 11408513 (hi, mr) and BanFakeNews-2.0 (bn) with X-Fact Tamil.
In those sets "real" and "fake" are different genres. A character TF-IDF baseline before cleaning
(random 80/20 split, quoted from the design spec):

| Data | Full text | Headline only |
|---|---|---|
| Zenodo Hindi | 0.992 | 0.942 |
| Zenodo Marathi | 0.978 | 0.808 |
| BanFakeNews-2.0 (content) | 0.827 | 0.748 |

After removing fact-check words, MuRIL still scored 0.967 (hi) and 0.971 (mr) on test, above
the 0.97 stop line for Marathi: real Marathi rows were clickbait headlines, fake rows descriptions
of videos and photos. Those result files are replaced by the X-Fact runs; they remain in git at
commit `aa51c1c`. Their scores measured genre and must not be quoted as detection accuracy.
"""


def main() -> None:
    paths = {name: RESULTS / f"text_style_{stem}.json" for name, stem in MODELS.items()}
    results = {n: json.loads(p.read_text(encoding="utf-8")) for n, p in paths.items()}
    for name, payload in results.items():
        if "xfact_support" not in payload:  # runs made before train.py recorded it
            config = TrainConfig.from_yaml(Path("ml/text/configs/style_xlmr.yaml"))
            assert config.xfact_test_path is not None
            payload["xfact_support"] = _xfact_support(load_pramaan_jsonl(config.xfact_test_path))
            paths[name].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out = RESULTS / "text_style_comparison.md"
    out.write_text(render(results), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
