"""Style-model configs and the held-out reporting of the baseline run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ml.text.dataset import TextRecord
from ml.text.train import TrainConfig, run_baseline_experiment


def test_style_configs_never_train_and_test_on_one_file():
    for name in ("muril", "xlmr"):
        c = TrainConfig.from_yaml(Path(f"ml/text/configs/style_{name}.yaml"))
        assert len({c.train_path, c.val_path, c.test_path, c.xfact_test_path}) == 4


def test_baseline_reports_test_split_and_xfact_fake_recall():
    def rows(n: int, lang: str) -> list[TextRecord]:
        return [
            TextRecord(f"{'fake rumour' if i % 2 else 'official notice'} {i}", lang, i % 2, "t")
            for i in range(n)
        ]

    cfg = replace(TrainConfig.from_yaml(Path("ml/text/configs/text_hi.yaml")), lang="multi")
    xfact = [r for r in rows(8, "mr") if r.label == 1]
    out = run_baseline_experiment(cfg, rows(20, "hi"), rows(8, "hi"), rows(12, "bn"), xfact)
    assert set(out["metrics_by_lang"]) == {"overall", "bn"}
    assert set(out["val_metrics_by_lang"]) == {"overall", "hi"}
    assert out["test_count"] == 12
    assert set(out["xfact_fake_recall"]) == {"overall", "mr"}
