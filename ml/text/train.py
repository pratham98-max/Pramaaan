"""Trainer-based multilingual transformer fine-tuning and baseline runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ml.common.calibration import TemperatureScaler, compute_ece
from ml.common.metrics import compute_per_language_metrics
from ml.common.seed import set_seed
from ml.text.baseline import TfidfLogisticBaseline
from ml.text.dataset import TextRecord, compute_class_weights, load_pramaan_jsonl


@dataclass(frozen=True)
class TrainConfig:
    """YAML configuration for text classifier training."""

    lang: str
    model_name: str
    seed: int
    max_length: int
    batch_size: int
    learning_rate: float
    num_epochs: int
    weight_decay: float
    warmup_ratio: float
    fp16: bool
    use_class_weights: bool
    train_path: Path
    val_path: Path
    output_dir: Path
    results_path: Path
    hf_repo_id: str = ""
    wandb_project: str = "pramaan-text"
    test_path: Path | None = None
    xfact_test_path: Path | None = None

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        """Load and validate a TrainConfig from a YAML file."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            lang=str(raw["lang"]),
            model_name=str(raw["model_name"]),
            seed=int(raw.get("seed", 42)),
            max_length=int(raw.get("max_length", 256)),
            batch_size=int(raw.get("batch_size", 16)),
            learning_rate=float(raw.get("learning_rate", 2e-5)),
            num_epochs=int(raw.get("num_epochs", 3)),
            weight_decay=float(raw.get("weight_decay", 0.01)),
            warmup_ratio=float(raw.get("warmup_ratio", 0.1)),
            fp16=bool(raw.get("fp16", False)),
            use_class_weights=bool(raw.get("use_class_weights", True)),
            train_path=Path(raw["train_path"]),
            val_path=Path(raw["val_path"]),
            output_dir=Path(raw["output_dir"]),
            results_path=Path(raw["results_path"]),
            hf_repo_id=str(raw.get("hf_repo_id", "")),
            wandb_project=str(raw.get("wandb_project", "pramaan-text")),
            test_path=Path(raw["test_path"]) if "test_path" in raw else None,
            xfact_test_path=Path(raw["xfact_test_path"]) if "xfact_test_path" in raw else None,
        )


def get_git_sha() -> str:
    """Return short current git commit SHA or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _filter_records_for_lang(records: list[TextRecord], lang: str) -> list[TextRecord]:
    if lang == "multi":
        return records
    filtered = [r for r in records if r.lang == lang]
    return filtered if filtered else records


def _fake_recall_by_lang(records: list[TextRecord], preds: list[int]) -> dict[str, float]:
    """Misleading-class recall per language; the only X-Fact score with enough support."""
    by_lang = compute_per_language_metrics(
        [r.label for r in records], preds, [r.lang for r in records]
    )
    return {lang: m["fake_recall"] for lang, m in by_lang.items()}


def _xfact_support(records: list[TextRecord]) -> dict[str, list[int]]:
    """``[credible, misleading]`` row counts per language."""
    counts: dict[str, list[int]] = {}
    for r in records:
        counts.setdefault(r.lang, [0, 0])[r.label] += 1
    return dict(sorted(counts.items()))


def _mean_lang_f1(by_lang: dict[str, dict[str, Any]]) -> float:
    """Unweighted mean of the per-language macro-F1 scores (the model-selection metric)."""
    scores = [m["macro_f1"] for lang, m in by_lang.items() if lang != "overall"]
    return round(sum(scores) / len(scores), 4)


def run_baseline_experiment(
    config: TrainConfig,
    train_records: list[TextRecord],
    val_records: list[TextRecord],
    test_records: list[TextRecord] | None = None,
    xfact_records: list[TextRecord] | None = None,
) -> dict[str, Any]:
    """Train the TF-IDF+LR baseline; calibrate on val, report on test (val if none given)."""
    if test_records is not None and not test_records:
        raise ValueError("test set is empty: fix test_path, or omit it to report on validation")
    started = time.perf_counter()
    baseline = TfidfLogisticBaseline(seed=config.seed)
    baseline.fit(train_records)
    seconds = time.perf_counter() - started
    val_res = baseline.evaluate(val_records, calibrate=True)
    res = baseline.evaluate(test_records, calibrate=False) if test_records else val_res
    xfact_recall = {}
    if xfact_records:
        logits = baseline.predict_logits([r.text for r in xfact_records])
        preds = [int(p >= 0.5) for p in baseline.scaler.predict_proba(logits)[:, 1]]
        xfact_recall = _fake_recall_by_lang(xfact_records, preds)
    return {
        "val_mean_lang_f1": _mean_lang_f1(val_res.metrics_by_lang),
        "test_mean_lang_f1": _mean_lang_f1(res.metrics_by_lang),
        "model": "tfidf-lr",
        "lang": config.lang,
        "seed": config.seed,
        "git_sha": get_git_sha(),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "test_count": len(test_records or []),
        "train_seconds": round(seconds, 1),
        "temperature": res.temperature,
        "ece_uncalibrated": res.ece_uncalibrated,
        "ece_calibrated": res.ece_calibrated,
        "val_metrics_by_lang": val_res.metrics_by_lang,
        "metrics_by_lang": res.metrics_by_lang,
        "xfact_fake_recall": xfact_recall,
        "xfact_support": _xfact_support(xfact_records or []),
    }


def run_transformer_training(
    config: TrainConfig,
    train_records: list[TextRecord],
    val_records: list[TextRecord],
    use_wandb: bool = False,
    push_to_hub: bool = False,
    test_records: list[TextRecord] | None = None,
    xfact_records: list[TextRecord] | None = None,
) -> dict[str, Any]:
    """Fine-tune a HuggingFace sequence classifier with class weights and calibration."""
    if test_records is not None and not test_records:
        raise ValueError("test set is empty: fix test_path, or omit it to report on validation")
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    def _to_hf_dataset(items: list[TextRecord]) -> Dataset:
        ds = Dataset.from_dict({"text": [x.text for x in items], "label": [x.label for x in items]})
        return ds.map(
            lambda batch: tokenizer(
                batch["text"],
                truncation=True,
                padding="max_length",
                max_length=config.max_length,
            ),
            batched=True,
        )

    train_ds = _to_hf_dataset(train_records)
    val_ds = _to_hf_dataset(val_records)
    model = AutoModelForSequenceClassification.from_pretrained(config.model_name, num_labels=2)
    weights = compute_class_weights(train_records)

    class WeightedTrainer(Trainer):  # type: ignore[misc]
        def compute_loss(
            self,
            model_arg: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            **kwargs: Any,
        ) -> Any:
            labels = inputs.pop("labels")
            outputs = model_arg(**inputs)
            logits = outputs.get("logits")
            weight_tensor = (
                torch.tensor(weights, device=logits.device, dtype=logits.dtype)
                if config.use_class_weights
                else None
            )
            loss_fct = torch.nn.CrossEntropyLoss(weight=weight_tensor)
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    report_to = ["wandb"] if use_wandb else []
    if use_wandb:
        import wandb

        wandb.init(
            project=config.wandb_project,
            config={
                "model_name": config.model_name,
                "lang": config.lang,
                "seed": config.seed,
                "git_sha": get_git_sha(),
                "dataset": str(config.train_path),
            },
        )

    training_args = TrainingArguments(
        output_dir=str(config.output_dir),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.num_epochs,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        fp16=config.fp16 and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        seed=config.seed,
        report_to=report_to,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    started = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - started

    def _logits(items: list[TextRecord], ds: Dataset) -> Any:
        return np.asarray(trainer.predict(ds).predictions, dtype=np.float64)

    # Temperature is fitted on val only; test and X-Fact are scored with it unchanged.
    val_logits = _logits(val_records, val_ds)
    y_val = [r.label for r in val_records]
    scaler = TemperatureScaler()
    scaler.fit(val_logits, y_val)

    def _preds(logits: Any) -> list[int]:
        return [int(p >= 0.5) for p in scaler.predict_proba(logits)[:, 1]]

    report = test_records or val_records
    logits = _logits(report, _to_hf_dataset(test_records)) if test_records else val_logits
    y_true = [r.label for r in report]
    raw_probs = TemperatureScaler(temperature=1.0).predict_proba(logits)[:, 1]
    cal_probs = scaler.predict_proba(logits)[:, 1]
    xfact_recall = {}
    if xfact_records:
        xfact_logits = _logits(xfact_records, _to_hf_dataset(xfact_records))
        xfact_recall = _fake_recall_by_lang(xfact_records, _preds(xfact_logits))

    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    (config.output_dir / "calibration.json").write_text(
        json.dumps({"temperature": scaler.temperature}), encoding="utf-8"
    )

    if push_to_hub and config.hf_repo_id:
        trainer.push_to_hub(config.hf_repo_id)

    val_by_lang = compute_per_language_metrics(
        y_val, _preds(val_logits), [r.lang for r in val_records]
    )
    by_lang = compute_per_language_metrics(y_true, _preds(logits), [r.lang for r in report])
    return {
        "val_mean_lang_f1": _mean_lang_f1(val_by_lang),
        "test_mean_lang_f1": _mean_lang_f1(by_lang),
        "model": config.model_name,
        "lang": config.lang,
        "seed": config.seed,
        "git_sha": get_git_sha(),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "test_count": len(test_records or []),
        "train_seconds": round(seconds, 1),
        "temperature": round(scaler.temperature, 4),
        "ece_uncalibrated": compute_ece(raw_probs, y_true),
        "ece_calibrated": compute_ece(cal_probs, y_true),
        "val_metrics_by_lang": val_by_lang,
        "metrics_by_lang": by_lang,
        "xfact_fake_recall": xfact_recall,
        "xfact_support": _xfact_support(xfact_records or []),
    }


def main() -> None:
    """CLI entrypoint for text branch training and baseline runs."""
    parser = argparse.ArgumentParser(description="Train Pramaan multilingual text classifier")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config")
    parser.add_argument("--baseline-only", action="store_true", help="Run TF-IDF+LR baseline only")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging")
    parser.add_argument("--push-to-hub", action="store_true", help="Push weights to HF Hub")
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    set_seed(cfg.seed)
    train_records = _filter_records_for_lang(load_pramaan_jsonl(cfg.train_path), cfg.lang)
    val_records = _filter_records_for_lang(load_pramaan_jsonl(cfg.val_path), cfg.lang)
    test_records = xfact_records = None
    if cfg.test_path:
        test_records = _filter_records_for_lang(load_pramaan_jsonl(cfg.test_path), cfg.lang)
    if cfg.xfact_test_path:
        xfact_records = _filter_records_for_lang(load_pramaan_jsonl(cfg.xfact_test_path), cfg.lang)
    results_path = cfg.results_path

    if args.baseline_only:
        payload = run_baseline_experiment(
            cfg, train_records, val_records, test_records, xfact_records
        )
        if cfg.test_path:  # keep the baseline from overwriting the transformer's results
            results_path = results_path.with_name("text_style_baseline.json")
    else:
        payload = run_transformer_training(
            cfg,
            train_records,
            val_records,
            use_wandb=args.wandb,
            push_to_hub=args.push_to_hub,
            test_records=test_records,
            xfact_records=xfact_records,
        )

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote metrics to {results_path}")


if __name__ == "__main__":
    main()
