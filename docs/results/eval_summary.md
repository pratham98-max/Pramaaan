# Pramaan Evaluation Summary (CPU / Smoke Fixtures)

> Note: every row below is a smoke test on a tiny or synthetic sample (8 to 12 rows).
> None of them measures model quality. For real results see the README section
> "What is measured, and what is not" and `docs/report/FINAL_REPORT.md`.

| Area | Scope | Key Result |
|---|---|---|
| Text baseline (`tfidf-lr`) | `text_50_sample.jsonl` (10 test rows) | Macro-F1 `0.8990`, Fake Recall `1.0000`, Cal ECE `0.11284` |
| Image ELA baseline | Synthetic CASIA-style sample (8 test imgs) | Acc `1.0000`, Macro-F1 `1.0000` |
| Fusion (`sklearn_mlp` full) | Synthetic 12-row multimodal sample | Macro-F1 `1.0000`, ΔF1 `+0.0000` |
| Retrieval (`faiss`) | 2-query smoke corpus | Recall@1 `1.0000`, Recall@5 `1.0000` |
| Explainability (SHAP vs LIME) | 10 sample texts | SHAP drop `0.0569` (21.585 ms) vs LIME `0.0565` (110.685 ms) |
| API Latency (ASGI CPU) | 5 runs/mode | Text p50 `22.17 ms` (p95 `68.95 ms`); Text+Img p50 `26.08 ms` (p95 `28.32 ms`) |
| ViT, CLIP, fusion on real data, MM-LLM, user study | Held-out | Not done |
