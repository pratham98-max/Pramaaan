# Text Model and Evidence Search Implementation Plan

> **Status: carried out 2026-12-14/15, with changes.** Task 2 trained on X-Fact claims instead of Zenodo and BanFakeNews after a label leak was found. Task 4's NLI check failed its pass rule, so stored fact-checks are shown as "related" and only fact-checker ratings move the verdict. The style model has weight 0. The steps below are kept as originally written; what changed is in the design spec and in `docs/results/`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give Pramaan a real evidence search that decides the verdict, and a trained, honestly measured writing-style model.

**Architecture:** FactDrill fact-checks are indexed with `multilingual-e5-base`; a multilingual NLI model judges each hit against the post. A MuRIL or XLM-RoBERTa classifier trained on headlines and claims adds a small signal. Both load from local folders and fall back to today's behaviour when those are absent (CI, a teammate's laptop).

**Tech Stack:** Python 3.11 (`Pramaan/.venv`), PyTorch 2.5.1+cu121, transformers 4.48.3, sentence-transformers 3.4.1, faiss-cpu, openpyxl, pytest.

**Spec:** [docs/superpowers/specs/2026-12-14-models-and-evidence-design.md](../specs/2026-12-14-models-and-evidence-design.md)

**Not in this plan:** image-text match, tampering model, fusion training, SHAP (spec steps 3-5). They need downloads not yet approved.

## Global Constraints

- Run tests with `.venv/Scripts/python -m pytest -q -m "not slow"`; tests must pass with `models/` and `data/raw/` absent.
- Also required per task: `ruff check .`, `black --check .`, `mypy apps/api`.
- RTX 4060, 8 GB: `batch_size: 16`, `max_length: 128`, `fp16: true`.
- Labels: `0 = credible`, `1 = misleading`. Seed `42`.
- Datasets and models stay in git-ignored folders (`data/raw/`, `data/interim/`, `models/`, `retrieval/index/`). Never commit dataset rows.
- Every reported number is produced by a script in the repo.
- Do not change `config/sources.yaml`, the API schema or CI. No new downloads without asking.
- Commit only if the user has agreed to commits; no AI attribution lines in messages.
- Add `faiss-cpu` and `openpyxl` to `requirements-ml.txt`, pinned to the installed versions.

## Review Focus

1. A long post (over 128 tokens) or emoji-only text: truncated or neutral, never a crash (Task 5).
2. Romanised or code-mixed Hindi/Marathi with no evidence: stays "uncertain" whatever the style model says (Task 5).
3. A post that *denies* a debunked claim: must not be marked as supporting the claim (Task 4).
4. A fact-check about a similar event in another place or year: must not contradict the new post (Task 4).
5. `models/` or the index missing: API starts and answers with the fallbacks (Tasks 3, 5).

---

### Task 1: Text datasets to one clean format

**Files:**
- Create: `ml/text/prepare.py`
- Test: `tests/unit/test_prepare_text.py`

**Interfaces:**
- Consumes: `TextRecord(text, lang, label, source)` from `ml/text/dataset.py`.
- Produces:
  - `clean_headline(text: str, lang: str) -> str`: drop `[]` and `\r`, take the first non-empty line, remove fact-check words.
  - `load_zenodo_indic(zip_path: Path, lang: str) -> list[TextRecord]`: skip `__MACOSX`; label 1 if the path has `_fake_`, else 0; text is `clean_headline`.
  - `load_banfakenews(csv_path: Path) -> list[TextRecord]`: `Headline` column; `Label` `"1"` (authentic) → 0, `"0"` (fake) → 1.
  - `load_xfact_claims(csv_path: Path, lang: str) -> list[TextRecord]`: `claim` column; `false`, `mostly false`, `partly true/misleading` → 1; `true`, `mostly true` → 0; anything else skipped.
  - `balance_and_split(records: list[TextRecord], seed: int = 42, cap: int = 7500) -> dict[str, list[TextRecord]]` with keys `train`, `val`, `test` (80/10/10).
  - CLI `python -m ml.text.prepare` writing `data/interim/text/{train,val,test,test_xfact}.jsonl`.

Rules for `balance_and_split`: normalise whitespace and case, drop duplicates, drop texts that carry both labels, then per language sample both classes to the same size (the smaller class, at most `cap`), so that language alone never predicts the label.

X-Fact Tamil (`data/raw/xfact/ta`, train/dev/test together) goes into `balance_and_split`. All X-Fact `hi`, `mr`, `bn` rows go to `test_xfact.jsonl` only.

Fact-check word patterns (from the data check):

```python
CUES = {
    "hi": "वायरल|दावा|दावे|फैक्ट|फ़ैक्ट|पड़ताल|फर्जी|फ़र्ज़ी|भ्रामक|झूठ|सच",
    "mr": "व्हायरल|दावा|दाव्या|तथ्य|फॅक्ट|पडताळणी|खोट|बनावट|दिशाभूल|सत्य",
}
```

- [ ] **Step 1: Write the failing tests**

```python
def test_headline_drops_factcheck_words():
    assert clean_headline("\r\n वायरल फोटो का सच\r\nbody", "hi") == "फोटो का"

def test_split_balances_each_language_and_removes_duplicates():
    rows = [TextRecord(f"real {i}", "mr", 0, "s") for i in range(20)]
    rows += [TextRecord(f"fake {i}", "mr", 1, "s") for i in range(200)]
    rows += [TextRecord("same", "mr", 0, "s"), TextRecord("same", "mr", 1, "s")]
    out = balance_and_split(rows)
    every = [r for part in out.values() for r in part]
    assert sum(r.label == 0 for r in every) == sum(r.label == 1 for r in every) == 20
    assert "same" not in {r.text for r in every}
    assert not {r.text for r in out["train"]} & {r.text for r in out["test"]}

def test_xfact_partly_true_counts_as_misleading(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("claim,label\na,partly true/misleading\nb,true\nc,other\n", encoding="utf-8")
    assert [r.label for r in load_xfact_claims(p, "ta")] == [1, 0]
```

- [ ] **Step 2: Run** `pytest tests/unit/test_prepare_text.py -q`; expect import failure.
- [ ] **Step 3: Implement `ml/text/prepare.py`.**
- [ ] **Step 4: Run the tests (pass), then `python -m ml.text.prepare`** and print rows per split by language and label. Expect Hindi about 7,500 per class, Marathi a few hundred per class. Record the counts in `docs/datasets.md` with each licence.
- [ ] **Step 5: Commit** `feat: prepare leakage-controlled text splits`

### Task 2: Train and measure the style model

**Files:**
- Modify: `ml/text/train.py`
- Create: `ml/text/configs/style_muril.yaml`, `ml/text/configs/style_xlmr.yaml`
- Test: `tests/unit/test_train_config.py`

**Interfaces:**
- Consumes: the JSONL splits from Task 1.
- Produces:
  - `TrainConfig` gains `test_path: Path | None = None` and `xfact_test_path: Path | None = None`.
  - `<output_dir>/calibration.json`: `{"temperature": float}`, fitted on `val` only.
  - `<results_path>`: `metrics_by_lang` (from `test`), `xfact_fake_recall` (dict by language), `ece_calibrated` (from `test`), `git_sha`.

Configs: `model_name` is `models/pretrained/muril-base-cased` or `models/pretrained/xlm-roberta-base`; `output_dir` `models/style_muril` or `models/style_xlmr`; `results_path` `docs/results/text_style_muril.json` / `..._xlmr.json`; `save_total_limit=1`.

- [ ] **Step 1: Failing test**

```python
def test_style_configs_never_train_and_test_on_one_file():
    for name in ("muril", "xlmr"):
        c = TrainConfig.from_yaml(Path(f"ml/text/configs/style_{name}.yaml"))
        assert len({c.train_path, c.val_path, c.test_path, c.xfact_test_path}) == 4
```

- [ ] **Step 2: Run it; expect failure.**
- [ ] **Step 3: Implement** the config fields and, in `run_transformer_training`, fit temperature on `val`, report on `test` and X-Fact, and write `calibration.json`. Make `--baseline-only` report on `test` the same way, into `docs/results/text_style_baseline.json`.
- [ ] **Step 4: Run the test (pass). Run the baseline, then both trainings** with `python -m ml.text.train --config <file>` in the background.
  If any model exceeds macro-F1 0.97 on a language, stop: list the 30 strongest TF-IDF features for that language, report them to the user, and do not continue until decided.
- [ ] **Step 5: Choose the winner** by mean per-language macro-F1 on `val`. Write `docs/results/text_style_comparison.md` with all three models, X-Fact fake recall, and the pre-cleaning leakage table from the spec.
- [ ] **Step 6: Commit** `exp: train writing-style classifier`

### Task 3: Fact-check corpus, e5 index, Recall@5

**Files:**
- Create: `retrieval/factdrill.py`, `ml/text/eval_evidence.py`
- Modify: `retrieval/embed.py`, `retrieval/build_index.py` (`VectorIndex.save`), `apps/api/evidence/retrieve.py`, `apps/api/main.py`, `apps/api/routers/verify.py` (similarity cut-off), `config/thresholds.yaml`, `config/models.yaml`
- Test: `tests/unit/test_factdrill.py`

**Interfaces:**
- Consumes: `CorpusDoc` and `build_index_from_corpus`.
- Produces:
  - `load_factdrill(directory: Path) -> tuple[list[CorpusDoc], list[RetrievalQuery]]`. Doc: `url`=`link`, `source`=`website`, `text`=title + investigation[:1000], `published_at` converted from `DD-MM-YYYY HH:MM:SS` to `YYYY-MM-DD`, `label=None`. Query: the row's `claim`, relevant id = that doc.
  - `TextEmbedder.encode_queries(texts: list[str]) -> NDArray[np.float32]`; for e5 it prefixes `query: ` (documents keep `passage: `). `LocalCorpusRetriever` uses it.
  - `index_meta.json` gains `"embedder": str`; `main.py` loads that embedder, else the hashing one.
  - `thresholds.yaml`: `retrieval: {min_similarity: <measured>}`, default `0.50` when absent.
  - `models.yaml`: `retrieval.embedder: "models/pretrained/multilingual-e5-base"`.

- [ ] **Step 1: Failing tests**

```python
def test_e5_queries_and_documents_get_different_prefixes(monkeypatch):
    seen = []
    emb = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    emb.model_name = "multilingual-e5-base"
    emb._model = SimpleNamespace(encode=lambda t, **k: seen.extend(t) or np.zeros((len(t), 4)))
    emb.encode(["a"]); emb.encode_queries(["b"])
    assert seen == ["passage: a", "query: b"]

def test_factdrill_row_becomes_doc_and_query(tmp_path):
    wb = openpyxl.Workbook()
    wb.active.append(["website", "link", "publish_date", "title", "claim", "investigation"])
    wb.active.append(["boom_hindi", "https://hindi.boomlive.in/a", "29-01-2019 13:55:00", "T", "C", "I"])
    wb.save(tmp_path / "a.xlsx")
    docs, queries = load_factdrill(tmp_path)
    assert docs[0].published_at == "2019-01-29" and docs[0].text == "T I"
    assert queries[0].claim == "C" and queries[0].relevant_doc_ids == {docs[0].doc_id}
```

- [ ] **Step 2: Run; expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run tests (pass); build the index** into `retrieval/index/` from `data/raw/factdrill`.
- [ ] **Step 5: Measure with `python -m ml.text.eval_evidence --retrieval`:** Recall@1/5 on 2,000 sampled claims (seed 42), overall and per language, into `docs/results/retrieval_factdrill.json`. Target Recall@5 ≥ 0.70. State in the file that the article text may quote the claim.
  Set `min_similarity` to the 5th percentile of the similarity between a claim and its own article, and record how often a claim from a *different* article still clears it.
- [ ] **Step 6: Commit** `feat: search FactDrill with multilingual e5`

### Task 4: Judge agreement with an NLI model

**Files:**
- Modify: `apps/api/evidence/stance.py`, `apps/api/main.py`, `apps/api/routers/verify.py` (run `classify` via `asyncio.to_thread`), `ml/text/eval_evidence.py`, `config/models.yaml`
- Create: `data/samples/stance_pairs.jsonl`
- Test: `tests/unit/test_nli_stance.py`

**Interfaces:**
- Consumes: `StanceClassifier.classify(claim, evidence_text, verdict_hint=None, source_type="corpus") -> EvidenceStance`.
- Produces: `NLIStanceClassifier(model_name: str, scorer: Callable[[str, str], dict[str, float]] | None = None)`, replacing the zero-shot version. `scorer(premise, hypothesis)` returns `entailment`, `neutral`, `contradiction`. `models.yaml`: `retrieval.stance_nli: "models/pretrained/mDeBERTa-v3-base-mnli-xnli"`.

Rules, premise = evidence and hypothesis = claim:
- live sources (`news_api`, `rss`) that `LexicalStanceClassifier` calls `unrelated` stay `unrelated`;
- `factcheck_api` with a refuting rating and entailment ≥ 0.5 → `contradicts`;
- else contradiction ≥ 0.5 → `contradicts`; entailment ≥ 0.5 → `supports`; otherwise `related`.

- [ ] **Step 1: Failing tests**

```python
def _clf(e, c):
    return NLIStanceClassifier("x", scorer=lambda p, h: {"entailment": e, "contradiction": c, "neutral": 1 - e - c})

@pytest.mark.parametrize("e,c,hint,source,expected", [
    (0.9, 0.0, None, "corpus", "supports"),
    (0.0, 0.9, None, "corpus", "contradicts"),
    (0.3, 0.3, None, "corpus", "related"),
    (0.9, 0.0, "False", "factcheck_api", "contradicts"),
])
def test_nli_scores_map_to_stance(e, c, hint, source, expected):
    assert _clf(e, c).classify("claim words here", "claim words here", hint, source) == expected
```

- [ ] **Step 2: Run; expect failure.**
- [ ] **Step 3: Implement**, loading the model only when `scorer` is not given; `main.py` falls back to `LexicalStanceClassifier` if the model folder is missing.
- [ ] **Step 4: Write `stance_pairs.jsonl`:** 30 invented pairs `{claim, evidence, expected, kind}`, 10 each in Hindi, Marathi, English, including at least 6 `kind: "denial"` and 4 `kind: "other_event"`. Ask the user to check the Hindi and Marathi wording.
- [ ] **Step 5: Measure** with `eval_evidence --stance`: accuracy on the pairs, plus the share of 300 FactDrill claim/own-article pairs judged `contradicts`, using premise `title + investigation[:600]` and `title + investigation[-600:]`; keep the better. Write `docs/results/stance_eval.json`.
  Pass: no `denial` pair comes out `supports`, no `other_event` pair comes out `contradicts`.
  If under 70% of FactDrill pairs come out `contradicts`, or the pass rule fails, **stop and report**: the fallback is to show matched fact-checks as `related` and let the user read them, and the user decides.
- [ ] **Step 6: Commit** `feat: judge evidence with multilingual NLI`

### Task 5: Use the style model, with a small weight

**Files:**
- Modify: `apps/api/branches/text.py`, `apps/api/main.py`, `apps/api/fusion/early.py`, `config/models.yaml`, `README.md`
- Test: `tests/unit/test_style_branch.py`

**Interfaces:**
- Consumes: the winning folder and its `calibration.json` from Task 2.
- Produces: `TextBranch(model_dir=...)` reads `models.yaml` `text.model_dir` and `temperature` (1.0 if absent), with `max_length=128`. Text weight in `combine_branch_results` changes from `0.35` to `0.10`. Branch summaries say "Writing style resembles …".

- [ ] **Step 1: Failing tests**

```python
def test_missing_model_folder_falls_back(tmp_path):
    b = TextBranch(model_dir=tmp_path / "none")
    assert b.temperature == 1.0 and b.model_name.startswith("tfidf")

@pytest.mark.parametrize("text", ["😂😂😂", "word " * 1000, "Pune madhe aaj flood ala bhai"])
def test_odd_input_gets_a_probability(text, tmp_path):
    assert 0.0 <= TextBranch(model_dir=tmp_path).predict_credible_prob(text) <= 1.0

def test_confident_style_alone_stays_uncertain():
    v = combine_branch_results(
        text_res=BranchResult(1.0, "ok", "x"), image_res=BranchResult(0.0, "skipped", "x"),
        consistency_res=BranchResult(0.0, "skipped", "x"), metadata_res=BranchResult(0.55, "ok", "x"),
        evidence=[], stale_result=StaleImageResult(False, None, None, None, None))
    assert v.band == "uncertain" and v.score <= 59
```

- [ ] **Step 2: Run; expect failure on `temperature`.**
- [ ] **Step 3: Implement**, dividing logits by the temperature before softmax.
- [ ] **Step 4: Run the full suite and the lint commands.**
- [ ] **Step 5: End-to-end check:** start the API and post one claim copied from FactDrill in Hindi, one in Marathi, one unrelated new claim, one denial. Record score, band and evidence links. Old links that no longer load or are not allowlisted are dropped; report how often that happened.
- [ ] **Step 6: Update `README.md`** with: how to prepare data, train, build the index, and what each number means. Commit `feat: wire style model and evidence into the API`.
