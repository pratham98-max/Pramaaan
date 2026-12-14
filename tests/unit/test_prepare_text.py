from ml.text.dataset import TextRecord
from ml.text.prepare import balance_and_split, clean_headline, load_xfact_claims


def test_headline_drops_factcheck_words():
    assert clean_headline("\r\n वायरल फोटो का सच\r\nbody", "hi") == "फोटो का"


def test_short_cues_match_whole_tokens_only():
    assert clean_headline("सचिन की वायरल फोटो", "hi") == "सचिन की फोटो"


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
