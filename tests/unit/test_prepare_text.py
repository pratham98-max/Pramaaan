import zipfile

from ml.text.dataset import TextRecord
from ml.text.prepare import (
    balance_and_split,
    clean_headline,
    load_banfakenews,
    load_xfact_claims,
    load_zenodo_indic,
)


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


def test_cue_after_question_mark_is_caught():
    assert clean_headline("का?व्हायरल खोट्या बातम्या", "mr") == "का? बातम्या"


def test_split_dedupe_ignores_punctuation_but_keeps_vowel_signs():
    rows = [TextRecord(t, "hi", 0, "s") for t in ("की बात!", "'की' बात", "का बात")]
    rows += [TextRecord(f"fake {i}", "hi", 1, "s") for i in range(10)]
    out = balance_and_split(rows)
    assert sum(r.label == 0 for part in out.values() for r in part) == 2


def test_banfakenews_maps_labels_and_removes_site_markers(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text(
        "Headline,Label\n"
        "দেখুন: Fake News: ভুয়ো খবর *** - Bengal Beats,0\n"
        "সাকা | দৈনিক মতিকণ্ঠ,1\n"
        "মতিকণ্ঠ,0\n",
        encoding="utf-8",
    )
    assert [(r.text, r.label) for r in load_banfakenews(p)] == [("খবর", 1), ("সাকা", 0)]


def test_zenodo_label_from_folder_and_macosx_skipped(tmp_path):
    p = tmp_path / "z.zip"
    with zipfile.ZipFile(p, "w") as archive:
        archive.writestr("Hindi_fake_news/a (1).txt", "पहली खबर")
        archive.writestr("Hindi_real_news/b (1).txt", "दूसरी खबर")
        archive.writestr("__MACOSX/Hindi_fake_news/._a (1).txt", "junk")
    got = [(r.text, r.label) for r in load_zenodo_indic(p, "hi")]
    assert got == [("पहली खबर", 1), ("दूसरी खबर", 0)]
