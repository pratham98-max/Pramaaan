"""CASIA preparation: labels from file names, and no source photo in two splits."""

from __future__ import annotations

from ml.image.prepare_casia import group_split, label_of, source_ids

NAMES = [
    "Au_ani_00018.jpg",
    "Au_sec_00096.jpg",
    "Tp_D_CND_M_N_ani00018_sec00096_00138.tif",
    "Au_art_00076.jpg",
    "Au_art_00077.jpg",
    "Tp_D_CND_M_N_art00076_art00077_10289.tif",
    "Tp_S_NRN_S_N_cha00001_cha00001_00002.jpg",
    "Au_cha_00001.jpg",
] + [f"Au_nat_{i:05d}.jpg" for i in range(40)]


def test_labels_and_source_ids_come_from_the_name() -> None:
    assert label_of("Au_ani_00018.jpg") == 0
    assert label_of("Tp_D_CND_M_N_ani00018_sec00096_00138.tif") == 1
    assert source_ids("Tp_D_CND_M_N_ani00018_sec00096_00138.tif") == ["ani00018", "sec00096"]
    assert source_ids("Au_ani_00018.jpg") == ["ani00018"]


def test_a_source_photo_never_appears_in_two_splits() -> None:
    split = group_split(NAMES, seed=42)
    assert set(split.values()) <= {"train", "val", "test"}
    assert all(name in split for name in NAMES if name.startswith("Au_"))
    by_source: dict[str, set[str]] = {}
    for name, part in split.items():
        for sid in source_ids(name):
            by_source.setdefault(sid, set()).add(part)
    assert all(len(parts) == 1 for parts in by_source.values())
    for name in NAMES:  # a left-out image is a tampered one whose sources were split up
        if name not in split:
            assert (
                name.startswith("Tp_")
                and len({split[f"Au_{s[:3]}_{s[3:]}.jpg"] for s in source_ids(name)}) == 2
            )
