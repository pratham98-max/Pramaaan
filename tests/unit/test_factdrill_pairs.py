"""Image-caption pairs: a matched and a same-language mismatched caption per image."""

from __future__ import annotations

from ml.consistency.factdrill_pairs import Item, image_url, make_pairs


def test_image_url_prefers_top_image_then_image_links() -> None:
    assert image_url({"top_image": "https://a.in/x.jpg"}) == "https://a.in/x.jpg"
    links = "['https://b.in/1.png', 'https://b.in/2.png']"
    assert image_url({"image_links": links}) == "https://b.in/1.png"
    assert image_url({"title": "no image"}) is None


def test_each_image_gets_its_own_and_another_same_language_caption() -> None:
    items = [
        Item("a1", "hi", "हिंदी शीर्षक एक", "u1"),
        Item("a2", "hi", "हिंदी शीर्षक दो", "u2"),
        Item("b1", "mr", "मराठी मथळा", "u3"),
        Item("b2", "mr", "दुसरा मथळा", "u4"),
        Item("c1", "ta", "தலைப்பு", "u5"),  # alone in its language: no mismatch possible
    ]
    images = {i.id: f"{i.id}.png" for i in items}
    pairs = make_pairs(items, images)
    assert {p["id"] for p in pairs} == {"a1", "a2", "b1", "b2"}
    captions = {i.id: i.caption for i in items}
    langs = {i.caption: i.lang for i in items}
    for p in pairs:
        if p["label"] == 0:
            assert p["text"] == captions[p["id"]]
        else:
            assert p["text"] != captions[p["id"]] and langs[p["text"]] == p["lang"]
