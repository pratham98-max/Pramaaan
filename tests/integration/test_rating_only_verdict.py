"""Only a fact-checker's rating moves the verdict; word matching never does."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from apps.api.main import create_app

HINDU = "https://www.thehindu.com/news/national"


def _news(*titles: str) -> list[dict[str, str]]:
    return [{"url": f"{HINDU}/n{i}", "title": title} for i, title in enumerate(titles)]


def _rated(rating: str, checked: str, title: str | None = None, n: int = 0) -> dict[str, Any]:
    review = {
        "url": f"https://www.altnews.in/check-{n}",
        "title": title or checked,
        "textualRating": rating,
    }
    return {"text": checked, "claimReview": [review]}


async def _verify(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    *,
    claims: list[dict[str, Any]] | None = None,
    news: list[dict[str, str]] | None = None,
    rss: tuple[tuple[str, str], ...] = (),
    link_status: int = 200,
) -> dict[str, Any]:
    monkeypatch.setenv("GOOGLE_FACTCHECK_API_KEY", "dummy")
    monkeypatch.setenv("NEWS_API_KEY", "dummy")
    items = "".join(
        f"<item><title>{title}</title><link>{HINDU}/r{i}</link>"
        f"<description>{desc}</description></item>"
        for i, (title, desc) in enumerate(rss)
    )
    feed = f"<rss><channel>{items}</channel></rss>"

    def mock(**kwargs: Any) -> httpx.MockTransport:
        return httpx.MockTransport(lambda _req: httpx.Response(200, **kwargs))

    app = create_app()
    async with app.router.lifespan_context(app):
        app.state.db_session_factory = None
        app.state.retriever = None
        app.state.factcheck_transport = mock(json={"claims": claims or []})
        app.state.news_transport = mock(json={"articles": news or []})
        app.state.rss_transport = mock(text=feed)
        app.state.link_transport = httpx.MockTransport(lambda _r: httpx.Response(link_status))
        app.state.gemini_transport = mock(json={})
        app.state.require_public_dns = False
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/v1/verify", data={"text": text})
    assert resp.status_code == 200
    body: dict[str, Any] = resp.json()
    return body


def _stances(body: dict[str, Any]) -> list[str]:
    return [ev["stance"] for ev in body["evidence"]]


def _assert_unjudged(body: dict[str, Any], count: int) -> None:
    assert _stances(body) == ["related"] * count
    assert body["band"] == "uncertain" and body["score"] <= 59


@pytest.mark.asyncio
async def test_hospital_news_does_not_confirm_a_death(monkeypatch: pytest.MonkeyPatch) -> None:
    body = await _verify(
        monkeypatch,
        "Amitabh Bachchan passed away in Mumbai hospital",
        news=_news(
            "Amitabh Bachchan admitted to Mumbai hospital",
            "Actor Amitabh Bachchan taken to hospital in Mumbai",
        ),
    )
    _assert_unjudged(body, 2)


@pytest.mark.asyncio
async def test_news_calling_a_ban_baseless_is_not_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = await _verify(
        monkeypatch,
        "RBI will ban 500 rupee notes from tomorrow",
        rss=(("RBI: rumours of a ban on 500 rupee notes are baseless", "No such plan."),),
    )
    _assert_unjudged(body, 1)


@pytest.mark.asyncio
async def test_true_rating_beats_refute_words_in_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim = "Pune metro timetable changes on Sunday"
    title = "The Pune metro timetable change on Sunday is not fake"
    body = await _verify(monkeypatch, claim, claims=[_rated("True", claim, title)])
    assert _stances(body) == ["supports"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rating",
    ["गलत", "ग़लत", "झूठ", "फ़र्ज़ी", "भ्रामक", "खोटे", "बनावट", "चूक", "தவறு", "போலி", "ভুয়া", "মিথ্যা"]
    + ["False", "Fake", "Misleading", "Incorrect", "Scam"],
)
async def test_refuting_rating_contradicts(monkeypatch: pytest.MonkeyPatch, rating: str) -> None:
    claim = "Government giving free laptops to all students"
    body = await _verify(monkeypatch, claim, claims=[_rated(rating, claim)])
    assert _stances(body) == ["contradicts"]
    assert body["band"] in {"false", "likely_false"}


@pytest.mark.asyncio
@pytest.mark.parametrize("rating", ["अचूक", "Partly true", "Not confirmed", "Satire"])
async def test_other_ratings_are_only_related(monkeypatch: pytest.MonkeyPatch, rating: str) -> None:
    claim = "Government giving free laptops to all students"
    body = await _verify(monkeypatch, claim, claims=[_rated(rating, claim)])
    _assert_unjudged(body, 1)


@pytest.mark.asyncio
async def test_false_rating_with_two_news_items_is_not_credible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim = "Government giving free laptops to all students"
    body = await _verify(
        monkeypatch,
        claim,
        claims=[_rated("False", claim)],
        news=_news(f"{claim}, say reports", f"Minister on {claim}"),
    )
    assert sorted(_stances(body)) == ["contradicts", "related", "related"]
    assert body["band"] in {"false", "likely_false"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "post",
    [
        "Hot water does not cure coronavirus, WHO clarifies",
        "Drinking hot water doesn't cure coronavirus",
        "Drinking hot water cures coronavirus is a rumour",
        "गर्म पानी पीने से कोरोना ठीक होता है यह अफवाह है hot water cures coronavirus",
    ],
)
async def test_post_denying_the_rumour_is_not_scored_false(
    monkeypatch: pytest.MonkeyPatch, post: str
) -> None:
    checked = "Drinking hot water cures coronavirus"
    title = "No, drinking hot water does not cure coronavirus"
    body = await _verify(monkeypatch, post, claims=[_rated("False", checked, title)])
    _assert_unjudged(body, 1)


@pytest.mark.asyncio
async def test_disagreeing_ratings_are_uncertain(monkeypatch: pytest.MonkeyPatch) -> None:
    claim = "Government giving free laptops to all students"
    body = await _verify(
        monkeypatch,
        claim,
        claims=[_rated("True", claim), _rated("True", claim, n=1), _rated("False", claim, n=2)],
    )
    assert sorted(_stances(body)) == ["contradicts", "supports", "supports"]
    assert body["band"] == "uncertain" and body["score"] <= 59
    assert body["insufficient_evidence"] is True


@pytest.mark.asyncio
async def test_a_403_link_is_kept_only_for_a_rating_that_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = await _verify(
        monkeypatch,
        "Hot water cures coronavirus",
        claims=[
            _rated("False", "Hot water cures coronavirus", n=0),
            # On topic but unrated: shown as related, so its link must pass the normal check.
            _rated("", "Drinking hot water cures coronavirus", n=1),
            # Rated, but the rating does not decide the stance: still related, so same rule.
            _rated("Partly true", "Hot water cures coronavirus quickly", n=2),
            _rated("False", "Hot water does not cure coronavirus", n=3),  # denial-blocked
        ],
        link_status=403,
    )
    assert _stances(body) == ["contradicts"]
