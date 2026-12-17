"""FallbackFetcher: try providers in order; back off on rate limits; report all failures."""

import pytest
from src.services.ingestion.fetch_chain import FallbackFetcher, ProviderError
from src.services.ingestion.service import FetchedPage, FetchError


def page(url="https://a.com/p", text="hello"):
    return FetchedPage(url=url, final_url=url, title="T", markdown=text)


class Provider:
    """Scripted provider: each call pops the next outcome (a page or an exception)."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, url):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def chain(*providers, sleeps=None, **kw):
    named = [(f"p{i}", p) for i, p in enumerate(providers)]
    return FallbackFetcher(named, sleep=(sleeps.append if sleeps is not None else lambda s: None), **kw)


def test_first_working_provider_wins_and_later_ones_are_not_called():
    first, second = Provider(page(text="from first")), Provider(page(text="from second"))

    result = chain(first, second).fetch("https://a.com/p")

    assert result.markdown == "from first"
    assert second.calls == 0


def test_a_failing_provider_falls_through_to_the_next():
    first, second = Provider(ProviderError("boom")), Provider(page(text="from second"))

    assert chain(first, second).fetch("https://a.com/p").markdown == "from second"


def test_when_every_provider_fails_the_error_names_each_one():
    fetcher = chain(Provider(ProviderError("down")), Provider(ProviderError("blocked")))

    with pytest.raises(FetchError) as exc:
        fetcher.fetch("https://a.com/p")

    assert "p0" in str(exc.value) and "down" in str(exc.value)
    assert "p1" in str(exc.value) and "blocked" in str(exc.value)


def test_a_rate_limited_provider_is_retried_after_backing_off_before_moving_on():
    limited = Provider(ProviderError("429", retry_after=2.0), page(text="second try"))
    next_one = Provider(page(text="from next"))
    sleeps = []

    result = chain(limited, next_one, sleeps=sleeps).fetch("https://a.com/p")

    assert result.markdown == "second try"
    assert sleeps == [2.0]
    assert next_one.calls == 0


def test_a_provider_that_stays_rate_limited_is_abandoned_after_one_retry():
    limited = Provider(
        ProviderError("429", retry_after=1.0), ProviderError("429", retry_after=1.0)
    )
    next_one = Provider(page(text="from next"))
    sleeps = []

    result = chain(limited, next_one, sleeps=sleeps).fetch("https://a.com/p")

    assert result.markdown == "from next"
    assert limited.calls == 2 and sleeps == [1.0]


def test_a_plain_failure_is_not_retried():
    broken = Provider(ProviderError("500"))
    sleeps = []

    with pytest.raises(FetchError):
        chain(broken, sleeps=sleeps).fetch("https://a.com/p")

    assert broken.calls == 1 and sleeps == []
