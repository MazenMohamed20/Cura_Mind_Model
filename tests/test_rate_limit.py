"""is_rate_limited: 10 requests per rolling 60 seconds, per address."""

import pytest


@pytest.fixture
def clock(cura, monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(cura.time, "monotonic", lambda: now["t"])
    return now


def test_ten_requests_pass_and_the_eleventh_is_refused(cura, clock):
    for _ in range(cura.RATE_LIMIT):
        assert cura.is_rate_limited("1.2.3.4") is False
    assert cura.is_rate_limited("1.2.3.4") is True


def test_the_window_slides(cura, clock):
    for _ in range(cura.RATE_LIMIT):
        cura.is_rate_limited("1.2.3.4")
    assert cura.is_rate_limited("1.2.3.4") is True

    clock["t"] += 61
    assert cura.is_rate_limited("1.2.3.4") is False


def test_addresses_are_counted_separately(cura, clock):
    for _ in range(cura.RATE_LIMIT):
        cura.is_rate_limited("1.2.3.4")
    assert cura.is_rate_limited("1.2.3.4") is True
    assert cura.is_rate_limited("5.6.7.8") is False
