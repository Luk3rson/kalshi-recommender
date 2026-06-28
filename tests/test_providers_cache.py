"""Unit tests for the shared TTL cache and phase-aware TTL/polling config."""

from __future__ import annotations

import providers.cache as cache_mod
from providers.cache import PollingConfig, ProviderTTLConfig, TTLCache


def test_ttl_cache_get_set_roundtrip():
    cache: TTLCache[int] = TTLCache()
    assert cache.get("k") is None
    cache.set("k", 42, ttl_seconds=100)
    assert cache.get("k") == 42


def test_ttl_cache_expires(monkeypatch):
    now = {"t": 1_000.0}
    monkeypatch.setattr(cache_mod.time, "time", lambda: now["t"])
    cache: TTLCache[str] = TTLCache()
    cache.set("k", "v", ttl_seconds=30)
    assert cache.get("k") == "v"
    now["t"] += 31
    assert cache.get("k") is None
    # Expired entry is evicted, not just hidden.
    assert "k" not in cache._items


def test_ttl_cache_clear():
    cache: TTLCache[int] = TTLCache()
    cache.set("a", 1, ttl_seconds=100)
    cache.set("b", 2, ttl_seconds=100)
    cache.clear()
    assert cache.get("a") is None
    assert cache.get("b") is None


def test_ttl_for_status_phases():
    cfg = ProviderTTLConfig()
    assert cfg.ttl_for_status("FT") == cfg.finished
    assert cfg.ttl_for_status("aet") == cfg.finished
    assert cfg.ttl_for_status("HT") == cfg.halftime
    assert cfg.ttl_for_status("1H") == cfg.live
    assert cfg.ttl_for_status("2h") == cfg.live
    assert cfg.ttl_for_status("NS") == cfg.pre_game
    assert cfg.ttl_for_status(None) == cfg.pre_game


def test_polling_interval_phases():
    cfg = PollingConfig()
    assert cfg.interval_for_status("FT") is None  # finished -> stop
    assert cfg.interval_for_status("HT") == cfg.halftime_min_seconds
    assert cfg.interval_for_status("1H", 5) == cfg.kickoff_to_15_seconds
    assert cfg.interval_for_status("1H", 30) == cfg.middle_live_seconds
    assert cfg.interval_for_status("2H", 80) == cfg.late_live_seconds
    assert cfg.interval_for_status("2H", None) == cfg.kickoff_to_15_seconds
    assert cfg.interval_for_status("NS") == cfg.pre_match_min_seconds
