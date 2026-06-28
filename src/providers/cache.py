"""Shared cache and polling helpers for external sports providers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ProviderTTLConfig:
    pre_game: int = 300
    halftime: int = 120
    live: int = 30
    finished: int = 24 * 60 * 60

    def ttl_for_status(self, status: str | None) -> int:
        code = (status or "").upper()
        if code in {"FT", "AET", "PEN"}:
            return self.finished
        if code == "HT":
            return self.halftime
        if code in {"1H", "2H", "ET", "BT", "P", "LIVE"}:
            return self.live
        return self.pre_game


@dataclass(frozen=True)
class PollingConfig:
    pre_match_min_seconds: int = 300
    pre_match_max_seconds: int = 600
    kickoff_to_15_seconds: int = 60
    middle_live_seconds: int = 30
    late_live_seconds: int = 15
    halftime_min_seconds: int = 120
    halftime_max_seconds: int = 300

    def interval_for_status(
        self, status: str | None, elapsed_minutes: int | None = None
    ) -> int | None:
        code = (status or "").upper()
        if code in {"FT", "AET", "PEN"}:
            return None
        if code == "HT":
            return self.halftime_min_seconds
        if code in {"1H", "2H", "ET", "BT", "P", "LIVE"}:
            elapsed = elapsed_minutes or 0
            if elapsed < 15:
                return self.kickoff_to_15_seconds
            if elapsed >= 75:
                return self.late_live_seconds
            return self.middle_live_seconds
        return self.pre_match_min_seconds


class TTLCache(Generic[T]):
    """Small thread-safe in-memory TTL cache."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[float, T]] = {}
        self._lock = Lock()

    def get(self, key: str) -> T | None:
        now = time.time()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= now:
                self._items.pop(key, None)
                return None
            return value

    def set(self, key: str, value: T, ttl_seconds: int) -> None:
        with self._lock:
            self._items[key] = (time.time() + max(0, ttl_seconds), value)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
