"""Adaptive polling scheduler for external sports providers.

The Streamlit app is rerun-driven rather than thread-driven, so this scheduler
is a small, deterministic "is it time to refresh this match yet?" helper keyed by
match id. Intervals adapt to match phase via :class:`~providers.cache.PollingConfig`:

    pre-match      : every 5-10 minutes
    kickoff-15'    : every 60 seconds
    15'-75'        : every 30 seconds
    75'-full time  : every 15 seconds
    halftime       : every 2-5 minutes
    finished       : stop polling

All intervals are configurable through ``PollingConfig``. The clock is injectable
so the scheduler is fully testable without sleeping.
"""

from __future__ import annotations

import time
from typing import Callable

from providers.cache import PollingConfig


class AdaptivePoller:
    """Decides when each match should next be refreshed based on its phase."""

    def __init__(
        self,
        config: PollingConfig | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or PollingConfig()
        self._clock = clock
        self._next_due: dict[str, float] = {}

    def interval(
        self, status: str | None, elapsed_minutes: int | None = None
    ) -> int | None:
        """Return the polling interval (seconds) for a phase, or ``None`` to stop."""
        return self.config.interval_for_status(status, elapsed_minutes)

    def should_poll(
        self, key: str, status: str | None, elapsed_minutes: int | None = None
    ) -> bool:
        """Return True when ``key`` is due for a refresh and arm the next slot.

        Finished matches never poll. The first call for a key always polls.
        """
        interval = self.interval(status, elapsed_minutes)
        if interval is None:
            self._next_due.pop(key, None)
            return False
        now = self._clock()
        due = self._next_due.get(key)
        if due is None or now >= due:
            self._next_due[key] = now + interval
            return True
        return False

    def seconds_until_next(self, key: str) -> float | None:
        """Seconds until ``key`` is due again, or ``None`` if it has never polled."""
        due = self._next_due.get(key)
        if due is None:
            return None
        return max(0.0, due - self._clock())

    def reset(self, key: str | None = None) -> None:
        """Forget scheduling state for one key, or all keys when ``key`` is None."""
        if key is None:
            self._next_due.clear()
        else:
            self._next_due.pop(key, None)
