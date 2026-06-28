"""Unit tests for the adaptive polling scheduler."""

from __future__ import annotations

from providers.cache import PollingConfig
from providers.scheduler import AdaptivePoller


class _Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_first_poll_always_fires():
    clock = _Clock()
    poller = AdaptivePoller(clock=clock)
    assert poller.should_poll("m1", "1H", 10) is True


def test_respects_interval_then_fires_when_due():
    clock = _Clock()
    cfg = PollingConfig()
    poller = AdaptivePoller(cfg, clock=clock)

    assert poller.should_poll("m1", "1H", 30) is True  # arms middle_live_seconds
    clock.t += cfg.middle_live_seconds - 1
    assert poller.should_poll("m1", "1H", 30) is False  # not due yet
    clock.t += 1
    assert poller.should_poll("m1", "1H", 30) is True  # now due


def test_finished_match_never_polls_and_clears_state():
    clock = _Clock()
    poller = AdaptivePoller(clock=clock)
    poller.should_poll("m1", "1H", 30)
    assert poller.seconds_until_next("m1") is not None
    assert poller.should_poll("m1", "FT") is False
    assert poller.seconds_until_next("m1") is None


def test_phase_change_applies_new_interval_on_next_arm():
    clock = _Clock()
    cfg = PollingConfig()
    poller = AdaptivePoller(cfg, clock=clock)
    poller.should_poll("m1", "1H", 30)  # arm middle_live_seconds
    clock.t += cfg.middle_live_seconds
    # Due now; firing in the late phase re-arms with the shorter late interval.
    assert poller.should_poll("m1", "2H", 80) is True
    clock.t += cfg.late_live_seconds - 1
    assert poller.should_poll("m1", "2H", 80) is False
    clock.t += 1
    assert poller.should_poll("m1", "2H", 80) is True


def test_seconds_until_next_and_reset():
    clock = _Clock()
    cfg = PollingConfig()
    poller = AdaptivePoller(cfg, clock=clock)
    assert poller.seconds_until_next("m1") is None
    poller.should_poll("m1", "1H", 30)
    assert poller.seconds_until_next("m1") == cfg.middle_live_seconds
    poller.reset("m1")
    assert poller.seconds_until_next("m1") is None
    poller.should_poll("m1", "1H", 30)
    poller.should_poll("m2", "1H", 30)
    poller.reset()
    assert poller.seconds_until_next("m1") is None
    assert poller.seconds_until_next("m2") is None
