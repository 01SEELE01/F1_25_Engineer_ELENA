"""Offline tests for ProactiveAlertMonitor (alerts.py)."""

from __future__ import annotations

import alerts
from alerts import ProactiveAlertMonitor
from telemetry_client import AlertSnapshot


def _make_snap(*, fl_wing: int = 0, fr_wing: int = 0, floor: int = 0) -> AlertSnapshot:
    return AlertSnapshot(
        active=True,
        paused=False,
        track="Melbourne",
        session_type="Race",
        fl_wing_damage=fl_wing,
        fr_wing_damage=fr_wing,
        floor_damage=floor,
    )


def test_damage_during_cooldown_is_still_announced(monkeypatch) -> None:
    """Wing damage increasing during cooldown must be announced once cooldown expires."""
    clock = {"now": 100.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])

    monitor = ProactiveAlertMonitor(cooldown_sec=60.0)

    # t=100: initial 10% wing damage fires alert and establishes 60s cooldown
    urgent_1, normal_1 = monitor.evaluate_categorized(_make_snap(fl_wing=10))
    assert urgent_1 == []
    assert len(normal_1) == 1
    assert "10%" in normal_1[0]

    # t=120: damage escalates to 45% during cooldown -> suppressed, baseline preserved
    clock["now"] = 120.0
    urgent_2, normal_2 = monitor.evaluate_categorized(_make_snap(fl_wing=45))
    assert urgent_2 == []
    assert normal_2 == []
    assert monitor._prev_fl_wing == 10

    # t=200: cooldown expired, damage remains 45% -> must announce 45%
    clock["now"] = 200.0
    urgent_3, normal_3 = monitor.evaluate_categorized(_make_snap(fl_wing=45))
    assert urgent_3 == []
    assert len(normal_3) == 1
    assert "45%" in normal_3[0]
    assert monitor._prev_fl_wing == 45

    # t=270: no additional damage -> no duplicate announcement
    clock["now"] = 270.0
    urgent_4, normal_4 = monitor.evaluate_categorized(_make_snap(fl_wing=45))
    assert urgent_4 == []
    assert normal_4 == []


def test_damage_baseline_resets_after_repair(monkeypatch) -> None:
    """When damage drops back to 0 (e.g. pit repair), baseline resets so new damage triggers."""
    clock = {"now": 100.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])

    monitor = ProactiveAlertMonitor(cooldown_sec=60.0)
    _, normal_1 = monitor.evaluate_categorized(_make_snap(fr_wing=20))
    assert len(normal_1) == 1 and "20%" in normal_1[0]

    # Repaired in pits -> no damage detected -> baseline updates to 0
    clock["now"] = 130.0
    _, normal_repair = monitor.evaluate_categorized(_make_snap(fr_wing=0))
    assert normal_repair == []
    assert monitor._prev_fr_wing == 0

    # New 12% damage after cooldown expires -> announced
    clock["now"] = 200.0
    _, normal_2 = monitor.evaluate_categorized(_make_snap(fr_wing=12))
    assert len(normal_2) == 1
    assert "12%" in normal_2[0]
