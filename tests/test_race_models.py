"""Offline tests for PitWallModelEngine (race_models.py)."""

from __future__ import annotations

from race_models import PitWallModelEngine, self_test_race_models


def test_case_insensitive_session_name_preserves_fuel_and_wear_history() -> None:
    """Passing 'race' after 'Race' must preserve fuel burn and tyre wear history."""
    eng = PitWallModelEngine()

    # Lap 1 & Lap 2 under "Race" establish rolling fuel burn (1.7 kg/lap) and wear rate (4.0%/lap)
    eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=42,
        lap=1,
        total_laps=58,
        fuel={"kg": 80.0, "margin_laps": 1.0},
        tyres={"compound": "Medium", "age_laps": 1, "wear_pct": {"RL": 4.0, "RR": 4.0, "FL": 5.0, "FR": 4.5}},
    )
    eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=42,
        lap=2,
        total_laps=58,
        fuel={"kg": 78.3, "margin_laps": 1.0},
        tyres={"compound": "Medium", "age_laps": 2, "wear_pct": {"RL": 8.0, "RR": 8.0, "FL": 9.0, "FR": 8.5}},
    )

    assert len(eng._fuel_burns) == 1
    assert abs(eng._fuel_burns[0] - 1.7) < 0.01
    assert len(eng._wear_rates_by_wheel["FL"]) == 1
    assert abs(eng._wear_rates_by_wheel["FL"][0] - 4.0) < 0.01

    # Lap 3 with lowercase "race" and Lap 4 with whitespace "  RACE  " must NOT reset history
    res3 = eng.evaluate(
        track="Melbourne",
        session_type="race",
        session_uid=42,
        lap=3,
        total_laps=58,
        fuel={"kg": 76.6, "margin_laps": 0.95},
        tyres={"compound": "Medium", "age_laps": 3, "wear_pct": {"RL": 12.0, "RR": 12.0, "FL": 13.0, "FR": 12.5}},
    )
    res4 = eng.evaluate(
        track="Melbourne",
        session_type="  RACE  ",
        session_uid=42,
        lap=4,
        total_laps=58,
        fuel={"kg": 74.9, "margin_laps": 0.90},
        tyres={"compound": "Medium", "age_laps": 4, "wear_pct": {"RL": 16.0, "RR": 16.0, "FL": 17.0, "FR": 16.5}},
    )

    assert len(eng._fuel_burns) == 3
    assert len(eng._wear_rates_by_wheel["FL"]) == 3
    assert res3["models"]["fuel"]["burn_source"] == "measured"
    assert abs(res4["models"]["fuel"]["kg_per_lap"] - 1.7) < 0.01
    assert abs(res4["models"]["tyre_wear"]["worst_rate_pct_per_lap"] - 4.0) < 0.01


def test_genuine_session_transition_resets_history() -> None:
    """Changing from Race to Qualifying (or a new track/UID) must still reset history."""
    eng = PitWallModelEngine()

    eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=100,
        lap=1,
        total_laps=58,
        fuel={"kg": 80.0, "margin_laps": 1.0},
        tyres={"compound": "Medium", "age_laps": 1, "wear_pct": {"RL": 4.0, "RR": 4.0, "FL": 5.0, "FR": 4.5}},
    )
    eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=100,
        lap=2,
        total_laps=58,
        fuel={"kg": 78.2, "margin_laps": 1.0},
        tyres={"compound": "Medium", "age_laps": 2, "wear_pct": {"RL": 8.0, "RR": 8.0, "FL": 9.0, "FR": 8.5}},
    )
    assert len(eng._fuel_burns) == 1
    assert len(eng._wear_rates_by_wheel["FL"]) == 1

    # Genuine transition to Qualifying resets rolling history
    eng.configure_session("Melbourne", "Qualifying", 100)
    assert eng._fuel_burns == []
    assert all(len(v) == 0 for v in eng._wear_rates_by_wheel.values())
    assert eng._last_lap_seen == 0


def test_existing_self_test_race_models_passes() -> None:
    ok, msg = self_test_race_models()
    assert ok is True, msg
