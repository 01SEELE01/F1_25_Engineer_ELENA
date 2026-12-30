"""Offline regression tests for typed state.py, exact MCP/dict parsing, and 24-slot packet stride."""

from __future__ import annotations

import ast
from pathlib import Path
import struct

import pytest

import alerts
from alerts import ProactiveAlertMonitor
import state
from state import AlertSnapshot, Damage, RaceState, SafetyCar, Session, merge_race_states
from telemetry_client import (
    F125UDPListener,
    _HEADER_STRUCT,
    _STATUS_STRUCT,
    _infer_array_stride,
    parse_mcp_payload,
    state_from_dict,
)


# ---------------------------------------------------------------------------
# 1. Architectural Purity of state.py (stdlib-only, zero app/IO imports)
# ---------------------------------------------------------------------------


def test_state_module_is_pure_stdlib_with_zero_app_imports() -> None:
    src = Path(state.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported <= {"__future__", "dataclasses", "enum", "typing"}
    assert "main" not in imported
    assert "telemetry_client" not in imported


# ---------------------------------------------------------------------------
# 2. Session.from_udp & Session.from_name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "type_id,expected",
    [
        (0, Session.UNKNOWN),
        (1, Session.PRACTICE),
        (2, Session.PRACTICE),
        (3, Session.PRACTICE),
        (4, Session.PRACTICE),
        (5, Session.QUALIFYING),
        (6, Session.QUALIFYING),
        (7, Session.QUALIFYING),
        (8, Session.QUALIFYING),
        (9, Session.QUALIFYING),
        (10, Session.QUALIFYING),
        (11, Session.QUALIFYING),
        (12, Session.QUALIFYING),
        (13, Session.QUALIFYING),
        (14, Session.QUALIFYING),
        (15, Session.RACE),
        (16, Session.RACE),
        (17, Session.RACE),
        (18, Session.TIME_TRIAL),
        (19, Session.UNKNOWN),
        (-1, Session.UNKNOWN),
        (99, Session.UNKNOWN),
    ],
)
def test_session_from_udp_all_ids(type_id: int, expected: Session) -> None:
    assert Session.from_udp(type_id) is expected


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Q1", Session.QUALIFYING),
        ("Q2", Session.QUALIFYING),
        ("Q3", Session.QUALIFYING),
        ("Short Q", Session.QUALIFYING),
        ("OSQ", Session.QUALIFYING),
        ("Sprint Shootout", Session.QUALIFYING),
        ("Sprint Shootout 2", Session.QUALIFYING),
        ("Qualifying", Session.QUALIFYING),
        ("Sprint Qualifying", Session.QUALIFYING),
        ("P1", Session.PRACTICE),
        ("P2", Session.PRACTICE),
        ("P3", Session.PRACTICE),
        ("Short P", Session.PRACTICE),
        ("Practice 1", Session.PRACTICE),
        ("Race", Session.RACE),
        ("race", Session.RACE),
        ("Grand Prix Race", Session.RACE),
        ("Sprint", Session.RACE),
        ("Sprint Race", Session.RACE),
        ("Time Trial", Session.TIME_TRIAL),
        ("TT", Session.TIME_TRIAL),
        ("time_trial", Session.TIME_TRIAL),
        ("18", Session.TIME_TRIAL),
        ("", Session.UNKNOWN),
        ("Unknown", Session.UNKNOWN),
        ("Menu", Session.UNKNOWN),
    ],
)
def test_session_from_name_single_source_of_truth(name: str, expected: Session) -> None:
    assert Session.from_name(name) is expected


# ---------------------------------------------------------------------------
# 3. Damage & RaceState None vs 0 Semantics + Alert Baseline Protection
# ---------------------------------------------------------------------------


def test_merge_race_states_none_does_not_overwrite_reported_damage() -> None:
    existing = RaceState(
        session=Session.RACE,
        session_name="Race",
        track="Melbourne",
        active=True,
        damage=Damage(wing_fl=15, wing_fr=0, floor=10),
        tyre_wear={"FL": 35.0, "FR": 34.0, "RL": 30.0, "RR": 31.0},
    )
    partial = RaceState(
        active=True,
        track="Melbourne",
        damage=Damage(wing_fl=None, wing_fr=None, floor=None),
        tyre_wear=None,
    )
    merged = merge_race_states(partial, existing)
    assert merged.damage == Damage(wing_fl=15, wing_fr=0, floor=10)
    assert merged.tyre_wear == {"FL": 35.0, "FR": 34.0, "RL": 30.0, "RR": 31.0}

    # Explicit 0% (pit repair) DOES overwrite previous 15% damage
    repaired = RaceState(active=True, damage=Damage(wing_fl=0, wing_fr=None, floor=None))
    merged_repair = merge_race_states(repaired, existing)
    assert merged_repair.damage == Damage(wing_fl=0, wing_fr=0, floor=10)


def test_alert_monitor_ignores_none_damage_without_resetting_baseline(monkeypatch) -> None:
    clock = {"now": 100.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])
    mon = ProactiveAlertMonitor(cooldown_sec=60.0)

    # Report 15% FL wing damage -> announces and sets baseline to 15
    _, n1 = mon.evaluate_categorized(AlertSnapshot(active=True, fl_wing_damage=15))
    assert len(n1) == 1 and "15%" in n1[0]
    assert mon._prev_fl_wing == 15

    # Partial update with fl_wing_damage=None -> must NOT reset baseline to 0
    clock["now"] = 130.0
    _, n_partial = mon.evaluate_categorized(AlertSnapshot(active=True, fl_wing_damage=None))
    assert n_partial == []
    assert mon._prev_fl_wing == 15

    # After cooldown expires, unchanged 15% must NOT falsely re-announce
    clock["now"] = 200.0
    _, n_same = mon.evaluate_categorized(AlertSnapshot(active=True, fl_wing_damage=15))
    assert n_same == []
    assert mon._prev_fl_wing == 15


# ---------------------------------------------------------------------------
# 4. Exact MCP / Dict Parser Regressions (Zero Substring Key-Guessing)
# ---------------------------------------------------------------------------


def test_mcp_parser_ignores_period_count_keys_for_red_flag_and_safety_car() -> None:
    payload = {
        "session_info": {
            "track": "Spa",
            "session_type": "Race",
            "num_red_flag_periods": 1,
            "num_safety_car_periods": 1,
            "num_virtual_safety_car_periods": 2,
        }
    }
    rs = parse_mcp_payload(payload)
    assert rs.track == "Spa"
    assert rs.session is Session.RACE
    assert rs.red_flag is None
    assert rs.safety_car is None
    assert rs.damage == Damage(wing_fl=None, wing_fr=None, floor=None)

    snap = rs.to_alert_snapshot()
    assert snap.red_flag is False
    assert snap.safety_car == SafetyCar.NONE.value
    assert snap.fl_wing_damage is None
    assert snap.fr_wing_damage is None
    assert snap.floor_damage is None


def test_mcp_parser_recognizes_both_app_snapshot_and_png_keys() -> None:
    app_snapshot = {
        "track": "Melbourne",
        "session_type": "Q2",
        "formula": "F2",
        "has_ers": False,
        "damage": {"fl_wing_pct": 18, "fr_wing_pct": 5, "floor_pct": 12},
        "tyres": {"wear_pct": {"FL": 42.5, "FR": 40.0, "RL": 31.0, "RR": 32.0}},
        "safety_car": "VSC",
        "red_flag": False,
    }
    rs = state_from_dict(app_snapshot)
    assert rs.session is Session.QUALIFYING
    assert rs.formula == "F2"
    assert rs.has_ers is False
    assert rs.safety_car is SafetyCar.VSC
    assert rs.red_flag is False
    assert rs.damage == Damage(wing_fl=18, wing_fr=5, floor=12)
    assert rs.tyre_wear == {"FL": 42.5, "FR": 40.0, "RL": 31.0, "RR": 32.0}

    snap = rs.to_alert_snapshot()
    assert snap.fl_wing_damage == 18
    assert snap.fr_wing_damage == 5
    assert snap.floor_damage == 12
    assert snap.tyre_wear == {"FL": 42.5, "FR": 40.0, "RL": 31.0, "RR": 32.0}

    # Nested Pits n' Giggles style payload with partial damage leaves missing parts as None
    png_payload = {
        "session": {"safety_car_status": "FULL_SC"},
        "car_damage": {"front_left_wing_damage": 20},
    }
    rs_png = parse_mcp_payload(png_payload)
    assert rs_png.safety_car is SafetyCar.FULL_SC
    assert rs_png.damage == Damage(wing_fl=20, wing_fr=None, floor=None)


# ---------------------------------------------------------------------------
# 5. 24-Slot Car-Status Packet Stride Regression
# ---------------------------------------------------------------------------


def test_infer_array_stride_decodes_24_slot_car_status_packet_correctly() -> None:
    # 24 * 55 = 1320 bytes body (+ 29 byte header = 1349) MUST resolve to (24, 55), NOT (22, 60)
    assert _infer_array_stride(29 + 24 * 55, 29, 0, _STATUS_STRUCT.size) == (24, 55)
    assert _infer_array_stride(29 + 24 * 55, 29, 0, _STATUS_STRUCT.size, expected_stride=55) == (24, 55)

    # Standard 22-car F1 25 car-status packet (22 * 55 = 1210 bytes body) still resolves to (22, 55)
    assert _infer_array_stride(29 + 22 * 55, 29, 0, _STATUS_STRUCT.size, expected_stride=55) == (22, 55)

    # End-to-end parse of a 24-car Packet 7 with player at slot index 23
    hdr = _HEADER_STRUCT.pack(2025, 25, 1, 0, 1, 7, 123456, 10.0, 1, 1, 23, 255)
    entries = bytearray(24 * _STATUS_STRUCT.size)
    for idx in range(24):
        fuel_val = 42.5 if idx == 23 else 10.0
        comp = 18 if idx == 23 else 16  # Hard for slot 23, Soft for others
        packed = _STATUS_STRUCT.pack(
            0, 0, 1, 56, 0,
            fuel_val, 110.0, 2.5, 13000, 3500, 8,
            0, 0, comp, comp, 4, 0,
            0.0, 0.0, 3_000_000.0, 1, 0.0, 0.0, 0.0, 0,
        )
        entries[idx * 55 : (idx + 1) * 55] = packed

    udp = F125UDPListener()
    udp._handle_packet(hdr + bytes(entries))
    assert len(udp._cars) == 24
    assert udp.state["tyres"]["compound"] == "Hard"
    assert udp.state["fuel"]["kg"] == 42.5
    assert udp.state["ers"]["battery_pct"] == 75.0
