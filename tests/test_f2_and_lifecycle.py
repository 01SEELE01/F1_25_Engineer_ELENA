"""Offline regression tests for F2 detection, race lifecycle, aero threshold, and 5-lap sprint guard."""

from __future__ import annotations

import asyncio
import json

import pytest

import alerts
from alerts import ProactiveAlertMonitor
import llm_helpers
import main
from race_models import PitWallModelEngine
from speech import Priority, SpeechArbiter
from telemetry_client import (
    AlertSnapshot,
    F125UDPListener,
    _HEADER_STRUCT,
    _SESSION_PREFIX,
)


def _pack_header(packet_id: int, frame_id: int = 1, session_uid: int = 99999) -> bytes:
    return _HEADER_STRUCT.pack(
        2025, 25, 1, 0, 1, packet_id, session_uid, frame_id * 0.05, frame_id, frame_id, 0, 255
    )


def _build_session_pkt(
    *,
    formula_id: int = 0,
    session_type: int = 15,
    track_id: int = 0,
    total_laps: int = 20,
    session_uid: int = 99999,
) -> bytes:
    hdr = _pack_header(1, frame_id=1, session_uid=session_uid)
    prefix = _SESSION_PREFIX.pack(
        0,           # weather: Clear
        32,          # track_temp
        22,          # air_temp
        total_laps,  # total_laps
        5278,        # track_len
        session_type,# session_type (15=Race)
        track_id,    # track_id (0=Melbourne)
        formula_id,  # m_formula
        1800,        # time_left
        3600,        # duration
        80,          # pit_limit
        0,           # game_paused
        0,           # spectating
        255,         # spectated_idx
        0,           # sli
        0,           # num_zones
    )
    body = bytearray(685 - len(hdr) - len(prefix))
    return hdr + prefix + bytes(body)


def _build_event_pkt(code: str, frame_id: int = 2, session_uid: int = 99999) -> bytes:
    buf = bytearray(45)
    hdr = _pack_header(3, frame_id=frame_id, session_uid=session_uid)
    buf[0 : len(hdr)] = hdr
    buf[29:33] = code.encode("ascii")[:4].ljust(4, b"\x00")
    return bytes(buf)


# ---------------------------------------------------------------------------
# A. F2 Formula Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("formula_id", [2])
def test_f2_formula_ids_detected_with_no_ers(formula_id: int) -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_session_pkt(formula_id=formula_id))
    sess = udp.state["session"]
    assert sess["formula"] == "F2"
    assert sess["has_ers"] is False


@pytest.mark.parametrize(
    "formula_id,expected_name",
    [
        (0, "F1 Modern"),
        (1, "F1 Classic"),
        (3, "F1 Generic"),
        (4, "Beta"),
        (6, "Esports"),
        (8, "F1 World"),
        (9, "F1 Elimination"),
        (13, "F1 26"),
    ],
)
def test_f1_and_other_formula_ids_preserve_ers_enabled(formula_id: int, expected_name: str) -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_session_pkt(formula_id=formula_id))
    sess = udp.state["session"]
    assert sess["formula"] == expected_name
    assert sess["has_ers"] is True


def test_unknown_formula_id_is_safe_and_not_falsely_f2() -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_session_pkt(formula_id=42))
    sess = udp.state["session"]
    assert "Unknown" in sess["formula"]
    assert sess["has_ers"] is True


# ---------------------------------------------------------------------------
# B. F2 ERS Suppression (PitWallModelEngine + Strategy Desk validation)
# ---------------------------------------------------------------------------


def test_f2_models_suppress_ers_and_preserve_non_ers_guidance() -> None:
    eng = PitWallModelEngine()
    eng.configure_session("Melbourne", "Race", 5001, formula="F2", has_ers=False)

    # Direct _model_ers call
    ers_res = eng._model_ers(battery_pct=80.0, gap_behind_s=0.5, is_race=True)
    assert ers_res["status"] == "not_applicable"
    assert ers_res["note"] == "F2 car (no ERS)"
    assert "deploy" not in ers_res["verdict"].lower()
    assert "harvest" not in ers_res["verdict"].lower()

    # Direct _model_overtake_defense call (defending rival at 0.3s -> still defends, zero ERS wording)
    od_defend = eng._model_overtake_defense(
        gaps={"gap_ahead_s": 5.0, "gap_behind_s": 0.3, "gap_behind_spoken": "0.3s (3 tenths)"},
        ers=ers_res,
        tyre_wear={"worst_wear_pct": 25.0},
        track="Melbourne",
        lap=4,
        total_laps=20,
        is_race=True,
        is_tt=False,
    )
    assert od_defend["status"] == "not_applicable"
    assert od_defend["note"] == "F2 car (no ERS)"
    assert od_defend["action"] == "defend"
    assert "ers" not in od_defend["verdict"].lower()
    assert "deploy" not in od_defend["verdict"].lower()
    assert "harvest" not in od_defend["verdict"].lower()

    # Full evaluate() propagates formula, has_ers, and F2 brief cleanly
    full = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=5001,
        formula="F2",
        has_ers=False,
        lap=5,
        total_laps=20,
        position=3,
        gap_ahead_s=0.7,
        gap_behind_s=3.0,
        ers={"battery_pct": 90.0},
        tyres={"compound": "Soft", "wear_pct": {"RL": 20.0, "RR": 20.0, "FL": 22.0, "FR": 21.0}},
    )
    assert full["formula"] == "F2"
    assert full["has_ers"] is False
    assert full["brief"]["ers"] == "F2 car (no ERS)"
    assert full["models"]["ers"]["status"] == "not_applicable"
    assert full["models"]["overtake_defense"]["status"] == "not_applicable"
    assert full["models"]["overtake_defense"]["note"] == "F2 car (no ERS)"
    assert full["models"]["overtake_defense"]["action"] == "overtake"
    assert "ers" not in full["brief"]["overtake_defense"].lower()


def test_f2_strategy_desk_blocks_prohibited_f1_ers_recommendations(monkeypatch) -> None:
    captured_prompts: list[str] = []

    async def _fake_bad_llm(api_key: str, model: str, prompt: str, timeout: float = 12.0) -> str:
        captured_prompts.append(prompt)
        return (
            "Deploy ERS overtake mode on the pit straight. "
            "Shift brake bias back 1% for Turn 1 and box on Lap 14 for Mediums."
        )

    monkeypatch.setattr(llm_helpers, "call_text_model", _fake_bad_llm)

    f2_models = json.dumps({"formula": "F2", "has_ers": False, "brief": {"ers": "F2 car (no ERS)"}})
    result = asyncio.run(
        llm_helpers.consult_strategy_helper(
            api_key="test-key",
            model="gemini-4-hydrogen",
            question="How do I clear P2?",
            pit_wall_models=f2_models,
            parc_ferme=True,
        )
    )

    assert "F2" in captured_prompts[0]
    assert "has_ers=false" in captured_prompts[0]
    assert "ers" not in result.lower()
    assert "deploy" not in result.lower()
    assert "overtake mode" not in result.lower()
    # Valid non-ERS advice is preserved
    assert "brake bias" in result.lower()
    assert "lap 14" in result.lower()

    # Purely prohibited F1 ERS output falls back safely
    async def _fake_pure_ers(api_key: str, model: str, prompt: str, timeout: float = 12.0) -> str:
        return "Switch to ERS hotlap and harvest in sector 2."

    monkeypatch.setattr(llm_helpers, "call_text_model", _fake_pure_ers)
    result2 = asyncio.run(
        llm_helpers.consult_strategy_helper(
            api_key="test-key",
            model="gemini-4-hydrogen",
            question="ERS advice?",
            formula="F2",
            has_ers=False,
        )
    )
    assert "hotlap" not in result2.lower()
    assert "harvest" not in result2.lower()
    assert "no ers" in result2.lower()


# ---------------------------------------------------------------------------
# C. Race Lifecycle Events (SSTA, LGOT, CHQF, SEND)
# ---------------------------------------------------------------------------


def test_race_lifecycle_events_update_state_and_survive_session_packet() -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_session_pkt(formula_id=0, session_type=15))

    # Simulate stale red flag and flashback before SSTA
    udp._red_flag_active = True
    udp._player_flashback_this_lap = True

    udp._handle_packet(_build_event_pkt("SSTA", frame_id=2))
    assert udp._session_ended is False
    assert udp._race_event_seq == 1
    assert udp._last_lifecycle_event == "SSTA"
    assert udp._red_flag_active is False
    assert udp._player_flashback_this_lap is False
    assert udp.state["session"]["session_ended"] is False

    udp._handle_packet(_build_event_pkt("LGOT", frame_id=3))
    assert udp._session_ended is False
    assert udp._race_event_seq == 2
    assert udp._last_lifecycle_event == "LGOT"

    udp._handle_packet(_build_event_pkt("CHQF", frame_id=4))
    assert udp._session_ended is True
    assert udp._race_event_seq == 3
    assert udp._last_lifecycle_event == "CHQF"
    assert udp.state["session"]["session_ended"] is True

    # Subsequent Session packet must NOT overwrite session_ended back to False
    udp._last_pkt_ts[1] = 0.0
    udp._handle_packet(_build_session_pkt(formula_id=2, session_type=15))
    assert udp.state["session"]["session_ended"] is True
    assert udp.state["session"]["formula"] == "F2"
    assert udp.state["session"]["has_ers"] is False

    # AlertSnapshot propagates session_ended=True
    snap = udp.get_alert_snapshot()
    assert snap is not None
    assert snap.session_ended is True

    udp._handle_packet(_build_event_pkt("SEND", frame_id=5))
    assert udp._session_ended is True
    assert udp._race_event_seq == 4
    assert udp._last_lifecycle_event == "SEND"

    # New session start resets session_ended cleanly
    udp._handle_packet(_build_event_pkt("SSTA", frame_id=6))
    assert udp._session_ended is False
    assert udp._race_event_seq == 5
    assert udp._last_lifecycle_event == "SSTA"
    assert udp.get_alert_snapshot().session_ended is False


# ---------------------------------------------------------------------------
# D. Post-Race Alert Suppression
# ---------------------------------------------------------------------------


def test_post_race_alerts_suppressed_and_rearmed_on_new_session(monkeypatch) -> None:
    clock = {"now": 100.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])

    mon = ProactiveAlertMonitor(cooldown_sec=60.0)

    # Active race baseline
    u0, n0 = mon.evaluate_categorized(
        AlertSnapshot(active=True, track="Melbourne", session_type="Race", weather="Clear", session_ended=False)
    )
    assert u0 == [] and n0 == []

    # After CHQF/SEND (session_ended=True): post-race spikes must produce ZERO alerts
    clock["now"] = 120.0
    u_end, n_end = mon.evaluate_categorized(
        AlertSnapshot(
            active=True,
            track="Melbourne",
            session_type="Race",
            weather="Heavy Rain",
            incoming_rain_pct=90,
            fl_wing_damage=45,
            fr_wing_damage=35,
            floor_damage=30,
            tyre_wear={"RL": 80.0, "RR": 78.0, "FL": 82.0, "FR": 79.0},
            safety_car="FULL_SC",
            red_flag=True,
            session_ended=True,
        )
    )
    assert u_end == []
    assert n_end == []

    # New session via SSTA/LGOT (session_ended=False): alerts work normally again
    clock["now"] = 200.0
    u_new, n_new = mon.evaluate_categorized(
        AlertSnapshot(
            active=True,
            track="Melbourne",
            session_type="Race",
            weather="Clear",
            fl_wing_damage=20,
            session_ended=False,
        )
    )
    assert u_new == []
    assert len(n_new) == 1
    assert "[RACE ALERT]" in n_new[0]
    assert "20%" in n_new[0]


# ---------------------------------------------------------------------------
# E. Duplicate Race-End Prevention & Namespace Cleanup
# ---------------------------------------------------------------------------


def test_single_race_end_cue_on_chqf_then_send_and_clears_race_queue() -> None:
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send)
    # Pre-load stale race:* cues and an unrelated ui:* cue
    arbiter.submit("Battle ahead", Priority.ALERT, ttl_s=10.0, key="race:battle")
    arbiter.submit("Wing damage 15%", Priority.ALERT, ttl_s=30.0, key="race:aero_damage")
    arbiter.submit("Radio check", Priority.DRIVER, ttl_s=15.0, key="ui:radio_test")

    # CHQF: False -> True submits exactly one CHATTER sign-off and clears race:* cues
    prev = main.handle_race_lifecycle_transition(
        arbiter, prev_session_ended=False, session_ended=True, session_type="Race", position=2
    )
    assert prev is True
    keys_after_chqf = [c.key for c in arbiter.queue]
    assert "race:battle" not in keys_after_chqf
    assert "race:aero_damage" not in keys_after_chqf
    assert "ui:radio_test" in keys_after_chqf
    assert keys_after_chqf.count("race:session_end") == 1
    end_cue = next(c for c in arbiter.queue if c.key == "race:session_end")
    assert end_cue.priority == Priority.CHATTER
    assert "P2" in end_cue.text

    # Dispatch the sign-off so queue no longer holds it
    asyncio.run(arbiter.pump())  # dispatches ui:radio_test (DRIVER)
    arbiter.turn_finished()
    asyncio.run(arbiter.pump())  # dispatches race:session_end (CHATTER)
    arbiter.turn_finished()
    assert len([s for s in sent if "[SESSION END]" in s]) == 1

    # SEND arrives right after CHQF (True -> True): must NOT submit a second sign-off
    prev = main.handle_race_lifecycle_transition(
        arbiter, prev_session_ended=prev, session_ended=True, session_type="Race", position=2
    )
    assert prev is True
    assert arbiter.queue == []

    # Next SSTA/LGOT resets False -> subsequent Race finish re-arms and fires once
    prev = main.handle_race_lifecycle_transition(
        arbiter, prev_session_ended=prev, session_ended=False, session_type="Race", position=1
    )
    assert prev is False
    prev = main.handle_race_lifecycle_transition(
        arbiter, prev_session_ended=prev, session_ended=True, session_type="Race", position=1
    )
    assert prev is True
    assert [c.key for c in arbiter.queue] == ["race:session_end"]


def test_non_race_session_end_does_not_submit_race_signoff() -> None:
    async def _send(text: str) -> None:
        pass

    arbiter = SpeechArbiter(_send)
    prev = main.handle_race_lifecycle_transition(
        arbiter, prev_session_ended=False, session_ended=True, session_type="Practice 1", position=1
    )
    assert prev is True
    assert arbiter.queue == []


# ---------------------------------------------------------------------------
# F. Minor Aero-Damage Threshold (<10% suppressed, >=10% announced)
# ---------------------------------------------------------------------------


def test_minor_aero_damage_below_10_pct_suppressed_and_10_pct_announced(monkeypatch) -> None:
    clock = {"now": 100.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])

    mon = ProactiveAlertMonitor(cooldown_sec=60.0)

    # 5%, 8%, 9% minor damage must NOT trigger an alert
    for minor in (5, 8, 9):
        clock["now"] += 1.0
        _, normal = mon.evaluate_categorized(
            AlertSnapshot(active=True, track="Melbourne", session_type="Race", fl_wing_damage=minor, floor_damage=minor)
        )
        assert normal == []

    # Reaching 10% triggers alert
    clock["now"] += 1.0
    _, normal_10 = mon.evaluate_categorized(
        AlertSnapshot(active=True, track="Melbourne", session_type="Race", fl_wing_damage=10)
    )
    assert len(normal_10) == 1
    assert "10%" in normal_10[0]

    # Small +2% bump after cooldown does not spam; +6% escalation (16%) announces
    clock["now"] += 70.0
    _, normal_12 = mon.evaluate_categorized(
        AlertSnapshot(active=True, track="Melbourne", session_type="Race", fl_wing_damage=12)
    )
    assert normal_12 == []

    clock["now"] += 1.0
    _, normal_16 = mon.evaluate_categorized(
        AlertSnapshot(active=True, track="Melbourne", session_type="Race", fl_wing_damage=16)
    )
    assert len(normal_16) == 1
    assert "16%" in normal_16[0]


# ---------------------------------------------------------------------------
# G. Five-Lap Sprint Pit Guard
# ---------------------------------------------------------------------------


def test_five_lap_sprint_disables_discretionary_pit_stops_on_healthy_tyres() -> None:
    eng = PitWallModelEngine()
    res = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=7001,
        lap=2,
        total_laps=5,
        laps_remaining=3,
        position=4,
        gap_ahead_s=1.5,
        tyres={"compound": "Soft", "age_laps": 2, "wear_pct": {"RL": 34.0, "RR": 33.0, "FL": 36.0, "FR": 35.0}},
        damage={"fl_wing_pct": 12, "fr_wing_pct": 0, "floor_pct": 0},
        pit_window={"rejoin_pos": 6},
    )
    ps = res["models"]["pit_strategy"]
    assert ps["box_allowed"] is False
    assert ps["action"] == "stay_out"
    assert ps["undercut_feasible"] is False


def test_five_lap_sprint_still_allows_box_for_puncture_severe_aero_and_critical_wear() -> None:
    eng = PitWallModelEngine()

    # 1. Puncture (>= 85% wear)
    res_puncture = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=7002,
        lap=2,
        total_laps=5,
        laps_remaining=3,
        position=4,
        tyres={"compound": "Soft", "age_laps": 2, "wear_pct": {"RL": 20.0, "RR": 20.0, "FL": 86.0, "FR": 20.0}},
    )
    assert res_puncture["models"]["pit_strategy"]["box_allowed"] is True
    assert res_puncture["models"]["pit_strategy"]["action"] == "box_repair"

    # 2. Severe aero damage (>= 30%, even with <=2 laps remaining)
    res_aero = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=7003,
        lap=4,
        total_laps=5,
        laps_remaining=1,
        position=4,
        tyres={"compound": "Soft", "age_laps": 4, "wear_pct": {"RL": 20.0, "RR": 20.0, "FL": 22.0, "FR": 21.0}},
        damage={"fl_wing_pct": 30, "fr_wing_pct": 0, "floor_pct": 0},
    )
    assert res_aero["models"]["pit_strategy"]["box_allowed"] is True
    assert res_aero["models"]["pit_strategy"]["action"] == "box_repair"

    # 3. Critical tyre wear at cliff (>= 65%)
    res_cliff = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=7004,
        lap=2,
        total_laps=5,
        laps_remaining=3,
        position=4,
        tyres={"compound": "Soft", "age_laps": 2, "wear_pct": {"RL": 66.0, "RR": 62.0, "FL": 64.0, "FR": 61.0}},
    )
    assert res_cliff["models"]["pit_strategy"]["box_allowed"] is True
    assert res_cliff["models"]["pit_strategy"]["action"] == "box_wear"


def test_standard_length_race_retains_normal_undercut_strategy() -> None:
    eng = PitWallModelEngine()
    res = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=7005,
        lap=12,
        total_laps=20,
        laps_remaining=8,
        position=4,
        gap_ahead_s=1.6,
        tyres={"compound": "Medium", "age_laps": 11, "wear_pct": {"RL": 36.0, "RR": 35.0, "FL": 38.0, "FR": 37.0}},
        pit_window={"rejoin_pos": 6},
    )
    ps = res["models"]["pit_strategy"]
    assert ps["box_allowed"] is True
    assert ps["action"] == "undercut"
