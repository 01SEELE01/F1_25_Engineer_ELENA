"""Offline regression suite for Wave 1 — Core F1 25 Racecraft (v0.3.0 Early Beta).

Covers:
  1. Official EA F1 25 formula map & actual tyre compound decoding (incl. C6).
  2. Packet 3 racecraft events (DRSE, DRSD, PENA, RTMT, TMPT, FTLP, DTSV, SGSV)
     with real binary decoding, truncation guards, suppression rules, and SpeechArbiter routing.
  3. Packet 1 MarshalZone yellow/blue flags, Packet 7 blue flag fusion, and lead-player speed units.
  4. Packet 10 tyre blistering, mechanical faults, F2 ERS fault suppression, and race models.
  5. Version synchronization (0.3.0-beta / v0.3.0 (Early Beta)).
"""

from __future__ import annotations

import asyncio
import struct

import pytest

import alerts
from alerts import ProactiveAlertMonitor
import config
from live.session import RaceEventDispatcher, _alert_cue_key
from race_models import PitWallModelEngine
from speech import Priority, SpeechArbiter
from state import AlertSnapshot, Damage, RaceState, Session, merge_race_states
from telemetry_client import (
    F125UDPListener,
    _DAMAGE_PREFIX,
    _DAMAGE_PREFIX_LEGACY,
    _HEADER_STRUCT,
    _LAP_PREFIX,
    _MARSHAL_ZONE_STRUCT,
    _PARTICIPANT_PREFIX,
    _SESSION_PREFIX,
    _STATUS_STRUCT,
)


# ---------------------------------------------------------------------------
# Binary F1 25 Packet Builders (real wire layouts, zero mocked decoders)
# ---------------------------------------------------------------------------


def _pack_header(
    packet_id: int,
    *,
    packet_format: int = 2025,
    frame_id: int = 1,
    session_uid: int = 20250300,
    player_idx: int = 0,
) -> bytes:
    return _HEADER_STRUCT.pack(
        packet_format,
        packet_format % 100,
        1,
        0,
        1,
        packet_id,
        session_uid,
        frame_id * 0.05,
        frame_id,
        frame_id,
        player_idx,
        255,
    )


def _build_session_packet(
    *,
    packet_format: int = 2025,
    formula_id: int = 0,
    session_type: int = 15,
    track_id: int = 0,
    track_len: int = 5278,
    total_laps: int = 20,
    paused: int = 0,
    marshal_zones: list[tuple[float, int]] | None = None,
    num_zones_override: int | None = None,
    speed_unit_byte: int | None = 1,
    total_len: int = 753,
    sector2_dist: float = 0.0,
    sector3_dist: float = 0.0,
    frame_id: int = 1,
    session_uid: int = 20250300,
) -> bytes:
    zones = marshal_zones or []
    num_zones = len(zones) if num_zones_override is None else num_zones_override
    hdr = _pack_header(1, packet_format=packet_format, frame_id=frame_id, session_uid=session_uid)
    prefix = _SESSION_PREFIX.pack(
        0,            # weather: Clear
        32,           # track_temp
        22,           # air_temp
        total_laps,   # total_laps
        track_len,    # track_len
        session_type, # session_type
        track_id,     # track_id
        formula_id,   # m_formula
        1800,         # time_left
        3600,         # duration
        80,           # pit_limit
        paused,       # game_paused
        0,            # spectating
        255,          # spectated_idx
        0,            # sli
        num_zones,    # num_marshal_zones
    )
    buf = bytearray(max(total_len, len(hdr) + len(prefix)))
    buf[0 : len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(prefix)] = prefix

    for idx, (z_start, z_flag) in enumerate(zones[:21]):
        pos = 48 + idx * _MARSHAL_ZONE_STRUCT.size
        if pos + _MARSHAL_ZONE_STRUCT.size <= len(buf):
            _MARSHAL_ZONE_STRUCT.pack_into(buf, pos, float(z_start), int(z_flag))

    samples_cap = 64 if packet_format >= 2024 else 56
    after_weather = 156 + samples_cap * 8
    speed_offset = after_weather + 33
    if speed_unit_byte is not None and speed_offset < len(buf):
        buf[speed_offset] = int(speed_unit_byte)

    if packet_format >= 2024 and len(buf) >= after_weather + 85 and (sector2_dist > 0 or sector3_dist > 0):
        struct.pack_into("<ff", buf, after_weather + 77, float(sector2_dist), float(sector3_dist))

    return bytes(buf[:total_len])


def _build_status_packet(
    *,
    actual_comp: int = 22,
    visual_comp: int = 16,
    fia_flag: int = 0,
    player_idx: int = 0,
    frame_id: int = 2,
    session_uid: int = 20250300,
) -> bytes:
    hdr = _pack_header(7, frame_id=frame_id, session_uid=session_uid, player_idx=player_idx)
    stride = _STATUS_STRUCT.size
    entries = bytearray(22 * stride)
    for idx in range(22):
        packed = _STATUS_STRUCT.pack(
            0, 0, 1, 56, 0,
            25.0, 110.0, 5.0,
            13500, 4000, 8,
            1, 0,
            actual_comp if idx == player_idx else 18,
            visual_comp if idx == player_idx else 17,
            3,
            fia_flag if idx == player_idx else 0,
            0.0, 0.0,
            3_000_000.0, 1, 0.0, 0.0, 500_000.0,
            0,
        )
        entries[idx * stride : (idx + 1) * stride] = packed
    return hdr + bytes(entries)


def _build_participants_packet(
    roster: dict[int, tuple[int, int, str]],
    *,
    player_idx: int = 0,
    frame_id: int = 3,
    session_uid: int = 20250300,
) -> bytes:
    """roster maps car_idx -> (ai_ctrl, team_id, name)."""
    hdr = _pack_header(4, frame_id=frame_id, session_uid=session_uid, player_idx=player_idx)
    stride = 57
    entries = bytearray(22 * stride)
    for idx in range(22):
        ai_ctrl, team_id, name = roster.get(idx, (1, idx % 10, f"AI_{idx}"))
        name_bytes = name.encode("utf-8")[:32].ljust(32, b"\x00")
        packed = _PARTICIPANT_PREFIX.pack(ai_ctrl, idx, idx, team_id, 0, idx + 1, 0, name_bytes)
        entries[idx * stride : idx * stride + len(packed)] = packed
    return hdr + bytes([22]) + bytes(entries)


def _build_lap_packet(
    positions: dict[int, int],
    *,
    player_idx: int = 0,
    frame_id: int = 4,
    session_uid: int = 20250300,
) -> bytes:
    hdr = _pack_header(2, frame_id=frame_id, session_uid=session_uid, player_idx=player_idx)
    stride = 57
    entries = bytearray(22 * stride)
    for idx in range(22):
        pos = positions.get(idx, idx + 1)
        packed = _LAP_PREFIX.pack(
            85_000, 30_000,
            28_000, 0, 29_000, 0,
            500, 0, 1500, 0,
            1200.0, 6400.0, 0.0,
            pos, 5, 0, 0, 1, 0,
            0, 0, 0, 0, 0, pos, 1, 2,
        )
        entries[idx * stride : idx * stride + len(packed)] = packed
    return hdr + bytes(entries) + b"\x00\x00"


def _build_event_packet(
    code: str,
    payload: bytes = b"",
    *,
    pad_to: int | None = 45,
    player_idx: int = 0,
    frame_id: int = 5,
    session_uid: int = 20250300,
) -> bytes:
    hdr = _pack_header(3, frame_id=frame_id, session_uid=session_uid, player_idx=player_idx)
    raw = hdr + code.encode("ascii")[:4].ljust(4, b"\x00") + payload
    if pad_to is not None and len(raw) < pad_to:
        raw = raw + bytes(pad_to - len(raw))
    return raw


def _build_damage_packet(
    *,
    stride: int = 46,
    wear: tuple[float, float, float, float] = (20.0, 21.0, 22.0, 23.0),
    blisters: tuple[int, int, int, int] = (5, 10, 28, 12),
    fl_wing: int = 10,
    fr_wing: int = 5,
    rear_wing: int = 0,
    floor: int = 8,
    drs_fault: int = 0,
    ers_fault: int = 0,
    gearbox: int = 15,
    engine: int = 20,
    player_idx: int = 0,
    frame_id: int = 6,
    session_uid: int = 20250300,
) -> bytes:
    hdr = _pack_header(10, frame_id=frame_id, session_uid=session_uid, player_idx=player_idx)
    entries = bytearray(22 * stride)
    if stride >= 46:
        packed = _DAMAGE_PREFIX.pack(
            wear[0], wear[1], wear[2], wear[3],
            0, 0, 0, 0,
            0, 0, 0, 0,
            blisters[0], blisters[1], blisters[2], blisters[3],
            fl_wing, fr_wing, rear_wing, floor, 0, 0,
            drs_fault, ers_fault, gearbox, engine,
        )
    else:
        packed = _DAMAGE_PREFIX_LEGACY.pack(
            wear[0], wear[1], wear[2], wear[3],
            0, 0, 0, 0,
            0, 0, 0, 0,
            fl_wing, fr_wing, rear_wing, floor, 0, 0,
            drs_fault, ers_fault, gearbox, engine,
        )
    offset = player_idx * stride
    entries[offset : offset + len(packed)] = packed
    return hdr + bytes(entries)


# ---------------------------------------------------------------------------
# 6.1 Formula Map and Actual Tyre Compound Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "formula_id,expected_name,expected_has_ers",
    [
        (2, "F2", False),
        (8, "F1 World", True),
        (9, "F1 Elimination", True),
        (13, "F1 26", True),
    ],
)
def test_formula_map_and_ers_availability(
    formula_id: int, expected_name: str, expected_has_ers: bool
) -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_session_packet(formula_id=formula_id))
    assert udp.state["session"]["formula"] == expected_name
    assert udp.state["session"]["has_ers"] is expected_has_ers


@pytest.mark.parametrize(
    "actual_comp,visual_comp,expected_actual,expected_visual",
    [
        (22, 16, "C6", "Soft"),
        (16, 16, "C5", "Soft"),
        (12, 20, "F2 Soft", "Soft"),
        (99, 17, "99", "Medium"),
    ],
)
def test_actual_tyre_compound_decoding_and_unknown_safety(
    actual_comp: int, visual_comp: int, expected_actual: str, expected_visual: str
) -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_status_packet(actual_comp=actual_comp, visual_comp=visual_comp))
    assert udp.state["tyres"]["actual_compound"] == expected_actual
    assert udp.state["tyres"]["compound"] == expected_visual


# ---------------------------------------------------------------------------
# 6.2 Packet 3 Racecraft Event Tests
# ---------------------------------------------------------------------------


def test_packet3_drse_and_drsd_all_reasons_and_sc_dedup() -> None:
    clock = {"now": 100.0}
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send, clock=lambda: clock["now"])
    dispatcher = RaceEventDispatcher(clock=lambda: clock["now"])
    udp = F125UDPListener()

    # DRSE
    udp._handle_packet(_build_event_packet("DRSE"))
    keys = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys == ["race:drs"]
    assert len(arbiter.queue) == 1
    cue = arbiter.queue[0]
    assert cue.priority == Priority.ALERT
    assert cue.key == "race:drs"
    assert cue.expires_at == pytest.approx(110.0)
    assert "enabled" in cue.text.lower()

    # DRSD for all reason values 0..3
    expected_reasons = {
        0: "wet track",
        1: "safety car",
        2: "red flag",
        3: "minimum lap not reached",
    }
    for reason_id, reason_sub in expected_reasons.items():
        arbiter.queue.clear()
        udp._handle_packet(_build_event_packet("DRSD", bytes([reason_id])))
        keys = dispatcher.process(
            udp.pop_race_events(),
            arbiter,
            session_type="Race",
            session_ended=False,
            paused=False,
            on_track=True,
        )
        assert keys == ["race:drs"]
        assert len(arbiter.queue) == 1
        assert arbiter.queue[0].priority == Priority.ALERT
        assert arbiter.queue[0].key == "race:drs"
        assert reason_sub in arbiter.queue[0].text.lower()

    # Redundancy suppression: DRSD (Safety Car / Red Flag) suppressed right after SC/RDFL alert
    arbiter.queue.clear()
    dispatcher.note_safety_alert(safety_car=True, red_flag=True)
    udp._handle_packet(_build_event_packet("DRSD", bytes([1])))
    udp._handle_packet(_build_event_packet("DRSD", bytes([2])))
    keys_suppressed = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_suppressed == []
    assert arbiter.queue == []


def test_packet3_pena_player_warning_vs_time_penalty_and_rival_storage() -> None:
    clock = {"now": 200.0}

    async def _noop(text: str) -> None:
        pass

    arbiter = SpeechArbiter(_noop, clock=lambda: clock["now"])
    dispatcher = RaceEventDispatcher(clock=lambda: clock["now"])
    udp = F125UDPListener()
    udp._handle_packet(_build_participants_packet({0: (0, 1, "Driver"), 3: (1, 2, "LECLERC")}))

    # 1. Player track-limits warning (penaltyType=5, infringement=7, time=255)
    warn_payload = struct.pack("<BBBBBBB", 5, 7, 0, 255, 255, 4, 0)
    udp._handle_packet(_build_event_packet("PENA", warn_payload))
    keys = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys == ["race:penalty"]
    cue_w = arbiter.queue[0]
    assert cue_w.priority == Priority.ALERT
    assert cue_w.expires_at == pytest.approx(215.0)
    assert "warning" in cue_w.text.lower()
    assert "time penalty" not in cue_w.text.lower()

    # 2. Player 5-second time penalty (penaltyType=4, infringement=7, time=5)
    arbiter.queue.clear()
    pen5_payload = struct.pack("<BBBBBBB", 4, 7, 0, 255, 5, 6, 0)
    udp._handle_packet(_build_event_packet("PENA", pen5_payload))
    keys = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys == ["race:penalty"]
    assert "5-second time penalty" in arbiter.queue[0].text.lower()

    # 2b. Player drive-through (penaltyType=0) and stop-go (penaltyType=1)
    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("PENA", struct.pack("<BBBBBBB", 0, 10, 0, 255, 255, 7, 0)))
    assert dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    ) == ["race:penalty"]
    assert "drive-through" in arbiter.queue[0].text.lower()

    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("PENA", struct.pack("<BBBBBBB", 1, 3, 0, 255, 10, 8, 0)))
    assert dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    ) == ["race:penalty"]
    assert "10-second stop-go" in arbiter.queue[0].text.lower()

    # 3. Rival/AI penalty stored in telemetry state, NEVER announced proactively
    arbiter.queue.clear()
    ai_payload = struct.pack("<BBBBBBB", 4, 4, 3, 0, 10, 7, 0)
    udp._handle_packet(_build_event_packet("PENA", ai_payload))
    keys_ai = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_ai == []
    assert arbiter.queue == []
    rival_pens = udp.state["events"]["rival_penalties"]
    assert len(rival_pens) == 1
    assert rival_pens[0]["driver"] == "LECLERC"
    assert rival_pens[0]["time_s"] == 10
    assert udp._cars[3]["penalty_time_s"] == 10


def test_packet3_rtmt_ahead_vs_behind_and_tmpt_filtering() -> None:
    clock = {"now": 300.0}

    async def _noop(text: str) -> None:
        pass

    arbiter = SpeechArbiter(_noop, clock=lambda: clock["now"])
    dispatcher = RaceEventDispatcher(clock=lambda: clock["now"])
    udp = F125UDPListener()
    udp._handle_packet(
        _build_participants_packet(
            {
                0: (0, 5, "Driver"),     # Player on team 5
                1: (1, 5, "TEAMMATE"),   # Same team 5
                2: (1, 2, "VERSTAPPEN"), # Rival ahead
                3: (1, 3, "NORRIS"),     # Rival behind
            }
        )
    )
    udp._handle_packet(_build_lap_packet({0: 4, 1: 5, 2: 2, 3: 8}))

    # Rival ahead retires -> announced with name
    udp._handle_packet(_build_event_packet("RTMT", bytes([2])))
    keys_ahead = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_ahead == ["race:retirement"]
    cue_r = arbiter.queue[0]
    assert cue_r.priority == Priority.CHATTER
    assert cue_r.expires_at == pytest.approx(312.0)
    assert "VERSTAPPEN" in cue_r.text

    # Rival behind retires -> NOT announced
    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("RTMT", bytes([3])))
    keys_behind = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_behind == []
    assert arbiter.queue == []

    # TMPT for actual teammate (team 5) -> announced
    udp._handle_packet(_build_event_packet("TMPT", bytes([1])))
    keys_tm = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_tm == ["race:teammate_pit"]
    assert arbiter.queue[0].priority == Priority.CHATTER
    assert "TEAMMATE" in arbiter.queue[0].text

    # TMPT for unrelated car (different team) -> ignored
    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("TMPT", bytes([3])))
    assert udp.pop_race_events() == []


def test_packet3_ftlp_cooldown_dedup_and_dtsv_sgsv_payloads() -> None:
    clock = {"now": 400.0}

    async def _noop(text: str) -> None:
        pass

    arbiter = SpeechArbiter(_noop, clock=lambda: clock["now"])
    dispatcher = RaceEventDispatcher(clock=lambda: clock["now"])
    udp = F125UDPListener()
    udp._handle_packet(_build_participants_packet({0: (0, 1, "Driver"), 2: (1, 2, "HAMILTON")}))

    # FTLP initial fastest lap -> announced
    ftlp_1 = struct.pack("<Bf", 2, 81.456)
    udp._handle_packet(_build_event_packet("FTLP", ftlp_1))
    keys = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys == ["race:fastest_lap"]
    assert arbiter.queue[0].priority == Priority.CHATTER
    assert arbiter.queue[0].expires_at == pytest.approx(410.0)
    assert "HAMILTON" in arbiter.queue[0].text
    assert "1:21.456" in arbiter.queue[0].text

    # Duplicate FTLP even after 60s -> suppressed
    arbiter.queue.clear()
    clock["now"] = 500.0
    udp._handle_packet(_build_event_packet("FTLP", ftlp_1))
    assert (
        dispatcher.process(
            udp.pop_race_events(),
            arbiter,
            session_type="Race",
            session_ended=False,
            paused=False,
            on_track=True,
        )
        == []
    )

    # New faster lap within 60s cooldown -> suppressed
    clock["now"] = 430.0
    ftlp_2 = struct.pack("<Bf", 0, 80.900)
    udp._handle_packet(_build_event_packet("FTLP", ftlp_2))
    assert (
        dispatcher.process(
            udp.pop_race_events(),
            arbiter,
            session_type="Race",
            session_ended=False,
            paused=False,
            on_track=True,
        )
        == []
    )

    # After >= 60s cooldown -> new fastest lap announced
    clock["now"] = 465.0
    udp._handle_packet(_build_event_packet("FTLP", ftlp_2))
    keys2 = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys2 == ["race:fastest_lap"]

    # SGSV with stopTime (38 bytes) for player -> confirmed with stop time
    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("SGSV", struct.pack("<Bf", 0, 10.0), pad_to=38))
    keys_sg = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_sg == ["race:penalty_served"]
    assert "10-second stop-go" in arbiter.queue[0].text.lower()

    # Legacy SGSV without stopTime (34 bytes exact) for player -> confirmed cleanly
    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("SGSV", bytes([0]), pad_to=None))
    keys_sg_leg = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_sg_leg == ["race:penalty_served"]
    assert "stop-go penalty served" in arbiter.queue[0].text.lower()

    # DTSV for player vs rival
    arbiter.queue.clear()
    udp._handle_packet(_build_event_packet("DTSV", bytes([0]), pad_to=34))
    udp._handle_packet(_build_event_packet("DTSV", bytes([2]), pad_to=34))
    keys_dt = dispatcher.process(
        udp.pop_race_events(),
        arbiter,
        session_type="Race",
        session_ended=False,
        paused=False,
        on_track=True,
    )
    assert keys_dt == ["race:penalty_served"]
    assert len(udp.state["events"]["penalties_served"]) == 4


def test_packet3_truncation_safety_and_global_suppression_and_urgent_preemption() -> None:
    udp = F125UDPListener()
    # Every truncated Packet 3 payload must NOT raise struct.error or enqueue bogus records
    truncated_packets = [
        _build_event_packet("DRSD", b"", pad_to=None),                    # 33 < 34
        _build_event_packet("PENA", b"\x04\x07\x00", pad_to=None),       # 36 < 40
        _build_event_packet("FTLP", b"\x00\x00\x00", pad_to=None),       # 36 < 38
        _build_event_packet("RTMT", b"", pad_to=None),                    # 33 < 34
        _build_event_packet("TMPT", b"", pad_to=None),                    # 33 < 34
        _build_event_packet("DTSV", b"", pad_to=None),                    # 33 < 34
        _build_event_packet("SGSV", b"", pad_to=None),                    # 33 < 34
        _pack_header(3) + b"DR",                                          # 31 < 33
        _build_event_packet("ZZZZ", b"\x01\x02", pad_to=40),             # unknown code
    ]
    for pkt in truncated_packets:
        udp._handle_packet(pkt)
    assert udp.pop_race_events() == []

    # Global suppression checks: session_ended, paused, not on_track, non-Race session
    sent: list[str] = []
    interrupted = {"count": 0}

    async def _send(text: str) -> None:
        sent.append(text)

    async def _interrupt() -> None:
        interrupted["count"] += 1

    arbiter = SpeechArbiter(_send, interrupt=_interrupt)
    dispatcher = RaceEventDispatcher()
    ev = [{"code": "DRSE", "ts": 1.0}]

    assert dispatcher.process(ev, arbiter, session_type="Race", session_ended=True, paused=False, on_track=True) == []
    assert dispatcher.process(ev, arbiter, session_type="Race", session_ended=False, paused=True, on_track=True) == []
    assert dispatcher.process(ev, arbiter, session_type="Race", session_ended=False, paused=False, on_track=False) == []
    assert dispatcher.process(ev, arbiter, session_type="Qualifying", session_ended=False, paused=False, on_track=True) == []
    assert arbiter.queue == []

    # Urgent preemption: Safety Car / Red Flag preempts active CHATTER racecraft cue
    arbiter.submit("Fastest lap chatter", Priority.CHATTER, ttl_s=10.0, key="race:fastest_lap")
    assert asyncio.run(arbiter.pump()) is True
    assert arbiter.speaking == Priority.CHATTER
    arbiter.submit("[RACE ALERT] Red Flag deployed!", Priority.URGENT, ttl_s=10.0, key="race:red_flag")
    assert asyncio.run(arbiter.pump()) is True
    assert interrupted["count"] == 1
    assert "Red Flag" in sent[-1]


# ---------------------------------------------------------------------------
# 6.3 Packet 1 Marshal Zones, Flags, and Speed Units Tests
# ---------------------------------------------------------------------------


def test_packet1_marshal_zones_yellow_sectors_dedup_and_blue_flag_sources() -> None:
    udp = F125UDPListener()
    # Multiple yellow zones in S1 (0.05, 0.20), S2 (0.45), S3 (0.75) + Blue zone (0.85, flag=2)
    pkt = _build_session_packet(
        session_type=15,
        marshal_zones=[
            (0.05, 3),  # S1 yellow
            (0.20, 3),  # S1 yellow duplicate -> deduped
            (0.45, 3),  # S2 yellow
            (0.75, 3),  # S3 yellow
            (0.85, 2),  # Blue flag
        ],
        speed_unit_byte=0,  # MPH
    )
    udp._handle_packet(pkt)
    sess = udp.state["session"]
    assert sess["yellow_flag_sectors"] == (1, 2, 3)
    assert sess["blue_flag"] is True
    assert sess["speed_unit"] == "MPH"

    rs = udp.get_race_state()
    assert rs is not None
    assert rs.yellow_flag_sectors == (1, 2, 3)
    assert rs.blue_flag is True
    assert rs.speed_unit == "MPH"
    snap = rs.to_alert_snapshot()
    assert snap.yellow_flag_sectors == (1, 2, 3)
    assert snap.blue_flag is True

    # Blue flag from Packet 7 fia_flag == 2 when MarshalZone has no blue flag
    udp2 = F125UDPListener()
    udp2._handle_packet(_build_session_packet(session_type=15, marshal_zones=[(0.10, 1)], speed_unit_byte=1))
    assert udp2.state["session"]["blue_flag"] is False
    assert udp2.state["session"]["speed_unit"] == "KPH"
    udp2._handle_packet(_build_status_packet(fia_flag=2))
    assert udp2.state["session"]["blue_flag"] is True
    assert udp2.get_alert_snapshot().blue_flag is True


def test_packet1_speed_unit_short_packet_default_and_malformed_safety() -> None:
    udp = F125UDPListener()
    # Short Packet 1 (685 bytes < 702) defaults safely to KPH
    short_pkt = _build_session_packet(total_len=685, speed_unit_byte=None, num_zones_override=99)
    udp._handle_packet(short_pkt)
    assert udp.state["session"]["speed_unit"] == "KPH"
    assert udp.state["session"]["yellow_flag_sectors"] == ()

    # Truncated Packet 1 (< 156 bytes) is ignored without error
    udp._handle_packet(_pack_header(1) + b"\x00" * 20)
    assert udp.state["session"]["speed_unit"] == "KPH"


def test_yellow_and_blue_flag_alerts_gating_cooldown_and_suppression(monkeypatch) -> None:
    clock = {"now": 10.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])
    mon = ProactiveAlertMonitor(cooldown_sec=60.0)

    # Time Trial: yellow & blue flags suppressed
    _, n_tt = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Time Trial", yellow_flag_sectors=(1,), blue_flag=True)
    )
    assert n_tt == []

    # Qualifying: yellow flag fires (key race:yellow_flag), blue flag suppressed
    clock["now"] = 20.0
    _, n_q = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Q2", yellow_flag_sectors=(2,), blue_flag=True)
    )
    assert len(n_q) == 1
    assert "sector 2" in n_q[0].lower()
    assert _alert_cue_key(n_q[0]) == "race:yellow_flag"

    # Unchanged sector does not re-trigger even after 25s cooldown
    clock["now"] = 60.0
    _, n_same = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Q2", yellow_flag_sectors=(2,))
    )
    assert n_same == []

    # Race: Blue flag False -> True triggers once; staying True (even from both sources) does not repeat
    clock["now"] = 100.0
    _, n_clear = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", yellow_flag_sectors=(), blue_flag=False)
    )
    assert n_clear == []

    clock["now"] = 105.0
    _, n_bf1 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blue_flag=True)
    )
    assert len(n_bf1) == 1
    assert _alert_cue_key(n_bf1[0]) == "race:blue_flag"

    clock["now"] = 140.0
    _, n_bf_still = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blue_flag=True)
    )
    assert n_bf_still == []

    # Dual-source blue flag (MarshalZone + Packet 7 simultaneously) -> single False->True transition
    clock["now"] = 200.0
    udp_bf = F125UDPListener()
    udp_bf._handle_packet(_build_session_packet(session_type=15, marshal_zones=[(0.2, 2)]))
    udp_bf._handle_packet(_build_status_packet(fia_flag=2))
    mon_bf = ProactiveAlertMonitor(cooldown_sec=60.0)
    _, bf_first = mon_bf.evaluate_categorized(udp_bf.get_alert_snapshot())
    assert len(bf_first) == 1
    clock["now"] = 240.0
    udp_bf._handle_packet(_build_session_packet(session_type=15, marshal_zones=[(0.2, 2)], frame_id=2))
    udp_bf._handle_packet(_build_status_packet(fia_flag=2, frame_id=3))
    _, bf_second = mon_bf.evaluate_categorized(udp_bf.get_alert_snapshot())
    assert bf_second == []

    # Session ended suppresses flags completely
    clock["now"] = 180.0
    _, n_end = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", yellow_flag_sectors=(3,), blue_flag=True, session_ended=True)
    )
    assert n_end == []


# ---------------------------------------------------------------------------
# 6.4 Packet 10 Tyre Blistering, Mechanical Faults, F2 Suppression & Models
# ---------------------------------------------------------------------------


def test_packet10_blisters_and_mechanical_faults_decoding_and_legacy_compat() -> None:
    udp = F125UDPListener()
    udp._handle_packet(_build_session_packet(formula_id=0, session_type=15))
    pkt46 = _build_damage_packet(
        stride=46,
        wear=(15.5, 16.5, 22.0, 21.0),
        blisters=(10, 12, 28, 14),
        fl_wing=12,
        fr_wing=4,
        floor=7,
        drs_fault=1,
        ers_fault=1,
        gearbox=55,
        engine=60,
    )
    assert len(pkt46) == 1041
    udp._handle_packet(pkt46)

    assert udp.state["tyres"]["blisters_pct"] == {"RL": 10, "RR": 12, "FL": 28, "FR": 14}
    assert udp.state["tyres"]["wear_pct"] == {"RL": 15.5, "RR": 16.5, "FL": 22.0, "FR": 21.0}
    dmg = udp.state["damage"]
    assert dmg["fl_wing_pct"] == 12
    assert dmg["fr_wing_pct"] == 4
    assert dmg["floor_pct"] == 7
    assert dmg["drs_fault"] is True
    assert dmg["ers_fault"] is True
    assert dmg["gearbox_pct"] == 55
    assert dmg["engine_pct"] == 60

    rs = udp.get_race_state()
    assert rs is not None
    assert rs.blisters_pct == {"RL": 10, "RR": 12, "FL": 28, "FR": 14}
    assert rs.damage.drs_fault is True
    assert rs.damage.ers_fault is True
    assert rs.damage.gearbox_pct == 55
    assert rs.damage.engine_pct == 60
    snap = rs.to_alert_snapshot()
    assert snap.blisters_pct == {"RL": 10, "RR": 12, "FL": 28, "FR": 14}
    assert snap.drs_fault is True
    assert snap.ers_fault is True
    assert snap.gearbox_pct == 55
    assert snap.engine_pct == 60
    assert snap.has_ers is True

    # Legacy F1 24 stride=42 packet parses safely without blisters
    udp_legacy = F125UDPListener()
    pkt42 = _build_damage_packet(stride=42, fl_wing=18, drs_fault=1, ers_fault=0, gearbox=20, engine=25)
    udp_legacy._handle_packet(pkt42)
    assert "blisters_pct" not in udp_legacy.state["tyres"]
    assert udp_legacy.state["damage"]["fl_wing_pct"] == 18
    assert udp_legacy.state["damage"]["drs_fault"] is True


def test_blister_alert_threshold_escalation_and_cooldown(monkeypatch) -> None:
    clock = {"now": 10.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])
    mon = ProactiveAlertMonitor(cooldown_sec=60.0)

    # Below 25% -> no alert
    _, n0 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blisters_pct={"RL": 10, "RR": 12, "FL": 24, "FR": 15})
    )
    assert n0 == []

    # Qualifying -> blister alert suppressed (Race only)
    clock["now"] = 20.0
    _, n_q = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Q3", blisters_pct={"RL": 10, "RR": 12, "FL": 30, "FR": 15})
    )
    assert n_q == []

    # Race reaches 25% on FL -> fires alert (key race:blister)
    clock["now"] = 30.0
    _, n1 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blisters_pct={"RL": 10, "RR": 12, "FL": 25, "FR": 15})
    )
    assert len(n1) == 1
    assert "FL 25%" in n1[0]
    assert _alert_cue_key(n1[0]) == "race:blister"

    # Unchanged or small escalation (+10pp -> 35%) even after 90s -> no repeat
    clock["now"] = 130.0
    _, n2 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blisters_pct={"RL": 10, "RR": 12, "FL": 35, "FR": 15})
    )
    assert n2 == []

    # +15pp escalation above baseline (25 + 15 = 40%) -> fires alert
    clock["now"] = 135.0
    _, n3 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blisters_pct={"RL": 10, "RR": 12, "FL": 40, "FR": 15})
    )
    assert len(n3) == 1
    assert "FL 40%" in n3[0]

    # Independent second wheel (RR reaches 26%) after cooldown -> triggers even while FL stays at 40%
    clock["now"] = 230.0
    _, n4 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", blisters_pct={"RL": 10, "RR": 26, "FL": 40, "FR": 15})
    )
    assert len(n4) == 1
    assert "RR 26%" in n4[0]
    assert "FL" not in n4[0]


def test_mechanical_fault_alerts_transitions_and_f2_ers_suppression(monkeypatch) -> None:
    clock = {"now": 10.0}
    monkeypatch.setattr(alerts.time, "monotonic", lambda: clock["now"])
    mon = ProactiveAlertMonitor(cooldown_sec=60.0)

    # F2 car (has_ers=False): ers_fault=True MUST be suppressed!
    _, n_f2 = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", ers_fault=True, has_ers=False)
    )
    assert n_f2 == []

    # F1 car (has_ers=True): ers_fault=True triggers once and does NOT repeat while persistent
    clock["now"] = 20.0
    _, n_ers = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", ers_fault=True, has_ers=True)
    )
    assert len(n_ers) == 1
    assert "ers fault" in n_ers[0].lower()
    assert _alert_cue_key(n_ers[0]) == "race:mech_fault"

    clock["now"] = 100.0
    _, n_ers_persist = mon.evaluate_categorized(
        AlertSnapshot(active=True, session_type="Race", ers_fault=True, has_ers=True)
    )
    assert n_ers_persist == []

    # DRS fault + Gearbox >= 50% + Engine >= 50% transitions in Qualifying
    clock["now"] = 170.0
    _, n_mech = mon.evaluate_categorized(
        AlertSnapshot(
            active=True,
            session_type="Q1",
            drs_fault=True,
            ers_fault=True,
            gearbox_pct=50,
            engine_pct=52,
            has_ers=True,
        )
    )
    assert len(n_mech) == 1
    msg = n_mech[0].lower()
    assert "drs fault" in msg
    assert "gearbox damage 50%" in msg
    assert "engine damage 52%" in msg
    assert "ers fault" not in msg  # already announced and still persistent

    # Persistent faults do not re-trigger after cooldown
    clock["now"] = 250.0
    _, n_persist = mon.evaluate_categorized(
        AlertSnapshot(
            active=True,
            session_type="Q1",
            drs_fault=True,
            ers_fault=True,
            gearbox_pct=55,
            engine_pct=58,
            has_ers=True,
        )
    )
    assert n_persist == []


def test_race_models_surface_blisters_and_drs_ers_faults_with_f2_guard() -> None:
    eng = PitWallModelEngine()
    res_f1 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=8801,
        formula="F1 Modern",
        has_ers=True,
        lap=10,
        total_laps=20,
        tyres={
            "compound": "Soft",
            "surface_c": {"RL": 96, "RR": 98, "FL": 100, "FR": 97},
            "brakes_c": {"RL": 450, "RR": 450, "FL": 500, "FR": 500},
            "blisters_pct": {"RL": 8, "RR": 10, "FL": 32, "FR": 12},
        },
        damage={"drs_fault": True, "ers_fault": True},
    )
    th = res_f1["models"]["tyre_thermal"]
    ch = res_f1["models"]["car_health"]
    assert th["peak_blister_pct"] == 32
    assert th["peak_blister_wheel"] == "FL"
    assert th["blisters_pct"]["FL"] == 32
    assert "blistering FL 32%" in th["verdict"]
    assert ch["drs_fault"] is True
    assert ch["ers_fault"] is True
    assert "DRS fault" in ch["issues"]
    assert "ERS fault" in ch["issues"]

    # F2 car must suppress ers_fault in car_health too
    res_f2 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=8802,
        formula="F2",
        has_ers=False,
        lap=5,
        total_laps=20,
        damage={"drs_fault": True, "ers_fault": True},
    )
    ch_f2 = res_f2["models"]["car_health"]
    assert ch_f2["drs_fault"] is True
    assert ch_f2["ers_fault"] is False
    assert "ERS fault" not in ch_f2["issues"]


def test_state_merge_preserves_wave1_fields_and_backward_compatibility() -> None:
    d_old = Damage(wing_fl=10)
    assert d_old.drs_fault is False
    assert d_old.ers_fault is False
    assert d_old.gearbox_pct is None
    assert d_old.engine_pct is None
    assert d_old.blisters_pct is None

    primary = RaceState(active=True, speed_unit="MPH", yellow_flag_sectors=(2,), blue_flag=True)
    fallback = RaceState(
        active=True,
        damage=Damage(drs_fault=True, gearbox_pct=52),
        blisters_pct={"FL": 30},
    )
    merged = merge_race_states(primary, fallback)
    assert merged.speed_unit == "MPH"
    assert merged.yellow_flag_sectors == (2,)
    assert merged.blue_flag is True
    assert merged.damage.drs_fault is True
    assert merged.damage.gearbox_pct == 52
    assert merged.blisters_pct == {"FL": 30}


# ---------------------------------------------------------------------------
# 6.5 Version Tests
# ---------------------------------------------------------------------------


def test_wave1_version_declarations() -> None:
    assert config.APP_VERSION == "0.3.0-beta"
    assert config.APP_VERSION_LABEL == "v0.3.0 (Early Beta)"
