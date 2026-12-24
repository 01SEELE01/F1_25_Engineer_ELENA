"""Lightweight 20-Zone Micro-Sector & Corner Analysis Engine for F1 25.

Pure Python, zero external dependencies, <0.2% CPU at 15-20 Hz UDP telemetry.
Partitions any F1 25 circuit into 20 equal micro-sectors (M1..M20) using
`trackLength` and `lapDistance`, maps zones to real F1 corner names, and
diffs every completed valid timed lap against both Session PB and All-Time Track PB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from track_knowledge import resolve_zone_corner

WHEEL_ORDER = ("RL", "RR", "FL", "FR")
LOCKUP_SLIP_THRESHOLD = -0.15
WHEELSPIN_SLIP_THRESHOLD = 0.15


def format_lap_time_ms(ms: int | float | None) -> str:
    """Format milliseconds into F1 timing string 'M:SS.mmm' (or '0:00.000' if invalid)."""
    if not ms or ms <= 0:
        return "0:00.000"
    total_ms = int(round(ms))
    minutes, rem_ms = divmod(total_ms, 60_000)
    seconds, millis = divmod(rem_ms, 1000)
    return f"{minutes}:{seconds:02d}.{millis:03d}"


def format_delta_ms(delta_ms: int | float | None) -> str:
    if delta_ms is None:
        return ""
    sec = float(delta_ms) / 1000.0
    return f"{sec:+.3f}s"


# ---------------------------------------------------------------------------
# Compact F1 25 Corner-Range Map (normalized 0.0..1.0 lap-distance intervals)
# Each entry: (start_frac, end_frac, corner_label)
# ---------------------------------------------------------------------------

TRACK_CORNER_MAP: dict[str, list[tuple[float, float, str]]] = {
    "Melbourne": [
        (0.05, 0.16, "Turn 1-2"),
        (0.22, 0.32, "Turn 3-4"),
        (0.35, 0.44, "Turn 5-6"),
        (0.49, 0.56, "Turn 7-8"),
        (0.58, 0.69, "Turn 9-10"),
        (0.75, 0.84, "Turn 11-12"),
        (0.86, 0.96, "Turn 13-14"),
    ],
    "Sakhir": [
        (0.08, 0.18, "Turn 1-3"),
        (0.26, 0.34, "Turn 4"),
        (0.36, 0.48, "Turn 5-7"),
        (0.49, 0.57, "Turn 8"),
        (0.58, 0.69, "Turn 9-10"),
        (0.74, 0.84, "Turn 11-13"),
        (0.89, 0.97, "Turn 14-15"),
    ],
    "Jeddah": [
        (0.06, 0.15, "Turn 1-2"),
        (0.18, 0.33, "Turn 4-10"),
        (0.37, 0.48, "Turn 13"),
        (0.52, 0.65, "Turn 16-17"),
        (0.68, 0.80, "Turn 22-24"),
        (0.86, 0.95, "Turn 27"),
    ],
    "Suzuka": [
        (0.07, 0.16, "Turn 1-2"),
        (0.17, 0.33, "Esses (Turn 3-7)"),
        (0.35, 0.45, "Degner 1-2"),
        (0.49, 0.58, "Hairpin (Turn 11)"),
        (0.62, 0.75, "Spoon (Turn 13-14)"),
        (0.82, 0.88, "130R"),
        (0.89, 0.96, "Casio Chicane"),
    ],
    "Shanghai": [
        (0.06, 0.20, "Turn 1-3"),
        (0.26, 0.36, "Turn 6"),
        (0.38, 0.52, "Turn 7-10"),
        (0.54, 0.67, "Turn 11-13"),
        (0.79, 0.88, "Turn 14 Hairpin"),
        (0.91, 0.97, "Turn 16"),
    ],
    "Miami": [
        (0.05, 0.15, "Turn 1-3"),
        (0.19, 0.33, "Turn 4-8"),
        (0.44, 0.56, "Turn 11-13"),
        (0.57, 0.68, "Turn 14-16 Chicane"),
        (0.80, 0.90, "Turn 17 Hairpin"),
        (0.91, 0.97, "Turn 18-19"),
    ],
    "Imola": [
        (0.12, 0.24, "Tamburello (Turn 2-4)"),
        (0.28, 0.38, "Villeneuve (Turn 5-6)"),
        (0.40, 0.49, "Tosa (Turn 7)"),
        (0.54, 0.63, "Piratella (Turn 9)"),
        (0.65, 0.76, "Acque Minerali (Turn 11-13)"),
        (0.79, 0.87, "Variante Alta (Turn 14-15)"),
        (0.89, 0.97, "Rivazza (Turn 17-18)"),
    ],
    "Monaco": [
        (0.05, 0.14, "Sainte Devote (Turn 1)"),
        (0.22, 0.33, "Massenet-Casino (Turn 3-4)"),
        (0.36, 0.49, "Mirabeau-Hairpin (Turn 5-7)"),
        (0.50, 0.58, "Portier (Turn 8)"),
        (0.65, 0.75, "Nouvelle Chicane (Turn 10-11)"),
        (0.76, 0.87, "Tabac-Swimming Pool (Turn 12-16)"),
        (0.88, 0.98, "Rascasse-Noghes (Turn 18-19)"),
    ],
    "Montreal": [
        (0.06, 0.17, "Turn 1-2"),
        (0.21, 0.31, "Turn 3-4"),
        (0.36, 0.47, "Turn 6-7"),
        (0.54, 0.64, "Turn 8-9"),
        (0.69, 0.79, "Turn 10 Hairpin"),
        (0.88, 0.97, "Wall of Champions (Turn 13-14)"),
    ],
    "Catalunya": [
        (0.11, 0.21, "Turn 1-2"),
        (0.22, 0.33, "Turn 3"),
        (0.36, 0.45, "Turn 4"),
        (0.47, 0.56, "Turn 5"),
        (0.60, 0.71, "Turn 7-9"),
        (0.75, 0.85, "Turn 10"),
        (0.86, 0.96, "Turn 11-14"),
    ],
    "Austria": [
        (0.06, 0.15, "Turn 1"),
        (0.26, 0.36, "Turn 3"),
        (0.44, 0.54, "Turn 4"),
        (0.60, 0.73, "Turn 6-7"),
        (0.79, 0.94, "Turn 9-10"),
    ],
    "Silverstone": [
        (0.05, 0.14, "Abbey-Farm (Turn 1-2)"),
        (0.15, 0.24, "Village-Loop (Turn 3-4)"),
        (0.32, 0.42, "Brooklands-Luffield (Turn 6-7)"),
        (0.47, 0.55, "Copse (Turn 9)"),
        (0.58, 0.72, "Maggotts-Becketts (Turn 10-14)"),
        (0.80, 0.88, "Stowe (Turn 15)"),
        (0.89, 0.97, "Vale-Club (Turn 16-18)"),
    ],
    "Hungaroring": [
        (0.08, 0.17, "Turn 1"),
        (0.20, 0.30, "Turn 2-3"),
        (0.34, 0.45, "Turn 4-5"),
        (0.47, 0.57, "Turn 6-7 Chicane"),
        (0.58, 0.72, "Turn 8-11"),
        (0.75, 0.85, "Turn 12-13"),
        (0.87, 0.96, "Turn 14"),
    ],
    "Spa": [
        (0.04, 0.11, "La Source (Turn 1)"),
        (0.13, 0.22, "Eau Rouge-Raidillon (Turn 2-4)"),
        (0.30, 0.40, "Les Combes (Turn 5-7)"),
        (0.42, 0.50, "Bruxelles (Turn 8)"),
        (0.54, 0.64, "Pouhon (Turn 10)"),
        (0.66, 0.77, "Campus-Stavelot (Turn 12-15)"),
        (0.88, 0.97, "Bus Stop Chicane (Turn 18-19)"),
    ],
    "Zandvoort": [
        (0.08, 0.17, "Tarzan (Turn 1)"),
        (0.20, 0.31, "Hugenholtz (Turn 3)"),
        (0.40, 0.53, "Scheivlak (Turn 7)"),
        (0.56, 0.70, "Turn 8-10"),
        (0.73, 0.85, "Chicane (Turn 11-12)"),
        (0.87, 0.96, "Luyendyk (Turn 13-14)"),
    ],
    "Monza": [
        (0.12, 0.22, "Turn 1-2 Chicane"),
        (0.25, 0.34, "Curva Grande (Turn 3)"),
        (0.38, 0.47, "Roggia Chicane (Turn 4-5)"),
        (0.50, 0.63, "Lesmo 1-2 (Turn 6-7)"),
        (0.70, 0.81, "Ascari (Turn 8-10)"),
        (0.88, 0.96, "Parabolica (Turn 11)"),
    ],
    "Baku": [
        (0.05, 0.13, "Turn 1"),
        (0.16, 0.26, "Turn 2-3"),
        (0.30, 0.42, "Turn 4-7"),
        (0.44, 0.56, "Castle Section (Turn 8-11)"),
        (0.60, 0.72, "Turn 15-16"),
        (0.76, 0.95, "Main Straight (Turn 17-20)"),
    ],
    "Singapore": [
        (0.05, 0.16, "Turn 1-3"),
        (0.21, 0.31, "Turn 5"),
        (0.37, 0.47, "Turn 7-8"),
        (0.51, 0.64, "Turn 10-13"),
        (0.70, 0.81, "Turn 14-16"),
        (0.84, 0.96, "Turn 17-19"),
    ],
    "Texas": [
        (0.05, 0.14, "Turn 1"),
        (0.15, 0.32, "Esses (Turn 3-9)"),
        (0.35, 0.45, "Turn 11 Hairpin"),
        (0.56, 0.68, "Turn 12-15"),
        (0.70, 0.84, "Turn 16-18"),
        (0.86, 0.96, "Turn 19-20"),
    ],
    "Mexico": [
        (0.13, 0.24, "Turn 1-3"),
        (0.32, 0.43, "Turn 4-6"),
        (0.47, 0.66, "Esses (Turn 7-11)"),
        (0.74, 0.86, "Foro Sol (Turn 12-15)"),
        (0.88, 0.96, "Turn 16-17"),
    ],
    "Brazil": [
        (0.05, 0.16, "Senna S (Turn 1-2)"),
        (0.26, 0.36, "Descida do Lago (Turn 4)"),
        (0.42, 0.56, "Ferradura-Laranjinha (Turn 6-8)"),
        (0.58, 0.72, "Pinheirinho-Bico (Turn 9-10)"),
        (0.75, 0.86, "Juncao (Turn 12)"),
    ],
    "Las Vegas": [
        (0.05, 0.16, "Turn 1-4"),
        (0.22, 0.34, "Turn 5-6"),
        (0.37, 0.49, "Turn 7-9 Sphere"),
        (0.54, 0.64, "Turn 12"),
        (0.78, 0.92, "Turn 14-16 Chicane"),
    ],
    "Losail": [
        (0.08, 0.18, "Turn 1-2"),
        (0.22, 0.35, "Turn 4-6"),
        (0.40, 0.54, "Turn 7-10"),
        (0.58, 0.74, "Turn 12-14 Triple Right"),
        (0.78, 0.92, "Turn 15-16"),
    ],
    "Abu Dhabi": [
        (0.05, 0.14, "Turn 1"),
        (0.17, 0.28, "Turn 2-4"),
        (0.32, 0.42, "Turn 5 Hairpin"),
        (0.50, 0.60, "Turn 6-7 Chicane"),
        (0.66, 0.76, "Turn 9 Banked"),
        (0.78, 0.96, "Hotel Section (Turn 12-16)"),
    ],
}

NUM_ZONES = 20


def resolve_zone_label(track: str, zone_idx: int, braking_turn_map: dict[int, int] | None = None) -> str:
    """Map micro-sector 0..19 to a human-readable corner name (e.g. 'Turn 9-10 (M13)')."""
    kb_hit = resolve_zone_corner(track, zone_idx, NUM_ZONES)
    if kb_hit and kb_hit.get("name"):
        return f"{kb_hit['name']} (M{zone_idx + 1})"

    mid_frac = (zone_idx + 0.5) / NUM_ZONES
    corners = TRACK_CORNER_MAP.get(track)
    if corners:
        for start_f, end_f, label in corners:
            if start_f <= mid_frac <= end_f:
                return f"{label} (M{zone_idx + 1})"

    if braking_turn_map and zone_idx in braking_turn_map:
        return f"Turn {braking_turn_map[zone_idx]} (M{zone_idx + 1})"

    sector = 1 if zone_idx < 7 else (2 if zone_idx < 14 else 3)
    return f"Sector {sector} (M{zone_idx + 1})"


def _short_corner_name(zone_label: str) -> str:
    """Strip trailing ' (M13)' from a zone label for natural spoken slip attribution."""
    idx = zone_label.rfind(" (M")
    return zone_label[:idx] if idx > 0 else zone_label


# ---------------------------------------------------------------------------
# Per-Zone Accumulator
# ---------------------------------------------------------------------------


@dataclass
class _ZoneAccum:
    zone_idx: int
    enter_ts: float = 0.0
    time_ms: float = 0.0
    samples: int = 0
    entry_kph: float = 0.0
    min_kph: float = 999.0
    max_kph: float = 0.0
    max_brake: float = 0.0
    throttle_hesitation: int = 0
    peak_tyre_temp_c: int = 0
    peak_tyre_corner: str = ""
    peak_brake_temp_c: int = 0
    lockup_or_spin_flag: str = ""
    lockup_wheel: str = ""
    lockup_peak: float = 0.0
    wheelspin_wheel: str = ""
    wheelspin_peak: float = 0.0
    flashback_tainted: bool = False
    _prev_throttle: float = -1.0
    _prev_thr_dir: int = 0
    _prev_speed: float = -1.0

    def record_wheel_slip(
        self,
        slip_ratios: tuple[float, float, float, float],  # (RL, RR, FL, FR)
        *,
        throttle: float,
        brake: float,
        speed_kph: float,
    ) -> None:
        """Track exact per-wheel lockups (negative slip under braking) & wheelspin (positive under throttle)."""
        if len(slip_ratios) != 4:
            return
        if not all(math.isfinite(s) for s in slip_ratios):
            return

        # Braking lockup: negative wheelSlipRatio while braking above 35 km/h
        if brake >= 0.30 and speed_kph >= 35.0:
            min_idx = min(range(4), key=lambda i: slip_ratios[i])
            min_slip = float(slip_ratios[min_idx])
            if min_slip <= LOCKUP_SLIP_THRESHOLD and min_slip < self.lockup_peak:
                self.lockup_peak = min_slip
                self.lockup_wheel = WHEEL_ORDER[min_idx]
                self.lockup_or_spin_flag = f"{self.lockup_wheel}_lockup"

        # Throttle wheelspin: positive wheelSlipRatio while accelerating above 25 km/h
        if throttle >= 0.45 and speed_kph >= 25.0:
            max_idx = max(range(4), key=lambda i: slip_ratios[i])
            max_slip = float(slip_ratios[max_idx])
            if max_slip >= WHEELSPIN_SLIP_THRESHOLD and max_slip > self.wheelspin_peak:
                self.wheelspin_peak = max_slip
                self.wheelspin_wheel = WHEEL_ORDER[max_idx]
                if not self.lockup_wheel:
                    self.lockup_or_spin_flag = f"{self.wheelspin_wheel}_wheelspin"

    def record(
        self,
        *,
        dt_ms: float,
        speed_kph: float,
        throttle: float,
        brake: float,
        gear: int,
        surf_temps: tuple[int, int, int, int],  # (RL, RR, FL, FR)
        brake_temps: tuple[int, int, int, int],  # (RL, RR, FL, FR)
        wheel_slip_ratios: tuple[float, float, float, float] | None = None,
    ) -> None:
        if self.samples == 0:
            self.entry_kph = speed_kph
        self.samples += 1
        if 0.0 < dt_ms < 2500.0:
            self.time_ms += dt_ms
        if speed_kph < self.min_kph:
            self.min_kph = speed_kph
        if speed_kph > self.max_kph:
            self.max_kph = speed_kph
        if brake > self.max_brake:
            self.max_brake = brake

        # Throttle hesitation on corner exit: oscillating partial throttle in 0.15..0.85
        if self._prev_throttle >= 0.0 and brake < 0.05 and 0.15 <= throttle <= 0.85:
            diff = throttle - self._prev_throttle
            if abs(diff) >= 0.08:
                direction = 1 if diff > 0 else -1
                if self._prev_thr_dir != 0 and direction != self._prev_thr_dir:
                    self.throttle_hesitation += 1
                self._prev_thr_dir = direction
        self._prev_throttle = throttle

        # Peak tyre & brake temps
        for corner, temp in zip(WHEEL_ORDER, surf_temps):
            if temp > self.peak_tyre_temp_c:
                self.peak_tyre_temp_c = int(temp)
                self.peak_tyre_corner = corner
        max_brk_t = max(brake_temps) if brake_temps else 0
        if max_brk_t > self.peak_brake_temp_c:
            self.peak_brake_temp_c = int(max_brk_t)

        # Exact Packet 13 (Motion Ex) per-wheel slip tracking
        if wheel_slip_ratios is not None:
            self.record_wheel_slip(
                wheel_slip_ratios,
                throttle=throttle,
                brake=brake,
                speed_kph=speed_kph,
            )

        # Fallback thermal heuristics only when Packet 13 hasn't attributed a wheel yet
        if not self.lockup_wheel and not self.wheelspin_wheel:
            front_max = max(surf_temps[2], surf_temps[3]) if len(surf_temps) == 4 else 0
            rear_max = max(surf_temps[0], surf_temps[1]) if len(surf_temps) == 4 else 0
            if brake >= 0.78 and (front_max >= 110 or (self._prev_speed > 0 and (self._prev_speed - speed_kph) > 38)):
                self.lockup_or_spin_flag = "front_lockup"
            elif throttle >= 0.85 and 1 <= gear <= 3 and rear_max >= 110:
                if not self.lockup_or_spin_flag:
                    self.lockup_or_spin_flag = "rear_wheelspin"
        self._prev_speed = speed_kph

    def to_compact(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "z": self.zone_idx + 1,
            "t": int(round(self.time_ms)),
            "entry": int(round(self.entry_kph)),
            "apex": int(round(self.min_kph if self.min_kph < 999.0 else 0.0)),
            "max": int(round(self.max_kph)),
            "brk": round(self.max_brake, 2),
            "hes": self.throttle_hesitation,
            "t_c": self.peak_tyre_temp_c,
            "t_whl": self.peak_tyre_corner,
            "b_c": self.peak_brake_temp_c,
            "flag": self.lockup_or_spin_flag,
        }
        if self.lockup_wheel:
            out["lock_whl"] = self.lockup_wheel
            out["lock_slip"] = round(self.lockup_peak, 2)
        if self.wheelspin_wheel:
            out["spin_whl"] = self.wheelspin_wheel
            out["spin_slip"] = round(self.wheelspin_peak, 2)
        if self.flashback_tainted:
            out["flbk"] = True
        return out


# ---------------------------------------------------------------------------
# 20-Zone Micro-Sector Engine
# ---------------------------------------------------------------------------


class MicroSectorTracker:
    """Tracks 20 micro-sectors per lap and produces compact corner-loss diffs vs PB."""

    def __init__(self) -> None:
        self.track: str = ""
        self.track_length_m: float = 5000.0
        self.session_type: str = ""
        self.session_uid: int = 0
        self._zones: dict[int, _ZoneAccum] = {}
        self._last_sample_ts: float = 0.0
        self._last_lap_num: int = 0
        self._lap_top_speed: float = 0.0
        self._braking_turn_map: dict[int, int] = {}
        self._active_zone_idx: int = -1
        self._flashback_lap: bool = False
        self.last_flashback_skipped_lap: int = 0

        # Session-level stats for standalone UDP session saving
        self._valid_laps_completed: int = 0
        self._hotspot_counts: dict[str, int] = {}
        self._worst_hotspot_label: str = ""
        self._worst_hotspot_ms: int = 0

        # Reference laps
        self.session_pb_ms: int = 0
        self.session_pb_zones: dict[int, dict[str, Any]] = {}
        self.alltime_pb_ms: int = 0
        self.alltime_pb_zones: dict[int, dict[str, Any]] = {}

        # Most recent completed valid timed lap analysis & live in-progress lap corner
        self.last_lap_analysis: dict[str, Any] = {}
        self._current_lap_last_zone: dict[str, Any] | None = None

    def _is_race_session(self) -> bool:
        """True when active session is a Race (e.g. 'Race', 'Race 2', 'Race 3')."""
        low = (self.session_type or "").strip().lower()
        return bool(low) and "race" in low

    def configure_session(
        self,
        track: str,
        track_length_m: float,
        session_type: str = "",
        session_uid: int = 0,
    ) -> None:
        length = float(track_length_m) if track_length_m and track_length_m > 500 else 5000.0
        should_reset = (
            bool(track and track != self.track)
            or bool(session_type and session_type != self.session_type)
            or bool(session_uid and session_uid != self.session_uid)
        )
        if should_reset:
            if track:
                self.track = track
            if session_type:
                self.session_type = session_type
            if session_uid:
                self.session_uid = int(session_uid)
            self.session_pb_ms = 0
            self.session_pb_zones = {}
            self.last_lap_analysis = {}
            self._current_lap_last_zone = None
            self._zones.clear()
            self._braking_turn_map.clear()
            self._last_lap_num = 0
            self._lap_top_speed = 0.0
            self._last_sample_ts = 0.0
            self._active_zone_idx = -1
            self._flashback_lap = False
            self._valid_laps_completed = 0
            self._hotspot_counts.clear()
            self._worst_hotspot_label = ""
            self._worst_hotspot_ms = 0
        self.track_length_m = length
        if session_type:
            self.session_type = session_type
        if session_uid:
            self.session_uid = int(session_uid)

    def _build_live_zone_snapshot(self, zone_idx: int, accum: _ZoneAccum, lap_num: int) -> dict[str, Any]:
        """Build a compact snapshot for a single micro-sector just driven on the current lap."""
        cur = accum.to_compact()
        ref_zones = self.session_pb_zones if self._is_race_session() else (self.session_pb_zones or self.alltime_pb_zones)
        ref = ref_zones.get(zone_idx) if ref_zones else None
        delta_ms: int | None = None
        pb_apex: int | None = None
        if ref:
            pb_apex = int(ref.get("apex", 0))
            if ref.get("t", 0) > 0 and cur.get("t", 0) > 0:
                delta_ms = int(cur["t"] - ref["t"])

        verdict = "on_pace"
        if delta_ms is not None:
            if delta_ms <= -25:
                verdict = "faster"
            elif delta_ms >= 35:
                verdict = "slower"

        snap: dict[str, Any] = {
            "zone": resolve_zone_label(self.track, zone_idx, self._braking_turn_map),
            "lap_num": int(lap_num) if lap_num else self._last_lap_num,
            "apex_kph": cur["apex"],
            "verdict": verdict,
        }
        if pb_apex is not None:
            snap["pb_apex_kph"] = pb_apex
        if delta_ms is not None:
            snap["delta_ms"] = delta_ms
        if cur.get("lock_whl"):
            snap["lockup_wheel"] = cur["lock_whl"]
        if cur.get("spin_whl"):
            snap["wheelspin_wheel"] = cur["spin_whl"]

        if ref and (
            (delta_ms is not None and delta_ms >= 35)
            or cur.get("lock_whl")
            or cur.get("spin_whl")
            or cur.get("hes", 0) >= 2
        ):
            snap["issue"] = self._diagnose_zone_loss(cur, ref)
        elif cur.get("lock_whl") or cur.get("spin_whl"):
            parts = []
            if cur.get("lock_whl"):
                parts.append(f"{cur['lock_whl']} lockup")
            if cur.get("spin_whl"):
                parts.append(f"{cur['spin_whl']} wheelspin")
            snap["issue"] = ", ".join(parts)
        return snap

    def get_current_lap_last_zone(self) -> dict[str, Any] | None:
        """Return the most recently completed micro-sector on the current in-progress lap."""
        if self._current_lap_last_zone is not None:
            return dict(self._current_lap_last_zone)
        if self._active_zone_idx in self._zones:
            acc = self._zones[self._active_zone_idx]
            if acc.samples >= 2:
                return self._build_live_zone_snapshot(self._active_zone_idx, acc, self._last_lap_num)
        return None

    def mark_flashback(self) -> None:
        """Flag the current lap and active zone so flashback rewinds never corrupt PB or corner deltas."""
        self._flashback_lap = True
        self._last_sample_ts = 0.0
        if self._active_zone_idx in self._zones:
            self._zones[self._active_zone_idx].flashback_tainted = True

    def load_alltime_pb(self, pb_record: dict[str, Any] | None) -> None:
        if not pb_record:
            self.alltime_pb_ms = 0
            self.alltime_pb_zones = {}
            return
        self.alltime_pb_ms = int(pb_record.get("best_lap_ms") or 0)
        zones_list = pb_record.get("zones") or []
        self.alltime_pb_zones = {
            int(z["z"]) - 1: dict(z)
            for z in zones_list
            if isinstance(z, dict) and "z" in z
        }

    def ingest_wheel_slip(
        self,
        *,
        timestamp: float,
        lap_distance_m: float,
        slip_ratios: tuple[float, float, float, float],
        throttle: float,
        brake: float,
        speed_kph: float,
    ) -> None:
        """Ingest 20 Hz F1 25 Packet 13 (Motion Ex) per-wheel slip ratios into the active zone."""
        if lap_distance_m < 0.0:
            return
        frac = max(0.0, min(0.9999, lap_distance_m / max(self.track_length_m, 500.0)))
        zone_idx = min(NUM_ZONES - 1, int(frac * NUM_ZONES))
        self._active_zone_idx = zone_idx
        accum = self._zones.get(zone_idx)
        if accum is None:
            accum = _ZoneAccum(zone_idx=zone_idx, enter_ts=timestamp)
            self._zones[zone_idx] = accum
        accum.record_wheel_slip(
            slip_ratios,
            throttle=throttle,
            brake=brake,
            speed_kph=speed_kph,
        )

    def ingest_sample(
        self,
        *,
        timestamp: float,
        lap_num: int,
        lap_distance_m: float,
        speed_kph: float,
        throttle: float,
        brake: float,
        gear: int,
        surf_temps: tuple[int, int, int, int],
        brake_temps: tuple[int, int, int, int],
        wheel_slip_ratios: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Record a 15-20 Hz telemetry sample into the active micro-sector (M1..M20)."""
        if lap_distance_m < 0.0:
            self._last_sample_ts = timestamp
            return

        if lap_num > 0:
            self._last_lap_num = lap_num

        frac = max(0.0, min(0.9999, lap_distance_m / max(self.track_length_m, 500.0)))
        zone_idx = min(NUM_ZONES - 1, int(frac * NUM_ZONES))
        prev_zone_idx = self._active_zone_idx
        if prev_zone_idx >= 0 and zone_idx != prev_zone_idx:
            prev_acc = self._zones.get(prev_zone_idx)
            if prev_acc is not None and prev_acc.samples > 0:
                self._current_lap_last_zone = self._build_live_zone_snapshot(
                    prev_zone_idx, prev_acc, self._last_lap_num
                )
        self._active_zone_idx = zone_idx

        dt_ms = (timestamp - self._last_sample_ts) * 1000.0 if self._last_sample_ts > 0 else 50.0
        self._last_sample_ts = timestamp

        if speed_kph > self._lap_top_speed:
            self._lap_top_speed = speed_kph

        accum = self._zones.get(zone_idx)
        if accum is None:
            accum = _ZoneAccum(zone_idx=zone_idx, enter_ts=timestamp)
            self._zones[zone_idx] = accum

        accum.record(
            dt_ms=dt_ms,
            speed_kph=speed_kph,
            throttle=throttle,
            brake=brake,
            gear=gear,
            surf_temps=surf_temps,
            brake_temps=brake_temps,
            wheel_slip_ratios=wheel_slip_ratios,
        )

    def _update_auto_braking_turns(self, lap_zones: dict[int, dict[str, Any]]) -> None:
        if self.track in TRACK_CORNER_MAP:
            return
        turn_num = 1
        mapping: dict[int, int] = {}
        in_brake_zone = False
        for z in range(NUM_ZONES):
            zd = lap_zones.get(z)
            if zd and zd.get("brk", 0.0) >= 0.35:
                if not in_brake_zone:
                    in_brake_zone = True
                    mapping[z] = turn_num
                    turn_num += 1
                else:
                    mapping[z] = turn_num - 1
            else:
                in_brake_zone = False
        if mapping:
            self._braking_turn_map = mapping

    def _diagnose_zone_loss(self, cur: dict[str, Any], ref: dict[str, Any]) -> str:
        reasons: list[str] = []
        if cur.get("lock_whl"):
            reasons.append(f"{cur['lock_whl']} lockup")
        elif cur.get("flag") == "front_lockup":
            reasons.append("front lockup")
        if cur.get("spin_whl"):
            reasons.append(f"{cur['spin_whl']} wheelspin")
        elif cur.get("flag") == "rear_wheelspin":
            reasons.append("rear wheelspin")
        apex_diff = cur["apex"] - ref["apex"]
        if apex_diff <= -4:
            reasons.append(f"slower apex ({apex_diff} km/h)")
        if cur.get("hes", 0) >= 2:
            reasons.append("exit throttle hesitation")
        if cur.get("t_c", 0) >= 104:
            reasons.append(f"{cur.get('t_whl', 'tyre')} peak {cur['t_c']}C")
        if cur.get("b_c", 0) >= 900:
            reasons.append(f"brakes {cur['b_c']}C")
        if not reasons:
            entry_diff = cur["entry"] - ref["entry"]
            if entry_diff <= -5:
                reasons.append(f"slower entry ({entry_diff} km/h)")
            else:
                reasons.append("slower exit/line")
        return ", ".join(reasons[:2])

    def _collect_slip_events(self, lap_zones: dict[int, dict[str, Any]]) -> list[str]:
        """Collect concise per-wheel lockup & wheelspin summaries (e.g., 'FL lockup into Turn 3-4')."""
        scored: list[tuple[float, str]] = []
        for z_idx, cur in lap_zones.items():
            corner = _short_corner_name(resolve_zone_label(self.track, z_idx, self._braking_turn_map))
            if cur.get("lock_whl"):
                mag = abs(float(cur.get("lock_slip") or 0.0))
                scored.append((mag, f"{cur['lock_whl']} lockup into {corner}"))
            if cur.get("spin_whl"):
                mag = abs(float(cur.get("spin_slip") or 0.0))
                scored.append((mag, f"{cur['spin_whl']} wheelspin on {corner} exit"))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        seen: set[str] = set()
        out: list[str] = []
        for _, text in scored:
            if text not in seen:
                seen.add(text)
                out.append(text)
            if len(out) >= 4:
                break
        return out

    def complete_lap(
        self,
        *,
        completed_lap_num: int,
        lap_time_ms: int,
        s1_ms: int = 0,
        s2_ms: int = 0,
        valid: bool = True,
        was_pit_lap: bool = False,
        flashback_used: bool = False,
        compound: str = "",
        setup_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Finalize micro-sectors for a completed lap and compute PB diffs.

        Returns the compact lap analysis dict for valid timed laps (or None for invalid/pit/out/flashback laps).
        """
        had_flashback = bool(flashback_used or self._flashback_lap or any(acc.flashback_tainted for acc in self._zones.values()))
        if self._active_zone_idx in self._zones and self._zones[self._active_zone_idx].samples > 0:
            self._current_lap_last_zone = self._build_live_zone_snapshot(
                self._active_zone_idx, self._zones[self._active_zone_idx], completed_lap_num
            )
        lap_zones = {idx: acc.to_compact() for idx, acc in self._zones.items() if acc.samples > 0}
        top_speed = int(round(self._lap_top_speed))
        self._zones.clear()
        self._lap_top_speed = 0.0
        self._last_lap_num = completed_lap_num + 1
        self._active_zone_idx = -1
        self._flashback_lap = False

        if had_flashback:
            self.last_flashback_skipped_lap = completed_lap_num
            return None

        # Ignore out-laps, pit laps, invalid laps, or zero/corrupt lap times
        if not valid or was_pit_lap or lap_time_ms <= 20_000:
            return None

        self._update_auto_braking_turns(lap_zones)
        s3_ms = max(0, lap_time_ms - s1_ms - s2_ms) if (s1_ms > 0 and s2_ms > 0) else 0
        slip_events = self._collect_slip_events(lap_zones)

        peak_tyre_c = max((int(z.get("t_c") or 0) for z in lap_zones.values()), default=0)
        peak_brake_c = max((int(z.get("b_c") or 0) for z in lap_zones.values()), default=0)

        # Choose reference PB: in Race sessions compare ONLY against Race session PB
        # (never fall back to low-fuel Time Trial all-time PB zones)
        is_race = self._is_race_session()
        ref_zones = self.session_pb_zones if is_race else (self.session_pb_zones or self.alltime_pb_zones)
        delta_session_ms = (lap_time_ms - self.session_pb_ms) if self.session_pb_ms > 0 else 0
        delta_alltime_ms = (
            None
            if is_race
            else ((lap_time_ms - self.alltime_pb_ms) if self.alltime_pb_ms > 0 else None)
        )

        losses: list[dict[str, Any]] = []
        gains: list[dict[str, Any]] = []
        if ref_zones:
            gain_candidates: list[tuple[int, int, int, dict[str, Any], dict[str, Any]]] = []
            for z_idx, cur in lap_zones.items():
                ref = ref_zones.get(z_idx)
                if not ref or ref.get("t", 0) <= 0 or cur.get("t", 0) <= 0:
                    continue
                loss_ms = cur["t"] - ref["t"]
                gain_ms = ref["t"] - cur["t"]
                apex_diff = int(cur["apex"] - ref["apex"])
                gain_candidates.append((int(gain_ms), apex_diff, z_idx, cur, ref))
                if loss_ms >= 35:  # Meaningful >= 0.035s loss in zone
                    entry: dict[str, Any] = {
                        "zone": resolve_zone_label(self.track, z_idx, self._braking_turn_map),
                        "loss_ms": int(loss_ms),
                        "apex_kph": cur["apex"],
                        "pb_apex_kph": ref["apex"],
                        "issue": self._diagnose_zone_loss(cur, ref),
                    }
                    if cur.get("lock_whl"):
                        entry["lockup_wheel"] = cur["lock_whl"]
                    if cur.get("spin_whl"):
                        entry["wheelspin_wheel"] = cur["spin_whl"]
                    losses.append(entry)
            losses.sort(key=lambda x: x["loss_ms"], reverse=True)
            gain_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for gain_ms, _apex_diff, z_idx, cur, ref in gain_candidates[:3]:
                gains.append(
                    {
                        "zone": resolve_zone_label(self.track, z_idx, self._braking_turn_map),
                        "gain_ms": int(gain_ms),
                        "apex_kph": cur["apex"],
                        "pb_apex_kph": ref["apex"],
                    }
                )
        else:
            # First timed lap of session with no prior PB: flag hotspots AND cleanest corners
            clean_candidates: list[tuple[int, int, int, dict[str, Any]]] = []
            for z_idx, cur in lap_zones.items():
                issues: list[str] = []
                if cur.get("lock_whl"):
                    issues.append(f"{cur['lock_whl']} lockup")
                if cur.get("spin_whl"):
                    issues.append(f"{cur['spin_whl']} wheelspin")
                if not issues and cur.get("flag"):
                    issues.append(cur["flag"].replace("_", " "))
                if cur.get("t_c", 0) >= 104:
                    issues.append(f"{cur.get('t_whl', 'tyre')} peak {cur['t_c']}C")
                if cur.get("hes", 0) >= 2:
                    issues.append("exit throttle hesitation")
                if issues:
                    entry = {
                        "zone": resolve_zone_label(self.track, z_idx, self._braking_turn_map),
                        "loss_ms": 0,
                        "apex_kph": cur["apex"],
                        "issue": ", ".join(issues[:2]),
                    }
                    if cur.get("lock_whl"):
                        entry["lockup_wheel"] = cur["lock_whl"]
                    if cur.get("spin_whl"):
                        entry["wheelspin_wheel"] = cur["spin_whl"]
                    losses.append(entry)
                else:
                    label = resolve_zone_label(self.track, z_idx, self._braking_turn_map)
                    is_named_corner = 0 if label.startswith("Sector ") else 1
                    clean_candidates.append((is_named_corner, int(cur["apex"]), z_idx, cur))
            clean_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _is_corner, _apex, z_idx, cur in clean_candidates[:3]:
                gains.append(
                    {
                        "zone": resolve_zone_label(self.track, z_idx, self._braking_turn_map),
                        "gain_ms": 0,
                        "apex_kph": cur["apex"],
                    }
                )

        is_new_session_pb = self.session_pb_ms == 0 or lap_time_ms < self.session_pb_ms
        if is_new_session_pb:
            self.session_pb_ms = lap_time_ms
            self.session_pb_zones = lap_zones

        is_new_alltime_pb = self.alltime_pb_ms == 0 or lap_time_ms < self.alltime_pb_ms
        if is_new_alltime_pb:
            self.alltime_pb_ms = lap_time_ms
            self.alltime_pb_zones = lap_zones

        self._valid_laps_completed += 1
        if losses:
            top_z = str(losses[0].get("zone") or "")
            if top_z:
                self._hotspot_counts[top_z] = self._hotspot_counts.get(top_z, 0) + 1
                if int(losses[0].get("loss_ms") or 0) >= self._worst_hotspot_ms:
                    self._worst_hotspot_ms = int(losses[0].get("loss_ms") or 0)
                    self._worst_hotspot_label = f"{top_z} ({losses[0].get('issue', '')})".strip()

        analysis: dict[str, Any] = {
            "track": self.track or "Unknown",
            "session_type": self.session_type or "Unknown",
            "lap_num": completed_lap_num,
            "lap_time_ms": lap_time_ms,
            "lap_time_str": format_lap_time_ms(lap_time_ms),
            "s1_ms": s1_ms,
            "s2_ms": s2_ms,
            "s3_ms": s3_ms,
            "delta_to_session_pb_ms": int(delta_session_ms),
            "delta_to_alltime_pb_ms": int(delta_alltime_ms) if delta_alltime_ms is not None else None,
            "is_new_session_pb": is_new_session_pb,
            "is_new_alltime_pb": is_new_alltime_pb,
            "top_speed_kph": top_speed,
            "compound": compound,
            "zones_recorded": len(lap_zones),
            "peak_tyre_temp_c": peak_tyre_c,
            "peak_brake_temp_c": peak_brake_c,
            "slip_events": slip_events,
            "biggest_losses": losses[:2],
            "biggest_gains": gains[:3],
        }
        self.last_lap_analysis = analysis
        return {
            "analysis": analysis,
            "pb_zones_compact": [lap_zones[k] for k in sorted(lap_zones.keys())],
            "setup_snapshot": setup_snapshot or {},
        }

    def get_lap_analysis(self) -> dict[str, Any]:
        """Return full lap analysis including biggest_losses, biggest_gains, and current_lap_last_zone."""
        out: dict[str, Any] = {
            "last_lap": self.last_lap_analysis or {"status": "no_completed_timed_lap_yet"},
        }
        live_zone = self.get_current_lap_last_zone()
        if live_zone is not None:
            out["current_lap_last_zone"] = live_zone
        if self.session_pb_ms > 0:
            out["session_pb"] = format_lap_time_ms(self.session_pb_ms)
        return out

    def get_session_summary(self) -> dict[str, Any] | None:
        """Compact standalone UDP session summary for End Session persistence."""
        if not self.track and self._valid_laps_completed == 0:
            return None
        top_hotspot = ""
        if self._hotspot_counts:
            most_freq_zone = max(self._hotspot_counts, key=lambda k: self._hotspot_counts[k])
            if self._worst_hotspot_label and self._worst_hotspot_label.startswith(most_freq_zone):
                top_hotspot = self._worst_hotspot_label
            else:
                top_hotspot = most_freq_zone
        elif self._worst_hotspot_label:
            top_hotspot = self._worst_hotspot_label
        return {
            "track": self.track or "Unknown",
            "session_type": self.session_type or "Session",
            "lap_count": self._valid_laps_completed,
            "best_lap_ms": self.session_pb_ms,
            "best_lap_str": format_lap_time_ms(self.session_pb_ms) if self.session_pb_ms > 0 else "",
            "top_corner_hotspot": top_hotspot,
        }

    def compact_last_lap_summary(self) -> dict[str, Any] | None:
        if not self.last_lap_analysis:
            return None
        a = self.last_lap_analysis
        out: dict[str, Any] = {
            "lap": a["lap_num"],
            "time": a["lap_time_str"],
            "delta_pb": format_delta_ms(a["delta_to_session_pb_ms"]),
            "top_kph": a["top_speed_kph"],
        }
        if a.get("biggest_losses"):
            out["top_loss"] = a["biggest_losses"][0]
        if a.get("slip_events"):
            out["slip_events"] = a["slip_events"][:2]
        return out


# ---------------------------------------------------------------------------
# Fast Synthetic Self-Test (used by `--test`, no live game required)
# ---------------------------------------------------------------------------


def self_test_micro_sectors() -> tuple[bool, str]:
    """Verify 20-zone Melbourne lap recording, corner labels, and PB diff accuracy."""
    tracker = MicroSectorTracker()
    tracker.configure_session("Melbourne", 5278.0, "Practice 3")

    # Lap 1 (baseline PB: 1:22.400)
    t = 100.0
    for z in range(NUM_ZONES):
        dist = (z + 0.5) / NUM_ZONES * 5278.0
        for step in range(4):
            t += 0.103
            apex = 193.0 if z == 12 else (130.0 if z == 2 else 260.0)
            tracker.ingest_sample(
                timestamp=t,
                lap_num=1,
                lap_distance_m=dist,
                speed_kph=apex if step == 2 else 285.0,
                throttle=0.0 if step == 1 else 1.0,
                brake=0.8 if step == 1 else 0.0,
                gear=4 if z == 12 else 6,
                surf_temps=(92, 91, 90, 90),
                brake_temps=(620, 620, 650, 650),
            )
    res1 = tracker.complete_lap(completed_lap_num=1, lap_time_ms=82_400, s1_ms=28_100, s2_ms=17_900, valid=True)
    if not res1:
        return False, "Baseline Lap 1 returned None."

    # Lap 2 (340ms slower in Melbourne Turn 9-10 [zone 12 / M13] with slower apex & RL 106C)
    for z in range(NUM_ZONES):
        dist = (z + 0.5) / NUM_ZONES * 5278.0
        step_dt = 0.188 if z == 12 else 0.103
        for step in range(4):
            t += step_dt
            apex = 181.0 if z == 12 else (130.0 if z == 2 else 260.0)
            surf = (106, 95, 92, 92) if z == 12 else (92, 91, 90, 90)
            tracker.ingest_sample(
                timestamp=t,
                lap_num=2,
                lap_distance_m=dist,
                speed_kph=apex if step == 2 else 285.0,
                throttle=0.5 if (z == 12 and step == 3) else (0.0 if step == 1 else 1.0),
                brake=0.8 if step == 1 else 0.0,
                gear=3 if z == 12 else 6,
                surf_temps=surf,
                brake_temps=(620, 620, 650, 650),
            )
    res2 = tracker.complete_lap(completed_lap_num=2, lap_time_ms=82_740, s1_ms=28_100, s2_ms=18_240, valid=True)
    if not res2:
        return False, "Lap 2 diff returned None."

    a2 = res2["analysis"]
    losses = a2.get("biggest_losses") or []
    if not losses:
        return False, "No time-loss zone detected on Lap 2."
    top = losses[0]
    if "Turn 9-10" not in top["zone"] or top["loss_ms"] < 250 or a2["delta_to_session_pb_ms"] != 340:
        return False, f"Unexpected diff result: {a2}"

    return True, (
        f"20 zones OK | Lap 2 {a2['lap_time_str']} (+0.340s) -> "
        f"{top['zone']} (+{top['loss_ms']} ms, {top['issue']})"
    )
