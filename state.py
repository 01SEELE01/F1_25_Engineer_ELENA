"""Pure stdlib typed race-state model for F125_RaceEngineer (Audit Step 5).

Single owner of:
- `Session` enum (`from_udp`, `from_name`)
- `SafetyCar` enum (`from_udp`, `from_value`)
- `Damage` frozen dataclass (`None` = not reported; `0` = explicitly 0%)
- `RaceState` frozen dataclass + `merge_race_states` + `to_alert_snapshot`
- `AlertSnapshot` normalized alert payload

Architectural rule: stdlib-only (`dataclasses`, `enum`, `typing`), zero I/O,
zero network calls, and zero imports from `main.py` or `telemetry_client.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Session(Enum):
    """Canonical F1 25 session categories."""

    UNKNOWN = "unknown"
    PRACTICE = "practice"
    QUALIFYING = "qualifying"
    RACE = "race"
    TIME_TRIAL = "time_trial"

    @classmethod
    def from_udp(cls, type_id: int) -> "Session":
        """Map F1 25 UDP Packet 1 `m_sessionType` ID to a canonical `Session`."""
        if not isinstance(type_id, int) or isinstance(type_id, bool):
            return cls.UNKNOWN
        if 1 <= type_id <= 4:
            return cls.PRACTICE
        if 5 <= type_id <= 14:
            return cls.QUALIFYING
        if 15 <= type_id <= 17:
            return cls.RACE
        if type_id == 18:
            return cls.TIME_TRIAL
        return cls.UNKNOWN

    @classmethod
    def from_name(cls, name: str) -> "Session":
        """Single authoritative string classifier for F1 25 session names."""
        raw = (name or "").strip()
        if not raw:
            return cls.UNKNOWN
        low = raw.lower()
        if low in ("unknown", "none", "n/a"):
            return cls.UNKNOWN
        if low.isdigit():
            return cls.from_udp(int(low))

        norm = " ".join(low.replace("_", " ").replace("-", " ").split())
        if norm in ("time trial", "timetrial", "tt") or "time trial" in norm:
            return cls.TIME_TRIAL
        if (
            norm in ("q1", "q2", "q3", "short q", "osq")
            or "quali" in norm
            or "shootout" in norm
        ):
            return cls.QUALIFYING
        if norm in ("p1", "p2", "p3", "short p") or "practice" in norm:
            return cls.PRACTICE
        if "race" in norm or norm == "sprint" or norm.startswith("sprint "):
            return cls.RACE
        return cls.UNKNOWN


class SafetyCar(Enum):
    """Canonical F1 25 safety car states."""

    NONE = "NONE"
    FULL_SC = "FULL_SC"
    VSC = "VSC"
    FORMATION = "FORMATION"

    @classmethod
    def from_udp(cls, code: int) -> "SafetyCar":
        """Map F1 25 UDP Packet 1 `m_safetyCarStatus` byte to `SafetyCar`."""
        if not isinstance(code, int) or isinstance(code, bool):
            return cls.NONE
        if code == 1:
            return cls.FULL_SC
        if code == 2:
            return cls.VSC
        if code == 3:
            return cls.FORMATION
        return cls.NONE

    @classmethod
    def from_value(cls, val: Any) -> "SafetyCar | None":
        """Strict parser for explicit safety-car status values (returns None if unrecognized)."""
        if isinstance(val, cls):
            return val
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, int):
            if val in (0, 1, 2, 3):
                return cls.from_udp(val)
            return None
        if isinstance(val, str):
            norm = "_".join(val.strip().upper().replace("-", " ").replace("_", " ").split())
            if norm in ("NONE", "0", "NO_SAFETY_CAR", "CLEAR", "FALSE"):
                return cls.NONE
            if norm in ("FULL_SC", "FULL", "FULL_SAFETY_CAR", "SAFETY_CAR", "SC", "1"):
                return cls.FULL_SC
            if norm in ("VSC", "VIRTUAL", "VIRTUAL_SAFETY_CAR", "2"):
                return cls.VSC
            if norm in ("FORMATION", "FORMATION_LAP", "3"):
                return cls.FORMATION
        return None


@dataclass(frozen=True)
class Damage:
    """Typed car damage readings (`None` = not reported; `0` = explicitly 0%)."""

    wing_fl: int | None = None
    wing_fr: int | None = None
    floor: int | None = None
    drs_fault: bool = False
    ers_fault: bool = False
    gearbox_pct: int | None = None
    engine_pct: int | None = None
    blisters_pct: dict[str, int] | None = None

    def merge(self, fallback: "Damage") -> "Damage":
        """Prefer non-None readings from `self`, falling back to `fallback`."""
        return Damage(
            wing_fl=self.wing_fl if self.wing_fl is not None else fallback.wing_fl,
            wing_fr=self.wing_fr if self.wing_fr is not None else fallback.wing_fr,
            floor=self.floor if self.floor is not None else fallback.floor,
            drs_fault=self.drs_fault or fallback.drs_fault,
            ers_fault=self.ers_fault or fallback.ers_fault,
            gearbox_pct=self.gearbox_pct if self.gearbox_pct is not None else fallback.gearbox_pct,
            engine_pct=self.engine_pct if self.engine_pct is not None else fallback.engine_pct,
            blisters_pct=(
                dict(self.blisters_pct)
                if self.blisters_pct is not None
                else (dict(fallback.blisters_pct) if fallback.blisters_pct is not None else None)
            ),
        )


@dataclass
class AlertSnapshot:
    """Minimal telemetry snapshot evaluated by the proactive alert watcher.

    `fl_wing_damage`, `fr_wing_damage`, and `floor_damage` use `None` to mean
    unreported by the current telemetry source (distinct from explicit `0`).
    """

    active: bool = False
    paused: bool = False
    track: str = ""
    session_type: str = ""
    safety_car: str = "NONE"  # NONE | FULL_SC | VSC | FORMATION
    red_flag: bool = False
    yellow_flag_sectors: tuple[int, ...] = ()
    blue_flag: bool = False
    weather: str = "Clear"
    incoming_rain_pct: int = 0
    incoming_rain_min: int | None = None
    fl_wing_damage: int | None = None
    fr_wing_damage: int | None = None
    floor_damage: int | None = None
    blisters_pct: dict[str, int] | None = None
    drs_fault: bool = False
    ers_fault: bool = False
    gearbox_pct: int | None = None
    engine_pct: int | None = None
    has_ers: bool | None = None
    tyre_wear: dict[str, float] = field(default_factory=dict)  # RL, RR, FL, FR (%)
    fuel_margin_laps: float | None = None
    brake: float = 0.0
    steer: float = 0.0
    on_track: bool = False
    driver_status: int = 0
    speed_kph: float = 0.0
    peak_tyre_temp_c: int = 0
    peak_brake_temp_c: int = 0
    timestamp: float = 0.0
    session_ended: bool = False

    @property
    def max_tyre_wear(self) -> tuple[str, float]:
        if not self.tyre_wear:
            return ("", 0.0)
        corner = max(self.tyre_wear, key=lambda k: self.tyre_wear[k])
        return corner, self.tyre_wear[corner]


@dataclass(frozen=True)
class RaceState:
    """Immutable, typed race-state snapshot where `None` means unreported."""

    # Session metadata
    session: Session = Session.UNKNOWN
    session_name: str = ""
    formula: str = "Unknown"
    has_ers: bool | None = None
    track: str = ""
    speed_unit: str = "KPH"
    session_ended: bool | None = None
    active: bool = False
    paused: bool | None = None

    # Flags
    safety_car: SafetyCar | None = None
    red_flag: bool | None = None
    yellow_flag_sectors: tuple[int, ...] = ()
    blue_flag: bool = False

    # Weather
    weather: str | None = None
    incoming_rain_pct: int | None = None
    incoming_rain_min: int | None = None

    # Car health & consumables
    damage: Damage = field(default_factory=Damage)
    tyre_wear: dict[str, float] | None = None
    blisters_pct: dict[str, int] | None = None
    fuel_margin_laps: float | None = None
    peak_tyre_temp_c: int | None = None
    peak_brake_temp_c: int | None = None

    # Motion & controls
    brake: float | None = None
    steer: float | None = None
    on_track: bool | None = None
    driver_status: int | None = None
    speed_kph: float | None = None
    timestamp: float = 0.0

    def to_alert_snapshot(self) -> AlertSnapshot:
        """Project this typed `RaceState` into a backward-compatible `AlertSnapshot`."""
        return AlertSnapshot(
            active=self.active,
            paused=bool(self.paused) if self.paused is not None else False,
            track=self.track,
            session_type=self.session_name,
            safety_car=self.safety_car.value if self.safety_car is not None else SafetyCar.NONE.value,
            red_flag=bool(self.red_flag) if self.red_flag is not None else False,
            yellow_flag_sectors=tuple(self.yellow_flag_sectors),
            blue_flag=bool(self.blue_flag),
            weather=self.weather if self.weather is not None else "Clear",
            incoming_rain_pct=self.incoming_rain_pct if self.incoming_rain_pct is not None else 0,
            incoming_rain_min=self.incoming_rain_min,
            fl_wing_damage=self.damage.wing_fl,
            fr_wing_damage=self.damage.wing_fr,
            floor_damage=self.damage.floor,
            blisters_pct=(
                dict(self.blisters_pct)
                if self.blisters_pct is not None
                else (dict(self.damage.blisters_pct) if self.damage.blisters_pct is not None else None)
            ),
            drs_fault=bool(self.damage.drs_fault),
            ers_fault=bool(self.damage.ers_fault),
            gearbox_pct=self.damage.gearbox_pct,
            engine_pct=self.damage.engine_pct,
            has_ers=self.has_ers,
            tyre_wear=dict(self.tyre_wear) if self.tyre_wear is not None else {},
            fuel_margin_laps=self.fuel_margin_laps,
            brake=self.brake if self.brake is not None else 0.0,
            steer=self.steer if self.steer is not None else 0.0,
            on_track=bool(self.on_track) if self.on_track is not None else False,
            driver_status=self.driver_status if self.driver_status is not None else 0,
            speed_kph=self.speed_kph if self.speed_kph is not None else 0.0,
            peak_tyre_temp_c=self.peak_tyre_temp_c if self.peak_tyre_temp_c is not None else 0,
            peak_brake_temp_c=self.peak_brake_temp_c if self.peak_brake_temp_c is not None else 0,
            timestamp=self.timestamp,
            session_ended=bool(self.session_ended) if self.session_ended is not None else False,
        )


def _known_formula(val: str) -> str:
    cleaned = (val or "").strip()
    return "" if (not cleaned or cleaned.lower() == "unknown") else cleaned


def merge_race_states(primary: RaceState, fallback: RaceState) -> RaceState:
    """Merge two `RaceState` snapshots with explicit precedence.

    Non-`None` fields from `primary` win; `None` (unreported) fields fall back to
    `fallback` so partial updates never zero out previously reported telemetry.
    """
    return RaceState(
        session=primary.session if primary.session is not Session.UNKNOWN else fallback.session,
        session_name=primary.session_name or fallback.session_name,
        formula=_known_formula(primary.formula) or _known_formula(fallback.formula) or "Unknown",
        has_ers=primary.has_ers if primary.has_ers is not None else fallback.has_ers,
        track=primary.track or fallback.track,
        speed_unit=primary.speed_unit if primary.speed_unit in ("MPH", "KPH") else fallback.speed_unit,
        session_ended=primary.session_ended if primary.session_ended is not None else fallback.session_ended,
        active=primary.active or fallback.active,
        paused=primary.paused if primary.paused is not None else fallback.paused,
        safety_car=primary.safety_car if primary.safety_car is not None else fallback.safety_car,
        red_flag=primary.red_flag if primary.red_flag is not None else fallback.red_flag,
        yellow_flag_sectors=(
            primary.yellow_flag_sectors if primary.yellow_flag_sectors else fallback.yellow_flag_sectors
        ),
        blue_flag=primary.blue_flag or fallback.blue_flag,
        weather=primary.weather if primary.weather is not None else fallback.weather,
        incoming_rain_pct=(
            primary.incoming_rain_pct if primary.incoming_rain_pct is not None else fallback.incoming_rain_pct
        ),
        incoming_rain_min=(
            primary.incoming_rain_min if primary.incoming_rain_min is not None else fallback.incoming_rain_min
        ),
        damage=primary.damage.merge(fallback.damage),
        tyre_wear=(
            dict(primary.tyre_wear)
            if primary.tyre_wear is not None
            else (dict(fallback.tyre_wear) if fallback.tyre_wear is not None else None)
        ),
        blisters_pct=(
            dict(primary.blisters_pct)
            if primary.blisters_pct is not None
            else (dict(fallback.blisters_pct) if fallback.blisters_pct is not None else None)
        ),
        fuel_margin_laps=(
            primary.fuel_margin_laps if primary.fuel_margin_laps is not None else fallback.fuel_margin_laps
        ),
        peak_tyre_temp_c=(
            primary.peak_tyre_temp_c if primary.peak_tyre_temp_c is not None else fallback.peak_tyre_temp_c
        ),
        peak_brake_temp_c=(
            primary.peak_brake_temp_c if primary.peak_brake_temp_c is not None else fallback.peak_brake_temp_c
        ),
        brake=primary.brake if primary.brake is not None else fallback.brake,
        steer=primary.steer if primary.steer is not None else fallback.steer,
        on_track=primary.on_track if primary.on_track is not None else fallback.on_track,
        driver_status=primary.driver_status if primary.driver_status is not None else fallback.driver_status,
        speed_kph=primary.speed_kph if primary.speed_kph is not None else fallback.speed_kph,
        timestamp=primary.timestamp if primary.timestamp > 0.0 else fallback.timestamp,
    )
