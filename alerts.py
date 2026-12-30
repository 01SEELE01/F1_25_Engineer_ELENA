"""Proactive race alert watcher with urgent vs. corner-gated separation & cooldown."""

from __future__ import annotations

import time

from telemetry_client import AlertSnapshot

_WET_WEATHERS = {"light rain", "heavy rain", "storm"}


class ProactiveAlertMonitor:
    """Detects critical race events with a 60-second per-alert cooldown.

    Separates urgent safety calls (Red Flag / SC / VSC — fire immediately) from
    normal calls (rain, damage, tyre wear, fuel — gated by "Don't Talk Mid-Corner").
    """

    def __init__(self, cooldown_sec: float = 60.0):
        self.cooldown_sec = cooldown_sec
        self._last_fired: dict[str, float] = {}
        self._prev_sc: str = "NONE"
        self._prev_red_flag: bool = False
        self._prev_weather: str = ""
        self._prev_fl_wing: int = 0
        self._prev_fr_wing: int = 0
        self._prev_floor: int = 0
        self._wear65_armed: bool = True
        self._wear75_armed: bool = True
        self._saw_positive_fuel: bool = False
        self._prev_session_ended: bool = False

    def _can_fire(self, key: str, now: float) -> bool:
        return (now - self._last_fired.get(key, 0.0)) >= self.cooldown_sec

    def _mark_fired(self, key: str, now: float) -> None:
        self._last_fired[key] = now

    def evaluate_categorized(self, snap: AlertSnapshot) -> tuple[list[str], list[str]]:
        """Return (urgent_alerts, normal_alerts)."""
        if not snap.active or snap.paused:
            return ([], [])

        if snap.session_ended:
            self._prev_session_ended = True
            return ([], [])

        if self._prev_session_ended:
            # New session resumed after CHQF/SEND (SSTA/LGOT): reset per-session baselines cleanly
            self._prev_session_ended = False
            self._last_fired.clear()
            self._prev_sc = "NONE"
            self._prev_red_flag = False
            self._prev_weather = ""
            self._prev_fl_wing = 0
            self._prev_fr_wing = 0
            self._prev_floor = 0
            self._wear65_armed = True
            self._wear75_armed = True
            self._saw_positive_fuel = False

        now = time.monotonic()
        urgent: list[str] = []
        normal: list[str] = []

        # 1. Red Flag / Safety Car / VSC -> ALWAYS URGENT (never held mid-corner)
        if snap.red_flag and not self._prev_red_flag:
            if self._can_fire("red_flag", now):
                urgent.append("[RACE ALERT] Red Flag deployed! Session suspended, slow down and return to pit lane.")
                self._mark_fired("red_flag", now)
        self._prev_red_flag = snap.red_flag

        if snap.safety_car != self._prev_sc:
            if snap.safety_car == "FULL_SC" and self._can_fire("safety_car", now):
                urgent.append("[RACE ALERT] Full Safety Car deployed! Watch your delta and consider pit window.")
                self._mark_fired("safety_car", now)
            elif snap.safety_car == "VSC" and self._can_fire("vsc", now):
                urgent.append("[RACE ALERT] Virtual Safety Car deployed! Stay positive on the delta.")
                self._mark_fired("vsc", now)
        self._prev_sc = snap.safety_car

        # 2. Weather / Track wetness / Incoming rain
        curr_w = snap.weather.strip()
        curr_wl = curr_w.lower()
        prev_wl = self._prev_weather.lower()
        if self._prev_weather and curr_wl != prev_wl:
            if curr_wl in _WET_WEATHERS and prev_wl not in _WET_WEATHERS:
                if self._can_fire("rain_now", now):
                    normal.append(f"[RACE ALERT] Track weather changed to {curr_w}. Watch grip and inter crossover.")
                    self._mark_fired("rain_now", now)
            elif curr_wl in ("heavy rain", "storm") and prev_wl == "light rain":
                if self._can_fire("rain_heavy", now):
                    normal.append(f"[RACE ALERT] Rain intensifying to {curr_w}. Standing water risk.")
                    self._mark_fired("rain_heavy", now)
            elif curr_wl not in _WET_WEATHERS and prev_wl in _WET_WEATHERS:
                if self._can_fire("track_drying", now):
                    normal.append(f"[RACE ALERT] Rain stopped, weather now {curr_w}. Track drying.")
                    self._mark_fired("track_drying", now)
        if curr_w:
            self._prev_weather = curr_w

        if curr_wl not in _WET_WEATHERS and snap.incoming_rain_pct >= 50:
            if self._can_fire("rain_forecast", now):
                eta = f" in ~{snap.incoming_rain_min} min" if snap.incoming_rain_min is not None else " soon"
                normal.append(f"[RACE ALERT] Incoming rain forecast ({snap.incoming_rain_pct}% chance{eta}).")
                self._mark_fired("rain_forecast", now)

        # 3. Front wing / Floor damage (>= 10% floor and >= 5% jump; None = unreported)
        dmg_parts: list[str] = []
        if (
            snap.fl_wing_damage is not None
            and snap.fl_wing_damage >= 10
            and snap.fl_wing_damage >= self._prev_fl_wing + 5
        ):
            dmg_parts.append(f"front-left wing {snap.fl_wing_damage}%")
        if (
            snap.fr_wing_damage is not None
            and snap.fr_wing_damage >= 10
            and snap.fr_wing_damage >= self._prev_fr_wing + 5
        ):
            dmg_parts.append(f"front-right wing {snap.fr_wing_damage}%")
        if (
            snap.floor_damage is not None
            and snap.floor_damage >= 10
            and snap.floor_damage >= self._prev_floor + 5
        ):
            dmg_parts.append(f"floor {snap.floor_damage}%")

        announce = bool(dmg_parts) and self._can_fire("aero_damage", now)

        if announce:
            normal.append(
                f"[RACE ALERT] Aero damage detected: {', '.join(dmg_parts)}."
            )
            self._mark_fired("aero_damage", now)

        if announce:
            if snap.fl_wing_damage is not None:
                self._prev_fl_wing = snap.fl_wing_damage
            if snap.fr_wing_damage is not None:
                self._prev_fr_wing = snap.fr_wing_damage
            if snap.floor_damage is not None:
                self._prev_floor = snap.floor_damage
        elif not dmg_parts:
            if snap.fl_wing_damage is not None:
                self._prev_fl_wing = min(self._prev_fl_wing, snap.fl_wing_damage)
            if snap.fr_wing_damage is not None:
                self._prev_fr_wing = min(self._prev_fr_wing, snap.fr_wing_damage)
            if snap.floor_damage is not None:
                self._prev_floor = min(self._prev_floor, snap.floor_damage)

        # 4. Worst tyre wear crossing 65% or 75%
        worst_corner, worst_wear = snap.max_tyre_wear
        if worst_wear < 50.0:
            self._wear65_armed = True
            self._wear75_armed = True

        if worst_wear >= 75.0 and self._wear75_armed and self._can_fire("tyre_75", now):
            normal.append(
                f"[RACE ALERT] Critical tyre wear: {worst_corner} at {worst_wear:.0f}%. Puncture/cliff risk."
            )
            self._wear75_armed = False
            self._wear65_armed = False
            self._mark_fired("tyre_75", now)
        elif worst_wear >= 65.0 and self._wear65_armed and self._can_fire("tyre_65", now):
            normal.append(
                f"[RACE ALERT] High tyre wear: {worst_corner} crossed {worst_wear:.0f}%. Manage tyres or prepare pit."
            )
            self._wear65_armed = False
            self._mark_fired("tyre_65", now)

        # 5. Fuel margin dropping below +0.3 laps
        if snap.fuel_margin_laps is not None:
            is_race = not snap.session_type or "race" in snap.session_type.lower()
            if snap.fuel_margin_laps >= 0.35:
                self._saw_positive_fuel = True
            if (
                is_race
                and self._saw_positive_fuel
                and snap.fuel_margin_laps < 0.3
                and self._can_fire("fuel_low", now)
            ):
                normal.append(
                    f"[RACE ALERT] Fuel margin critical at {snap.fuel_margin_laps:+.2f} laps. Lift and coast."
                )
                self._mark_fired("fuel_low", now)

        return (urgent, normal)
