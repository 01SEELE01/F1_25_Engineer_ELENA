"""Proactive race alert watcher with urgent vs. corner-gated separation & cooldown."""

from __future__ import annotations

import time

from state import Session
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
        self._prev_yellow_sectors: tuple[int, ...] = ()
        self._prev_blue_flag: bool = False
        self._prev_weather: str = ""
        self._prev_fl_wing: int = 0
        self._prev_fr_wing: int = 0
        self._prev_floor: int = 0
        self._wear65_armed: bool = True
        self._wear75_armed: bool = True
        self._blister_baselines: dict[str, int] = {}
        self._prev_drs_fault: bool = False
        self._prev_ers_fault: bool = False
        self._gearbox_50_announced: bool = False
        self._engine_50_announced: bool = False
        self._saw_positive_fuel: bool = False
        self._prev_session_ended: bool = False

    def _can_fire(self, key: str, now: float, cooldown: float | None = None) -> bool:
        if key not in self._last_fired:
            return True
        cd = self.cooldown_sec if cooldown is None else cooldown
        return (now - self._last_fired[key]) >= cd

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
            self._prev_yellow_sectors = ()
            self._prev_blue_flag = False
            self._prev_weather = ""
            self._prev_fl_wing = 0
            self._prev_fr_wing = 0
            self._prev_floor = 0
            self._wear65_armed = True
            self._wear75_armed = True
            self._blister_baselines.clear()
            self._prev_drs_fault = False
            self._prev_ers_fault = False
            self._gearbox_50_announced = False
            self._engine_50_announced = False
            self._saw_positive_fuel = False

        now = time.monotonic()
        sess = Session.from_name(snap.session_type)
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

        # 1b. Yellow Flag sectors (Race & Qualifying only, 25s cooldown)
        curr_yellow = tuple(sorted(set(snap.yellow_flag_sectors)))
        new_yellow = [s for s in curr_yellow if s not in self._prev_yellow_sectors]
        if new_yellow and sess in (Session.RACE, Session.QUALIFYING):
            if self._can_fire("yellow_flag", now, cooldown=25.0):
                if len(new_yellow) == 1:
                    sec_lbl = f"Sector {new_yellow[0]}"
                else:
                    sec_lbl = "Sectors " + ", ".join(str(s) for s in new_yellow)
                normal.append(f"[RACE ALERT] Yellow flag in {sec_lbl}. Caution, no overtaking.")
                self._mark_fired("yellow_flag", now)
        self._prev_yellow_sectors = curr_yellow

        # 1c. Blue Flag transition False -> True (Race only, 30s cooldown)
        if snap.blue_flag and not self._prev_blue_flag and sess is Session.RACE:
            if self._can_fire("blue_flag", now, cooldown=30.0):
                normal.append("[RACE ALERT] Blue flag! Faster car approaching behind, let them pass safely.")
                self._mark_fired("blue_flag", now)
        self._prev_blue_flag = bool(snap.blue_flag)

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

        # 4b. Tyre blistering (Race only, 90s cooldown, >=25% or +15pp per-wheel escalation)
        if snap.blisters_pct and sess is Session.RACE:
            blister_triggers: list[tuple[str, int]] = []
            for wheel, raw_pct in snap.blisters_pct.items():
                if not isinstance(raw_pct, (int, float)):
                    continue
                val = int(raw_pct)
                base = self._blister_baselines.get(wheel, 0)
                if base > 0 and val < 10:
                    self._blister_baselines[wheel] = 0
                    base = 0
                if (base == 0 and val >= 25) or (base > 0 and val >= base + 15):
                    blister_triggers.append((wheel, val))
            if blister_triggers and self._can_fire("blister", now, cooldown=90.0):
                blister_triggers.sort(key=lambda item: (-item[1], item[0]))
                parts = [f"{w} {v}%" for w, v in blister_triggers]
                normal.append(
                    f"[RACE ALERT] Tyre blistering detected: {', '.join(parts)}. Manage tyre temperatures."
                )
                for w, v in blister_triggers:
                    self._blister_baselines[w] = v
                self._mark_fired("blister", now)

        # 4c. Mechanical faults (Race & Qualifying, 60s cooldown; F2 has_ers=False suppresses ERS fault)
        if not snap.drs_fault:
            self._prev_drs_fault = False
        if not snap.ers_fault:
            self._prev_ers_fault = False
        if snap.gearbox_pct is not None and snap.gearbox_pct < 40:
            self._gearbox_50_announced = False
        if snap.engine_pct is not None and snap.engine_pct < 40:
            self._engine_50_announced = False

        if sess in (Session.RACE, Session.QUALIFYING):
            mech_parts: list[str] = []
            trig_drs = bool(snap.drs_fault and not self._prev_drs_fault)
            trig_ers = bool(snap.ers_fault and not self._prev_ers_fault and snap.has_ers is not False)
            trig_gbx = bool(
                snap.gearbox_pct is not None and snap.gearbox_pct >= 50 and not self._gearbox_50_announced
            )
            trig_eng = bool(
                snap.engine_pct is not None and snap.engine_pct >= 50 and not self._engine_50_announced
            )
            if trig_drs:
                mech_parts.append("DRS fault")
            if trig_ers:
                mech_parts.append("ERS fault")
            if trig_gbx:
                mech_parts.append(f"gearbox damage {snap.gearbox_pct}%")
            if trig_eng:
                mech_parts.append(f"engine damage {snap.engine_pct}%")

            if mech_parts and self._can_fire("mech_fault", now, cooldown=60.0):
                normal.append(
                    f"[RACE ALERT] Mechanical fault detected: {', '.join(mech_parts)}."
                )
                self._mark_fired("mech_fault", now)
                if trig_drs:
                    self._prev_drs_fault = True
                if trig_ers:
                    self._prev_ers_fault = True
                if trig_gbx:
                    self._gearbox_50_announced = True
                if trig_eng:
                    self._engine_50_announced = True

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
