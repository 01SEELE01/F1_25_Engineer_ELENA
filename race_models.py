"""Composable 2-Tier Deterministic Pit-Wall Engine for F1 25 AI Race Engineer.

Pure Python, zero heavy dependencies, <0.05% CPU, 0% GPU.
Runs 10 focused, single-output deterministic telemetry/tactical models:
  Tier 1 (Telemetry Specialists):
    1. tyre_wear       - per-wheel wear rate (%/lap), worst wheel, cliff lap (65%)
    2. tyre_thermal    - compound-aware tyre temps (slicks/inter/wet) & brake temps
    3. fuel            - rolling kg/lap burn, margin laps, push/nominal/lift-and-coast
    4. ers             - battery %, state, overtake/defense tactical readiness
    5. gaps            - ahead/behind gaps, closing rates (s/lap), sub-second spoken labels
    6. weather         - condensed weather & rain/inters crossover horizon
    7. car_health      - Packet 10 aero/wing/floor/gearbox damage verdict
    8. driver_inputs   - top micro-sector corner/slip issue + active track watchout
  Tier 2 (Composed Tactical Models):
    9. overtake_defense - consumes gaps + ers + tyre_wear -> battle verdict & laps to DRS
   10. pit_strategy     - consumes tyre_wear + gaps + weather + car_health + race_state
                          -> pit loss (21s green vs 13s VSC/SC), undercut/overcut, final-lap guard
"""

from __future__ import annotations

import math
from typing import Any

from track_knowledge import get_primary_overtake_zone, get_track_profile

WHEEL_ORDER = ("RL", "RR", "FL", "FR")
TYRE_CLIFF_PCT = 65.0
TYRE_PUNCTURE_PCT = 85.0
DEFAULT_RACE_FUEL_BURN_KG = 1.65
NORMAL_PIT_LOSS_S = 21.0
SC_VSC_PIT_LOSS_S = 13.0

MODEL_NAMES = (
    "tyre_wear",
    "tyre_thermal",
    "fuel",
    "ers",
    "gaps",
    "weather",
    "car_health",
    "driver_inputs",
    "overtake_defense",
    "pit_strategy",
)


def _is_tt(session_type: str) -> bool:
    low = (session_type or "").strip().lower().replace("_", " ").replace("-", " ")
    return low in ("time trial", "timetrial", "tt", "18") or "time trial" in low


def _is_race(session_type: str) -> bool:
    low = (session_type or "").strip().lower()
    return bool(low) and "race" in low


def format_gap_spoken(gap_s: float | None) -> str:
    """Format gaps unambiguously so voice models never misread 0.1s as 'one second' or 1.5s as 'fifteen seconds'."""
    if gap_s is None or not math.isfinite(gap_s) or gap_s <= 0.0:
        return ""
    tenths = int(round(gap_s * 10.0))
    if tenths <= 0:
        return f"{gap_s:.2f}s (under 1 tenth)"
    if tenths < 10:
        unit = "tenth" if tenths == 1 else "tenths"
        return f"{tenths / 10.0:.1f}s ({tenths} {unit})"
    if tenths < 100:
        whole, frac = divmod(tenths, 10)
        if frac == 0:
            unit = "second" if whole == 1 else "seconds"
            return f"{whole}.0s ({whole} {unit})"
        return f"{whole}.{frac}s ({whole} point {frac} seconds)"
    return f"{gap_s:.1f}s"


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return sum(vals) / len(vals)


class PitWallModelEngine:
    """Stateful, zero-dependency 2-tier deterministic pit-wall model engine."""

    def __init__(self) -> None:
        self.track: str = ""
        self.session_type: str = ""
        self.session_uid: int = 0
        self.formula: str = "Unknown"
        self.has_ers: bool | None = None
        self._last_lap_seen: int = 0
        self._prev_wear: dict[str, float] = {}
        self._wear_rates_by_wheel: dict[str, list[float]] = {w: [] for w in WHEEL_ORDER}
        self._prev_fuel_kg: float | None = None
        self._fuel_burns: list[float] = []
        self._prev_gap_ahead_s: float | None = None
        self._prev_gap_behind_s: float | None = None
        self._closing_ahead_rates: list[float] = []
        self._closing_behind_rates: list[float] = []
        self._last_output: dict[str, Any] = {}

    def reset(self) -> None:
        """Clear all rolling lap-over-lap deltas cleanly."""
        self.formula = "Unknown"
        self.has_ers = None
        self._last_lap_seen = 0
        self._prev_wear = {}
        self._wear_rates_by_wheel = {w: [] for w in WHEEL_ORDER}
        self._prev_fuel_kg = None
        self._fuel_burns = []
        self._prev_gap_ahead_s = None
        self._prev_gap_behind_s = None
        self._closing_ahead_rates = []
        self._closing_behind_rates = []
        self._last_output = {}

    def configure_session(
        self,
        track: str,
        session_type: str = "",
        session_uid: int = 0,
        *,
        formula: str = "",
        has_ers: bool | None = None,
    ) -> None:
        """Reset engine state on track, session_type, or session_uid change."""
        session_type = (session_type or "").strip().lower()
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
            self.reset()
        else:
            if track:
                self.track = track
            if session_type:
                self.session_type = session_type
            if session_uid:
                self.session_uid = int(session_uid)

        norm_formula = (formula or "").strip()
        if norm_formula and norm_formula.lower() != "unknown":
            self.formula = norm_formula
        elif not self.formula:
            self.formula = "Unknown"
        if has_ers is not None:
            self.has_ers = bool(has_ers)
        elif norm_formula and norm_formula.lower() != "unknown":
            self.has_ers = norm_formula.lower() != "f2"

    def _update_lap_deltas(
        self,
        *,
        lap: int,
        wear_pct: dict[str, float],
        fuel_kg: float | None,
        gap_ahead_s: float | None,
        gap_behind_s: float | None,
        is_race: bool,
    ) -> None:
        """Track lap-over-lap wear, fuel burn, and gap closing rates cleanly."""
        if lap <= 0:
            return

        # Detect mid-lap or pit-stop fresh tyre change (any wheel drops > 10%)
        if wear_pct and self._prev_wear:
            for w in WHEEL_ORDER:
                if w in wear_pct and w in self._prev_wear:
                    if (wear_pct[w] - self._prev_wear[w]) < -10.0:
                        self._wear_rates_by_wheel = {k: [] for k in WHEEL_ORDER}
                        self._prev_wear = dict(wear_pct)
                        break

        if self._last_lap_seen == 0:
            self._last_lap_seen = lap
            if wear_pct:
                self._prev_wear = dict(wear_pct)
            if fuel_kg is not None:
                self._prev_fuel_kg = fuel_kg
            if is_race:
                if gap_ahead_s is not None and gap_ahead_s > 0:
                    self._prev_gap_ahead_s = gap_ahead_s
                if gap_behind_s is not None and gap_behind_s > 0:
                    self._prev_gap_behind_s = gap_behind_s
            return

        if lap <= self._last_lap_seen:
            # Same lap (or flashback rewind): keep baseline intact without double-counting
            if not self._prev_wear and wear_pct:
                self._prev_wear = dict(wear_pct)
            if self._prev_fuel_kg is None and fuel_kg is not None:
                self._prev_fuel_kg = fuel_kg
            return

        lap_span = lap - self._last_lap_seen
        if 1 <= lap_span <= 5:
            # 1. Per-wheel wear delta (%/lap)
            if wear_pct and self._prev_wear:
                for w in WHEEL_ORDER:
                    if w in wear_pct and w in self._prev_wear:
                        d_wear = (wear_pct[w] - self._prev_wear[w]) / lap_span
                        if 0.0 <= d_wear <= 25.0:
                            hist = self._wear_rates_by_wheel[w]
                            hist.append(d_wear)
                            if len(hist) > 4:
                                del hist[0]

            # 2. Fuel burn delta (kg/lap)
            if fuel_kg is not None and self._prev_fuel_kg is not None:
                d_fuel = (self._prev_fuel_kg - fuel_kg) / lap_span
                if 0.3 <= d_fuel <= 4.0:
                    self._fuel_burns.append(d_fuel)
                    if len(self._fuel_burns) > 4:
                        del self._fuel_burns[0]

            # 3. Race gap closing rates (s/lap; positive = closing)
            if is_race:
                if (
                    gap_ahead_s is not None
                    and self._prev_gap_ahead_s is not None
                    and gap_ahead_s > 0
                    and self._prev_gap_ahead_s > 0
                ):
                    closing_a = (self._prev_gap_ahead_s - gap_ahead_s) / lap_span
                    if abs(closing_a) <= 6.0:
                        self._closing_ahead_rates.append(closing_a)
                        if len(self._closing_ahead_rates) > 3:
                            del self._closing_ahead_rates[0]

                if (
                    gap_behind_s is not None
                    and self._prev_gap_behind_s is not None
                    and gap_behind_s > 0
                    and self._prev_gap_behind_s > 0
                ):
                    closing_b = (self._prev_gap_behind_s - gap_behind_s) / lap_span
                    if abs(closing_b) <= 6.0:
                        self._closing_behind_rates.append(closing_b)
                        if len(self._closing_behind_rates) > 3:
                            del self._closing_behind_rates[0]

        self._last_lap_seen = lap
        if wear_pct:
            self._prev_wear = dict(wear_pct)
        if fuel_kg is not None:
            self._prev_fuel_kg = fuel_kg
        if is_race:
            self._prev_gap_ahead_s = gap_ahead_s if (gap_ahead_s is not None and gap_ahead_s > 0) else None
            self._prev_gap_behind_s = gap_behind_s if (gap_behind_s is not None and gap_behind_s > 0) else None

    # -----------------------------------------------------------------------
    # Tier 1: Telemetry Specialist Models (1..8)
    # -----------------------------------------------------------------------

    def _model_tyre_wear(
        self,
        *,
        wear_pct: dict[str, float],
        age_laps: int,
        compound: str,
        lap: int,
        is_tt: bool,
    ) -> dict[str, Any]:
        if is_tt:
            return {
                "verdict": "Time Trial — tyre wear disabled",
                "worst_wheel": None,
                "worst_wear_pct": 0.0,
                "rate_pct_per_lap": {},
                "worst_rate_pct_per_lap": 0.0,
                "cliff_threshold_pct": TYRE_CLIFF_PCT,
                "laps_to_cliff": None,
                "cliff_lap": None,
            }

        clean_wear = {
            w: round(float(wear_pct[w]), 1)
            for w in WHEEL_ORDER
            if w in wear_pct and isinstance(wear_pct[w], (int, float)) and math.isfinite(float(wear_pct[w]))
        }
        if not clean_wear:
            return {
                "verdict": "No tyre wear data yet",
                "worst_wheel": None,
                "worst_wear_pct": None,
                "rate_pct_per_lap": {},
                "worst_rate_pct_per_lap": None,
                "cliff_threshold_pct": TYRE_CLIFF_PCT,
                "laps_to_cliff": None,
                "cliff_lap": None,
            }

        rates: dict[str, float] = {}
        for w, val in clean_wear.items():
            avg_r = _mean(self._wear_rates_by_wheel.get(w, []))
            if avg_r is not None and avg_r > 0.0:
                rates[w] = round(avg_r, 2)
            elif age_laps >= 1 and val > 0.0:
                rates[w] = round(val / float(age_laps), 2)
            else:
                rates[w] = 0.0

        worst_wheel = max(clean_wear, key=lambda k: clean_wear[k])
        worst_wear = clean_wear[worst_wheel]
        worst_rate = rates.get(worst_wheel, 0.0)

        laps_to_cliff: float | None = None
        cliff_lap: int | None = None
        if worst_wear >= TYRE_CLIFF_PCT:
            laps_to_cliff = 0.0
            cliff_lap = lap if lap > 0 else None
        elif worst_rate >= 0.1:
            laps_to_cliff = round((TYRE_CLIFF_PCT - worst_wear) / worst_rate, 1)
            cliff_lap = int(lap + math.floor(laps_to_cliff)) if lap > 0 else None

        comp_tag = f" {compound}" if compound else ""
        if worst_wear >= TYRE_PUNCTURE_PCT:
            verdict = f"PUNCTURE RISK — {worst_wheel}{comp_tag} at {worst_wear:.0f}% (box immediately)"
        elif worst_wear >= TYRE_CLIFF_PCT:
            verdict = f"AT CLIFF — {worst_wheel}{comp_tag} at {worst_wear:.0f}% ({worst_rate:.1f}%/lap)"
        elif laps_to_cliff is not None:
            cliff_txt = f" (Lap {cliff_lap})" if cliff_lap else ""
            verdict = (
                f"{worst_wheel}{comp_tag} {worst_wear:.0f}% ({worst_rate:.1f}%/lap) — "
                f"~{laps_to_cliff:.1f} laps to 65% cliff{cliff_txt}"
            )
        else:
            verdict = f"{worst_wheel}{comp_tag} {worst_wear:.0f}% (nominal)"

        return {
            "verdict": verdict,
            "compound": compound or None,
            "age_laps": age_laps,
            "wear_pct": clean_wear,
            "worst_wheel": worst_wheel,
            "worst_wear_pct": worst_wear,
            "rate_pct_per_lap": rates,
            "worst_rate_pct_per_lap": worst_rate,
            "cliff_threshold_pct": TYRE_CLIFF_PCT,
            "laps_to_cliff": laps_to_cliff,
            "cliff_lap": cliff_lap,
        }

    def _model_tyre_thermal(
        self,
        *,
        surface_c: dict[str, Any],
        inner_c: dict[str, Any],
        brakes_c: dict[str, Any],
        compound: str,
        blisters_pct: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        comp_low = (compound or "").strip().lower()
        if "wet" in comp_low:
            cold_max, nom_max, hot_max = 50, 80, 89
            comp_class = "wet"
        elif "inter" in comp_low:
            cold_max, nom_max, hot_max = 60, 90, 99
            comp_class = "inter"
        else:
            cold_max, nom_max, hot_max = 75, 102, 111
            comp_class = "slick"

        temps_src = surface_c if surface_c else inner_c
        tyre_vals = {
            w: int(temps_src[w])
            for w in WHEEL_ORDER
            if w in temps_src and isinstance(temps_src[w], (int, float))
        }
        brake_vals = {
            w: int(brakes_c[w])
            for w in WHEEL_ORDER
            if w in brakes_c and isinstance(brakes_c[w], (int, float))
        }

        if tyre_vals:
            peak_wheel = max(tyre_vals, key=lambda k: tyre_vals[k])
            peak_tyre_c = tyre_vals[peak_wheel]
            if peak_tyre_c < cold_max:
                tyre_status = "cold"
            elif peak_tyre_c <= nom_max:
                tyre_status = "nominal"
            elif peak_tyre_c <= hot_max:
                tyre_status = "hot"
            else:
                tyre_status = "critical"
        else:
            peak_wheel = None
            peak_tyre_c = None
            tyre_status = "unknown"

        if brake_vals:
            peak_brake_c = max(brake_vals.values())
            if peak_brake_c >= 1020:
                brake_status = "critical"
            elif peak_brake_c >= 950:
                brake_status = "hot"
            else:
                brake_status = "nominal"
        else:
            peak_brake_c = None
            brake_status = "unknown"

        blister_vals = {
            w: int(blisters_pct[w])
            for w in WHEEL_ORDER
            if isinstance(blisters_pct, dict) and w in blisters_pct and isinstance(blisters_pct[w], (int, float))
        }
        if blister_vals:
            peak_blister_wheel = max(blister_vals, key=lambda k: blister_vals[k])
            peak_blister_pct: int | None = blister_vals[peak_blister_wheel]
        else:
            peak_blister_wheel = None
            peak_blister_pct = None

        blister_tag = (
            f"blistering {peak_blister_wheel} {peak_blister_pct}%"
            if (peak_blister_pct is not None and peak_blister_pct >= 25)
            else ""
        )

        if tyre_status == "unknown" and brake_status == "unknown":
            verdict = f"Blistering — {blister_tag}" if blister_tag else "No thermal data yet"
        else:
            t_lbl = (
                f"{comp_class}s {peak_tyre_c}C {peak_wheel} ({tyre_status})"
                if peak_tyre_c is not None
                else "tyres n/a"
            )
            b_lbl = (
                f"brakes {peak_brake_c}C ({brake_status})"
                if peak_brake_c is not None
                else "brakes n/a"
            )
            suffix = f", {blister_tag}" if blister_tag else ""
            if tyre_status == "critical" or brake_status == "critical":
                verdict = f"CRITICAL — {t_lbl}, {b_lbl}{suffix}"
            elif tyre_status == "hot" or brake_status == "hot":
                verdict = f"Hot — {t_lbl}, {b_lbl}{suffix}"
            elif tyre_status == "cold":
                verdict = f"Cold tyres — {t_lbl}, {b_lbl}{suffix}"
            else:
                verdict = f"Nominal — {t_lbl}, {b_lbl}{suffix}"

        out: dict[str, Any] = {
            "verdict": verdict,
            "compound_class": comp_class,
            "tyre_status": tyre_status,
            "peak_tyre_c": peak_tyre_c,
            "peak_tyre_wheel": peak_wheel,
            "brake_status": brake_status,
            "peak_brake_c": peak_brake_c,
            "peak_blister_pct": peak_blister_pct,
            "peak_blister_wheel": peak_blister_wheel,
        }
        if blister_vals:
            out["blisters_pct"] = blister_vals
        return out

    def _model_fuel(
        self,
        *,
        fuel_kg: float | None,
        fuel_margin_laps: float | None,
        lap: int,
        is_tt: bool,
        is_race: bool,
    ) -> dict[str, Any]:
        if is_tt:
            return {
                "verdict": "Time Trial — 0-burn fixed fuel (no fuel management)",
                "mode": "time_trial",
                "kg_per_lap": 0.0,
                "fuel_kg": fuel_kg,
                "fuel_margin_laps": None,
            }

        avg_burn = _mean(self._fuel_burns)
        if avg_burn is not None:
            kg_per_lap = round(avg_burn, 2)
            burn_source = "measured"
        elif is_race:
            kg_per_lap = DEFAULT_RACE_FUEL_BURN_KG
            burn_source = "race_default"
        else:
            kg_per_lap = DEFAULT_RACE_FUEL_BURN_KG if (fuel_kg is not None and fuel_kg > 0) else 0.0
            burn_source = "estimate"

        if fuel_margin_laps is None:
            if fuel_kg is None:
                return {
                    "verdict": "No fuel data yet",
                    "mode": "unknown",
                    "kg_per_lap": kg_per_lap,
                    "fuel_kg": None,
                    "fuel_margin_laps": None,
                }
            return {
                "verdict": f"{fuel_kg:.1f} kg aboard (~{kg_per_lap:.2f} kg/lap)",
                "mode": "nominal",
                "kg_per_lap": kg_per_lap,
                "fuel_kg": round(fuel_kg, 2),
                "fuel_margin_laps": None,
            }

        margin = round(float(fuel_margin_laps), 2)
        if margin < 0.30:
            mode = "lift_and_coast"
            verdict = f"LIFT AND COAST — margin {margin:+.2f} laps ({kg_per_lap:.2f} kg/lap)"
        elif margin >= 1.00:
            mode = "push"
            verdict = f"Push available — margin {margin:+.2f} laps ({kg_per_lap:.2f} kg/lap)"
        else:
            mode = "nominal"
            verdict = f"Nominal — margin {margin:+.2f} laps ({kg_per_lap:.2f} kg/lap)"

        return {
            "verdict": verdict,
            "mode": mode,
            "kg_per_lap": kg_per_lap,
            "burn_source": burn_source,
            "fuel_kg": round(fuel_kg, 2) if fuel_kg is not None else None,
            "fuel_margin_laps": margin,
        }

    def _model_ers(
        self,
        *,
        battery_pct: float | None = None,
        gap_behind_s: float | None = None,
        is_race: bool = False,
        has_ers: bool | None = None,
    ) -> dict[str, Any]:
        eff_has_ers = (self.has_ers if has_ers is None else bool(has_ers)) is not False
        if not eff_has_ers:
            return {
                "verdict": "F2 car (no ERS)",
                "status": "not_applicable",
                "note": "F2 car (no ERS)",
                "battery_pct": None,
                "state": "not_applicable",
                "tactical_readiness": "not_applicable",
                "overtake_ready": False,
                "save_for_defense": False,
            }
        if battery_pct is None or not math.isfinite(float(battery_pct)):
            return {
                "verdict": "No ERS data yet",
                "battery_pct": None,
                "state": "unknown",
                "tactical_readiness": "unknown",
                "overtake_ready": False,
                "save_for_defense": False,
            }

        pct = round(max(0.0, min(100.0, float(battery_pct))), 1)
        if pct >= 55.0:
            state = "deployable"
        elif pct >= 25.0:
            state = "mid"
        else:
            state = "harvest"

        overtake_ready = pct >= 35.0
        save_for_defense = bool(is_race and gap_behind_s is not None and 0.0 < gap_behind_s <= 1.2)

        if save_for_defense:
            tactical = "save_for_defense"
            verdict = f"ERS {pct:.0f}% ({state}) — save for defense (rival within 1.2s)"
        elif overtake_ready:
            tactical = "overtake_ready"
            verdict = f"ERS {pct:.0f}% ({state}) — overtake ready"
        else:
            tactical = "harvest"
            verdict = f"ERS {pct:.0f}% (harvest) — recharge before attacking"

        return {
            "verdict": verdict,
            "battery_pct": pct,
            "state": state,
            "tactical_readiness": tactical,
            "overtake_ready": overtake_ready,
            "save_for_defense": save_for_defense,
        }

    def _model_gaps(
        self,
        *,
        gap_ahead_s: float | None,
        gap_behind_s: float | None,
        is_race: bool,
        is_tt: bool,
        session_type: str,
    ) -> dict[str, Any]:
        if is_tt:
            return {
                "verdict": "Time Trial — solo hotlapping (no race gaps)",
                "gap_ahead_s": None,
                "gap_behind_s": None,
                "gap_ahead_spoken": "",
                "gap_behind_spoken": "",
                "closing_rate_ahead_s_per_lap": None,
                "closing_rate_behind_s_per_lap": None,
            }
        if not is_race:
            return {
                "verdict": f"{session_type or 'Practice/Quali'} — best-lap deltas only (on-track gaps suppressed)",
                "gap_ahead_s": None,
                "gap_behind_s": None,
                "gap_ahead_spoken": "",
                "gap_behind_spoken": "",
                "closing_rate_ahead_s_per_lap": None,
                "closing_rate_behind_s_per_lap": None,
            }

        ga = round(float(gap_ahead_s), 2) if (gap_ahead_s is not None and gap_ahead_s > 0) else None
        gb = round(float(gap_behind_s), 2) if (gap_behind_s is not None and gap_behind_s > 0) else None
        ga_spoken = format_gap_spoken(ga)
        gb_spoken = format_gap_spoken(gb)

        rate_a_raw = _mean(self._closing_ahead_rates)
        rate_b_raw = _mean(self._closing_behind_rates)
        rate_a = round(rate_a_raw, 2) if rate_a_raw is not None else None
        rate_b = round(rate_b_raw, 2) if rate_b_raw is not None else None

        parts: list[str] = []
        if ga is not None:
            if rate_a is not None and abs(rate_a) >= 0.05:
                trend = f"closing {rate_a:.2f}s/lap" if rate_a > 0 else f"opening {abs(rate_a):.2f}s/lap"
                parts.append(f"Ahead {ga_spoken} ({trend})")
            else:
                parts.append(f"Ahead {ga_spoken}")
        if gb is not None:
            if rate_b is not None and abs(rate_b) >= 0.05:
                trend = f"closing {rate_b:.2f}s/lap" if rate_b > 0 else f"pulling away {abs(rate_b):.2f}s/lap"
                parts.append(f"Behind {gb_spoken} ({trend})")
            else:
                parts.append(f"Behind {gb_spoken}")

        verdict = " | ".join(parts) if parts else "Clear track — no gap data yet"
        return {
            "verdict": verdict,
            "gap_ahead_s": ga,
            "gap_behind_s": gb,
            "gap_ahead_spoken": ga_spoken,
            "gap_behind_spoken": gb_spoken,
            "closing_rate_ahead_s_per_lap": rate_a,
            "closing_rate_behind_s_per_lap": rate_b,
        }

    def _model_weather(self, *, weather: dict[str, Any]) -> dict[str, Any]:
        current = str(weather.get("current") or "Clear")
        cur_low = current.lower()
        is_wet_now = any(tok in cur_low for tok in ("rain", "storm"))
        rain_pct = int(weather.get("incoming_rain_pct") or 0)
        rain_min = weather.get("incoming_rain_min")
        forecast = weather.get("forecast") or []

        # Also inspect forecast list if incoming_rain_pct wasn't pre-extracted
        forecast_rain_label = ""
        drying_min: int | None = None
        for entry in forecast:
            if not isinstance(entry, dict):
                continue
            f_min = entry.get("in_min")
            f_w = str(entry.get("weather") or "")
            f_pct = int(entry.get("rain_pct") or 0)
            f_wet = any(tok in f_w.lower() for tok in ("rain", "storm"))
            if not is_wet_now and f_min is not None and int(f_min) <= 20:
                if f_pct > rain_pct:
                    rain_pct = f_pct
                    rain_min = int(f_min)
                    forecast_rain_label = f_w
                elif f_pct == rain_pct and f_pct > 0 and not forecast_rain_label:
                    forecast_rain_label = f_w
            if is_wet_now and not f_wet and f_pct < 30 and f_min is not None and drying_min is None:
                drying_min = int(f_min)

        rain_incoming = (not is_wet_now) and rain_pct >= 50
        crossover_compound: str | None = None

        if is_wet_now:
            if "heavy" in cur_low or "storm" in cur_low:
                crossover_compound = "Wet"
            else:
                crossover_compound = "Inter"
            if drying_min is not None:
                verdict = f"{current} now — drying in ~{drying_min} min (slicks crossover)"
            else:
                verdict = f"{current} now — staying wet ({crossover_compound}s)"
        elif rain_incoming:
            rain_lbl = forecast_rain_label or ("Heavy rain" if rain_pct >= 80 else "Light rain")
            crossover_compound = "Wet" if ("heavy" in rain_lbl.lower() or "storm" in rain_lbl.lower()) else "Inter"
            eta = f"in ~{rain_min} min" if rain_min is not None else "soon"
            verdict = f"{rain_lbl} {eta} ({rain_pct}%) — {crossover_compound.lower()}s window"
        elif rain_pct >= 30:
            eta = f"in ~{rain_min} min" if rain_min is not None else "soon"
            verdict = f"{current} now, rain risk {eta} ({rain_pct}%) — monitor"
        else:
            verdict = f"{current} now, dry next 15 min"

        return {
            "verdict": verdict,
            "current": current,
            "is_wet_now": is_wet_now,
            "rain_incoming": rain_incoming,
            "incoming_rain_pct": rain_pct,
            "incoming_rain_min": rain_min,
            "crossover_compound": crossover_compound,
        }

    def _model_car_health(
        self,
        *,
        damage: dict[str, Any],
        has_ers: bool | None = None,
    ) -> dict[str, Any]:
        eff_has_ers = (self.has_ers if has_ers is None else bool(has_ers)) is not False
        fl_w = int(damage.get("fl_wing_pct") or 0)
        fr_w = int(damage.get("fr_wing_pct") or 0)
        r_w = int(damage.get("rear_wing_pct") or 0)
        floor = int(damage.get("floor_pct") or 0)
        diffuser = int(damage.get("diffuser_pct") or 0)
        sidepod = int(damage.get("sidepod_pct") or 0)
        gearbox = int(damage.get("gearbox_pct") or 0)
        engine = int(damage.get("engine_pct") or 0)
        drs_fault = bool(damage.get("drs_fault", False))
        ers_fault = bool(damage.get("ers_fault", False)) and eff_has_ers

        issues: list[str] = []
        if fl_w >= 5:
            issues.append(f"FL wing {fl_w}%")
        if fr_w >= 5:
            issues.append(f"FR wing {fr_w}%")
        if r_w >= 5:
            issues.append(f"rear wing {r_w}%")
        if floor >= 5:
            issues.append(f"floor {floor}%")
        if diffuser >= 5:
            issues.append(f"diffuser {diffuser}%")
        if sidepod >= 5:
            issues.append(f"sidepod {sidepod}%")
        if drs_fault:
            issues.append("DRS fault")
        if ers_fault:
            issues.append("ERS fault")
        if gearbox >= 60:
            issues.append(f"gearbox {gearbox}%")
        if engine >= 70:
            issues.append(f"engine {engine}%")

        severe_wing = max(fl_w, fr_w, r_w) >= 35
        needs_repair_box = severe_wing or floor >= 40

        if needs_repair_box:
            status = "critical"
            verdict = f"CRITICAL — box for repair ({', '.join(issues[:3])})"
        elif issues:
            status = "minor"
            verdict = f"Minor damage — {', '.join(issues[:3])}"
        else:
            status = "clean"
            verdict = "Clean"

        return {
            "verdict": verdict,
            "status": status,
            "severe_wing_damage": severe_wing,
            "needs_repair_box": needs_repair_box,
            "fl_wing_pct": fl_w,
            "fr_wing_pct": fr_w,
            "rear_wing_pct": r_w,
            "floor_pct": floor,
            "drs_fault": drs_fault,
            "ers_fault": ers_fault,
            "issues": issues,
        }

    def _model_driver_inputs(
        self,
        *,
        track: str,
        last_lap_analysis: dict[str, Any],
        current_lap_last_zone: dict[str, Any] | None,
    ) -> dict[str, Any]:
        profile = get_track_profile(track) if track else None
        watchout = profile.key_watchouts if profile is not None else ""

        losses = last_lap_analysis.get("biggest_losses") or []
        slips = last_lap_analysis.get("slip_events") or []
        top_loss = losses[0] if losses else None
        top_slip = slips[0] if slips else ""

        live_issue = ""
        if isinstance(current_lap_last_zone, dict) and current_lap_last_zone.get("issue"):
            live_issue = f"{current_lap_last_zone.get('zone', '')}: {current_lap_last_zone['issue']}".strip(": ")

        if top_loss and (int(top_loss.get("loss_ms") or 0) >= 80 or top_loss.get("issue")):
            z_name = str(top_loss.get("zone") or "")
            loss_ms = int(top_loss.get("loss_ms") or 0)
            issue = str(top_loss.get("issue") or "")
            loss_str = f" (+{loss_ms}ms)" if loss_ms > 0 else ""
            verdict = f"{z_name}{loss_str}: {issue}" if issue else f"{z_name}{loss_str}"
            if top_slip and top_slip.lower() not in verdict.lower():
                verdict = f"{verdict} | {top_slip}"
            status = "attention"
        elif top_slip:
            verdict = top_slip
            status = "attention"
        elif live_issue:
            verdict = live_issue
            status = "attention"
        else:
            verdict = "Clean"
            status = "clean"

        return {
            "verdict": verdict,
            "status": status,
            "top_corner_loss": top_loss,
            "top_slip_event": top_slip or None,
            "track_watchout": watchout or None,
        }

    # -----------------------------------------------------------------------
    # Tier 2: Composed Tactical Models (9..10)
    # -----------------------------------------------------------------------

    def _model_overtake_defense(
        self,
        *,
        gaps: dict[str, Any] | None = None,
        ers: dict[str, Any] | None = None,
        tyre_wear: dict[str, Any] | None = None,
        track: str = "",
        lap: int = 0,
        total_laps: int | None = None,
        is_race: bool = True,
        is_tt: bool = False,
        has_ers: bool | None = None,
    ) -> dict[str, Any]:
        gaps = gaps or {}
        ers = ers or {}
        tyre_wear = tyre_wear or {}
        eff_has_ers = ((self.has_ers if has_ers is None else bool(has_ers)) is not False) and (
            ers.get("status") != "not_applicable"
        )
        f2_meta: dict[str, Any] = (
            {"status": "not_applicable", "note": "F2 car (no ERS)"} if not eff_has_ers else {}
        )
        if is_tt:
            return {
                "verdict": "Time Trial — solo run",
                "action": "none",
                "laps_to_drs": None,
                "target_lap": None,
                "overtake_zone": None,
                **f2_meta,
            }
        if not is_race:
            return {
                "verdict": "Clear air (non-race session)",
                "action": "none",
                "laps_to_drs": None,
                "target_lap": None,
                "overtake_zone": None,
                **f2_meta,
            }

        ga = gaps.get("gap_ahead_s")
        gb = gaps.get("gap_behind_s")
        ga_spoken = str(gaps.get("gap_ahead_spoken") or "")
        gb_spoken = str(gaps.get("gap_behind_spoken") or "")
        closing_a = gaps.get("closing_rate_ahead_s_per_lap") or 0.0
        closing_b = gaps.get("closing_rate_behind_s_per_lap") or 0.0
        ers_pct = ers.get("battery_pct") if eff_has_ers else None
        ers_ready = bool(ers.get("overtake_ready", False)) if eff_has_ers else False
        worst_wear = tyre_wear.get("worst_wear_pct") or 0.0
        overtake_zone = get_primary_overtake_zone(track)

        laps_to_drs: float | None = None
        if ga is not None and ga > 0:
            if ga <= 1.0:
                laps_to_drs = 0.0
            elif closing_a > 0.05:
                laps_to_drs = round((ga - 1.0) / closing_a, 1)

        target_lap: int | None = None
        if lap > 0 and laps_to_drs is not None:
            raw_target = int(lap + math.ceil(laps_to_drs))
            if total_laps is None or raw_target <= total_laps:
                target_lap = raw_target

        # Defense priority: rival inside 1.2s (or closing rapidly within 1.6s)
        under_attack = (gb is not None and 0.0 < gb <= 1.2) or (
            gb is not None and 0.0 < gb <= 1.6 and closing_b >= 0.35
        )
        # Overtake window:
        #   - Hunting down ahead within 4.0s at >= 0.25s/lap (within remaining laps), OR
        #   - Inside 2.2s and inside DRS (<=1.0s) or closing >= 0.15s/lap
        within_race_distance = (ga is not None and ga <= 1.0) or (total_laps is None or target_lap is not None)
        hunting_ahead = ga is not None and 0.0 < ga <= 4.0 and closing_a >= 0.25 and within_race_distance
        close_attack = (
            ga is not None
            and 0.0 < ga <= 2.2
            and (ga <= 1.0 or closing_a >= 0.15)
            and within_race_distance
        )
        can_attack = (hunting_ahead or close_attack) and (not eff_has_ers or ers_ready or ers_pct is None) and worst_wear < 68.0

        # Immediate sub-second defense always takes priority over attacking
        if under_attack and (not can_attack or (gb is not None and gb <= 0.8)):
            rate_txt = f", closing {closing_b:.2f}s/lap" if closing_b >= 0.08 else ""
            ers_txt = f" — deploy/save ERS ({ers_pct:.0f}%)" if (eff_has_ers and ers_pct is not None) else ""
            return {
                "verdict": f"DEFEND — car behind at {gb_spoken}{rate_txt}{ers_txt}",
                "action": "defend",
                "laps_to_drs": laps_to_drs,
                "target_lap": target_lap,
                "overtake_zone": overtake_zone,
                "gap_behind_spoken": gb_spoken,
                "ers_ready": ers_ready,
                **f2_meta,
            }

        if can_attack:
            ers_txt = f" (ERS {ers_pct:.0f}%)" if (eff_has_ers and ers_pct is not None) else ""
            if ga is not None and ga <= 1.0:
                verdict = (
                    f"OVERTAKE OPPORTUNITY — inside DRS now ({ga_spoken}) — "
                    f"look for a move into {overtake_zone}{ers_txt}"
                )
            elif target_lap is not None:
                verdict = (
                    f"OVERTAKE OPPORTUNITY — catching ahead ({ga_spoken}, closing {closing_a:.2f}s/lap) -> "
                    f"DRS/pass window around Lap {target_lap} into {overtake_zone}{ers_txt}"
                )
            elif laps_to_drs is not None:
                verdict = (
                    f"OVERTAKE OPPORTUNITY — catching ahead ({ga_spoken}, closing {closing_a:.2f}s/lap) -> "
                    f"DRS in ~{laps_to_drs:.1f} laps into {overtake_zone}{ers_txt}"
                )
            else:
                verdict = f"OVERTAKE OPPORTUNITY — ahead {ga_spoken}, set up a move into {overtake_zone}{ers_txt}"
            return {
                "verdict": verdict,
                "action": "overtake",
                "laps_to_drs": laps_to_drs,
                "target_lap": target_lap,
                "overtake_zone": overtake_zone,
                "gap_ahead_spoken": ga_spoken,
                "ers_ready": ers_ready,
                **f2_meta,
            }

        return {
            "verdict": "Clear air",
            "action": "clear_air",
            "laps_to_drs": laps_to_drs,
            "target_lap": target_lap,
            "overtake_zone": overtake_zone,
            "ers_ready": ers_ready,
            **f2_meta,
        }

    def _estimate_rejoin_traffic(
        self,
        *,
        pit_loss_s: float,
        pit_window: dict[str, Any],
        rivals_standings: list[dict[str, Any]],
        player_pos: int | None,
    ) -> tuple[int | None, str]:
        """Estimate projected pit-rejoin position and whether rejoin hits traffic or clean air."""
        rejoin_pos: int | None = None
        if isinstance(pit_window, dict) and pit_window.get("rejoin_pos"):
            rejoin_pos = int(pit_window["rejoin_pos"])

        # Inspect rival gap_leader_s values around (player_gap_leader + pit_loss_s) if available
        player_row = next((c for c in rivals_standings if c.get("is_player")), None)
        if player_row is not None and player_row.get("gap_leader_s") is not None:
            p_gl = float(player_row["gap_leader_s"])
            target_gl = p_gl + pit_loss_s
            cars_ahead_after = 0
            near_traffic = False
            for c in rivals_standings:
                if c.get("is_player") or c.get("gap_leader_s") is None:
                    continue
                c_gl = float(c["gap_leader_s"])
                if c_gl < target_gl:
                    cars_ahead_after += 1
                if abs(c_gl - target_gl) <= 2.2:
                    near_traffic = True
            if rejoin_pos is None and len(rivals_standings) >= 2:
                rejoin_pos = cars_ahead_after + 1
            return rejoin_pos, ("traffic" if near_traffic else "clean_air")

        if rejoin_pos is not None and player_pos is not None:
            # If rejoin drops many positions into midfield pack, mark traffic; otherwise clean_air
            return rejoin_pos, ("clean_air" if rejoin_pos <= player_pos + 3 else "traffic")

        return rejoin_pos, "clean_air"

    def _model_pit_strategy(
        self,
        *,
        tyre_wear: dict[str, Any],
        gaps: dict[str, Any],
        weather: dict[str, Any],
        car_health: dict[str, Any],
        race_state: dict[str, Any],
    ) -> dict[str, Any]:
        is_tt = bool(race_state.get("is_tt", False))
        is_race = bool(race_state.get("is_race", False))
        if is_tt:
            return {
                "verdict": "Time Trial — no pit strategy",
                "action": "none",
                "box_allowed": False,
                "pit_loss_s": None,
                "sc_discount_s": 0.0,
                "undercut_feasible": False,
                "overcut_feasible": False,
            }
        if not is_race:
            return {
                "verdict": "Non-race session — box anytime for setup/tyres",
                "action": "none",
                "box_allowed": True,
                "pit_loss_s": None,
                "sc_discount_s": 0.0,
                "undercut_feasible": False,
                "overcut_feasible": False,
            }

        lap = int(race_state.get("lap") or 0)
        total_laps = race_state.get("total_laps")
        laps_rem = race_state.get("laps_remaining")
        pos = race_state.get("position")
        safety_car = str(race_state.get("safety_car") or "NONE").upper()
        pit_window = race_state.get("pit_window") or {}
        rivals_standings = race_state.get("rivals_standings") or []

        is_cheap_stop = safety_car in ("VSC", "FULL_SC")
        pit_loss_s = SC_VSC_PIT_LOSS_S if is_cheap_stop else NORMAL_PIT_LOSS_S
        sc_discount_s = round(NORMAL_PIT_LOSS_S - pit_loss_s, 1)

        rejoin_pos, rejoin_traffic = self._estimate_rejoin_traffic(
            pit_loss_s=pit_loss_s,
            pit_window=pit_window,
            rivals_standings=rivals_standings,
            player_pos=pos,
        )

        worst_wear = float(tyre_wear.get("worst_wear_pct") or 0.0)
        laps_to_cliff = tyre_wear.get("laps_to_cliff")
        ga = gaps.get("gap_ahead_s")
        ga_spoken = str(gaps.get("gap_ahead_spoken") or "")
        max_aero_dmg = max(
            int(car_health.get("fl_wing_pct") or 0),
            int(car_health.get("fr_wing_pct") or 0),
            int(car_health.get("rear_wing_pct") or 0),
            int(car_health.get("floor_pct") or 0),
        )
        severe_aero_30 = max_aero_dmg >= 30
        is_short_sprint = total_laps is not None and 0 < int(total_laps) <= 5
        puncture_or_critical = bool(
            car_health.get("severe_wing_damage")
            or car_health.get("needs_repair_box")
            or worst_wear >= TYRE_PUNCTURE_PCT
            or (is_short_sprint and severe_aero_30)
        )

        # SHORT SPRINT GUARD (<= 5 laps): never recommend discretionary pit stop on healthy tyres
        if is_short_sprint and not (puncture_or_critical or severe_aero_30 or worst_wear >= TYRE_CLIFF_PCT):
            return {
                "verdict": f"STAY OUT — {total_laps}-lap sprint (no pit stop needed on healthy tyres)",
                "action": "stay_out",
                "box_allowed": False,
                "pit_loss_s": pit_loss_s,
                "sc_discount_s": sc_discount_s,
                "rejoin_pos": rejoin_pos,
                "rejoin_traffic": rejoin_traffic,
                "undercut_feasible": False,
                "overcut_feasible": False,
                "ideal_lap": pit_window.get("ideal_lap"),
                "latest_lap": pit_window.get("latest_lap"),
            }

        # HARD RULE: Never call Box with <= 2 laps remaining unless puncture or severe wing damage
        if laps_rem is not None and laps_rem <= 2 and not puncture_or_critical:
            return {
                "verdict": f"STAY OUT — {laps_rem} lap(s) left (final laps, box disabled unless puncture/severe wing damage)",
                "action": "stay_out",
                "box_allowed": False,
                "pit_loss_s": pit_loss_s,
                "sc_discount_s": sc_discount_s,
                "rejoin_pos": rejoin_pos,
                "rejoin_traffic": rejoin_traffic,
                "undercut_feasible": False,
                "overcut_feasible": False,
                "ideal_lap": pit_window.get("ideal_lap"),
                "latest_lap": pit_window.get("latest_lap"),
            }

        box_allowed = True

        # Undercut / overcut feasibility
        undercut_feasible = bool(
            ga is not None
            and 0.0 < ga <= 2.8
            and rejoin_traffic != "traffic"
            and worst_wear >= 32.0
            and (laps_rem is None or laps_rem >= 4)
        )
        overcut_feasible = bool(
            rejoin_traffic == "traffic"
            and (laps_to_cliff is None or laps_to_cliff >= 3.0)
            and (laps_rem is None or laps_rem >= 4)
        )

        rejoin_txt = f"P{rejoin_pos} ({rejoin_traffic.replace('_', ' ')})" if rejoin_pos else rejoin_traffic.replace("_", " ")

        if puncture_or_critical:
            action = "box_repair"
            verdict = f"BOX NOW — critical damage/puncture (pit loss ~{pit_loss_s:.0f}s, rejoin {rejoin_txt})"
        elif weather.get("rain_incoming") and (
            weather.get("incoming_rain_min") is None or int(weather.get("incoming_rain_min") or 0) <= 8
        ):
            action = "box_weather"
            verdict = (
                f"PREPARE BOX — {weather.get('verdict')} "
                f"(pit loss ~{pit_loss_s:.0f}s, rejoin {rejoin_txt})"
            )
        elif is_cheap_stop and (
            worst_wear >= 25.0
            or (laps_to_cliff is not None and laps_rem is not None and laps_to_cliff <= laps_rem)
        ):
            action = "box_sc_vsc"
            verdict = (
                f"{safety_car} BOX OPPORTUNITY — saves ~{sc_discount_s:.0f}s "
                f"(pit loss ~{pit_loss_s:.0f}s, rejoin {rejoin_txt})"
            )
        elif laps_to_cliff is not None and laps_to_cliff <= 2.0:
            action = "box_wear"
            verdict = (
                f"BOX WINDOW — tyre cliff in ~{laps_to_cliff:.1f} laps "
                f"(pit loss ~{pit_loss_s:.0f}s, rejoin {rejoin_txt})"
            )
        elif undercut_feasible:
            action = "undercut"
            ahead_lbl = f"P{pos - 1}" if (pos and pos > 1) else "car ahead"
            verdict = (
                f"UNDERCUT OPEN on {ahead_lbl} ({ga_spoken}) — "
                f"rejoin {rejoin_txt} (pit loss ~{pit_loss_s:.0f}s)"
            )
        elif overcut_feasible:
            action = "overcut"
            verdict = (
                f"STAY OUT (OVERCUT) — boxing drops into traffic ({rejoin_txt}), "
                f"extend stint (~{laps_to_cliff:.1f} laps to cliff)"
                if laps_to_cliff is not None
                else f"STAY OUT (OVERCUT) — boxing drops into traffic ({rejoin_txt})"
            )
        else:
            action = "stay_out"
            lap_info = f"Lap {lap}/{total_laps}" if (total_laps and lap) else (f"Lap {lap}" if lap else "")
            prefix = f"{lap_info}, " if lap_info else ""
            verdict = f"STAY OUT — {prefix}pit loss ~{pit_loss_s:.0f}s, rejoin {rejoin_txt}"

        return {
            "verdict": verdict,
            "action": action,
            "box_allowed": box_allowed,
            "pit_loss_s": pit_loss_s,
            "sc_discount_s": sc_discount_s,
            "rejoin_pos": rejoin_pos,
            "rejoin_traffic": rejoin_traffic,
            "undercut_feasible": undercut_feasible,
            "overcut_feasible": overcut_feasible,
            "ideal_lap": pit_window.get("ideal_lap"),
            "latest_lap": pit_window.get("latest_lap"),
        }

    # -----------------------------------------------------------------------
    # Public Evaluation API
    # -----------------------------------------------------------------------

    def evaluate(
        self,
        *,
        track: str = "",
        session_type: str = "",
        session_uid: int = 0,
        formula: str = "",
        has_ers: bool | None = None,
        lap: int = 0,
        total_laps: int | None = None,
        laps_remaining: int | None = None,
        position: int | None = None,
        safety_car: str = "NONE",
        pit_window: dict[str, Any] | None = None,
        tyres: dict[str, Any] | None = None,
        fuel: dict[str, Any] | None = None,
        ers: dict[str, Any] | None = None,
        damage: dict[str, Any] | None = None,
        weather: dict[str, Any] | None = None,
        gap_ahead_s: float | None = None,
        gap_behind_s: float | None = None,
        rivals_standings: list[dict[str, Any]] | None = None,
        last_lap_analysis: dict[str, Any] | None = None,
        current_lap_last_zone: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run all 10 deterministic models (Tier 1 -> Tier 2) and return {'brief', 'models'}."""
        self.configure_session(
            track,
            session_type,
            session_uid,
            formula=formula,
            has_ers=has_ers,
        )

        eff_track = track or self.track
        eff_sess = session_type or self.session_type
        is_tt = _is_tt(eff_sess)
        is_race = _is_race(eff_sess) and not is_tt

        tyres_d = tyres or {}
        fuel_d = fuel or {}
        ers_d = ers or {}
        damage_d = damage or {}
        weather_d = weather or {}
        wear_pct = tyres_d.get("wear_pct") if isinstance(tyres_d.get("wear_pct"), dict) else {}

        fuel_kg_raw = fuel_d.get("kg")
        fuel_kg = float(fuel_kg_raw) if isinstance(fuel_kg_raw, (int, float)) else None
        margin_raw = fuel_d.get("margin_laps")
        fuel_margin_laps = float(margin_raw) if isinstance(margin_raw, (int, float)) else None

        # Compute laps_remaining if total_laps is provided and laps_remaining omitted
        eff_total_laps = int(total_laps) if (is_race and total_laps and int(total_laps) > 0) else None
        if is_race and eff_total_laps is not None:
            eff_laps_rem = (
                int(laps_remaining)
                if laps_remaining is not None
                else (max(0, eff_total_laps - int(lap)) if lap > 0 else eff_total_laps)
            )
        else:
            eff_laps_rem = None

        # Update rolling lap-over-lap deltas
        self._update_lap_deltas(
            lap=int(lap or 0),
            wear_pct={
                k: float(v)
                for k, v in wear_pct.items()
                if k in WHEEL_ORDER and isinstance(v, (int, float))
            },
            fuel_kg=fuel_kg,
            gap_ahead_s=gap_ahead_s if is_race else None,
            gap_behind_s=gap_behind_s if is_race else None,
            is_race=is_race,
        )

        # Tier 1: Telemetry Specialists
        m_tyre_wear = self._model_tyre_wear(
            wear_pct=wear_pct,
            age_laps=int(tyres_d.get("age_laps") or 0),
            compound=str(tyres_d.get("compound") or ""),
            lap=int(lap or 0),
            is_tt=is_tt,
        )
        m_tyre_thermal = self._model_tyre_thermal(
            surface_c=tyres_d.get("surface_c") or {},
            inner_c=tyres_d.get("inner_c") or {},
            brakes_c=tyres_d.get("brakes_c") or {},
            compound=str(tyres_d.get("compound") or ""),
            blisters_pct=tyres_d.get("blisters_pct") if isinstance(tyres_d.get("blisters_pct"), dict) else None,
        )
        m_fuel = self._model_fuel(
            fuel_kg=fuel_kg,
            fuel_margin_laps=fuel_margin_laps,
            lap=int(lap or 0),
            is_tt=is_tt,
            is_race=is_race,
        )
        m_ers = self._model_ers(
            battery_pct=ers_d.get("battery_pct"),
            gap_behind_s=gap_behind_s if is_race else None,
            is_race=is_race,
            has_ers=self.has_ers,
        )
        m_gaps = self._model_gaps(
            gap_ahead_s=gap_ahead_s,
            gap_behind_s=gap_behind_s,
            is_race=is_race,
            is_tt=is_tt,
            session_type=eff_sess,
        )
        m_weather = self._model_weather(weather=weather_d)
        m_car_health = self._model_car_health(damage=damage_d, has_ers=self.has_ers)
        m_driver_inputs = self._model_driver_inputs(
            track=eff_track,
            last_lap_analysis=last_lap_analysis or {},
            current_lap_last_zone=current_lap_last_zone,
        )

        # Tier 2: Composed Tactical Models (consume Tier 1 outputs)
        m_overtake_defense = self._model_overtake_defense(
            gaps=m_gaps,
            ers=m_ers,
            tyre_wear=m_tyre_wear,
            track=eff_track,
            lap=int(lap or 0),
            total_laps=eff_total_laps,
            is_race=is_race,
            is_tt=is_tt,
            has_ers=self.has_ers,
        )
        m_pit_strategy = self._model_pit_strategy(
            tyre_wear=m_tyre_wear,
            gaps=m_gaps,
            weather=m_weather,
            car_health=m_car_health,
            race_state={
                "is_tt": is_tt,
                "is_race": is_race,
                "lap": int(lap or 0),
                "total_laps": eff_total_laps,
                "laps_remaining": eff_laps_rem,
                "position": position,
                "safety_car": safety_car,
                "pit_window": pit_window or {},
                "rivals_standings": rivals_standings or [],
            },
        )

        models: dict[str, dict[str, Any]] = {
            "tyre_wear": m_tyre_wear,
            "tyre_thermal": m_tyre_thermal,
            "fuel": m_fuel,
            "ers": m_ers,
            "gaps": m_gaps,
            "weather": m_weather,
            "car_health": m_car_health,
            "driver_inputs": m_driver_inputs,
            "overtake_defense": m_overtake_defense,
            "pit_strategy": m_pit_strategy,
        }
        brief = {name: str(models[name]["verdict"]) for name in MODEL_NAMES}

        self._last_output = {
            "track": eff_track or "Unknown",
            "session_type": "Time Trial" if is_tt else (eff_sess or "Unknown"),
            "formula": self.formula or "Unknown",
            "has_ers": self.has_ers,
            "lap": int(lap or 0) or None,
            "total_laps": eff_total_laps,
            "laps_remaining": eff_laps_rem,
            "brief": brief,
            "models": models,
        }
        return self._last_output


# ---------------------------------------------------------------------------
# Offline Synthetic Self-Test (8+ scenarios, 0 external deps)
# ---------------------------------------------------------------------------


def self_test_race_models() -> tuple[bool, str]:
    """Verify all 10 deterministic models across 8 offline pit-wall scenarios."""
    failures: list[str] = []

    # Scenario 1: Final-lap guard (Lap 19/20, 1 lap left -> box_allowed=False, no box call)
    eng = PitWallModelEngine()
    r1 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1001,
        lap=19,
        total_laps=20,
        laps_remaining=1,
        position=3,
        tyres={"compound": "Soft", "age_laps": 18, "wear_pct": {"RL": 66.0, "RR": 64.0, "FL": 68.0, "FR": 65.0}},
        fuel={"kg": 3.0, "margin_laps": 0.45},
        ers={"battery_pct": 50.0},
        damage={},
        weather={"current": "Clear"},
    )
    ps1 = r1["models"]["pit_strategy"]
    if ps1.get("box_allowed") is not False or ps1.get("action") != "stay_out":
        failures.append(f"S1 final-lap guard failed: {ps1}")

    # Scenario 2: Undercut open (P4, 1.8s behind P3, wear 42% at 4.5%/lap, clean air rejoin)
    eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1002,
        lap=10,
        total_laps=58,
        position=4,
        gap_ahead_s=1.9,
        gap_behind_s=4.5,
        tyres={"compound": "Medium", "age_laps": 9, "wear_pct": {"RL": 34.0, "RR": 33.5, "FL": 37.5, "FR": 35.0}},
        fuel={"kg": 75.0, "margin_laps": 0.8},
        ers={"battery_pct": 65.0},
    )
    r2 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1002,
        lap=11,
        total_laps=58,
        position=4,
        gap_ahead_s=1.8,
        gap_behind_s=4.8,
        tyres={"compound": "Medium", "age_laps": 10, "wear_pct": {"RL": 38.0, "RR": 37.5, "FL": 42.0, "FR": 39.0}},
        fuel={"kg": 73.3, "margin_laps": 0.85},
        ers={"battery_pct": 65.0},
        pit_window={"rejoin_pos": 7},
    )
    tw2 = r2["models"]["tyre_wear"]
    ps2 = r2["models"]["pit_strategy"]
    if (
        abs((tw2.get("worst_rate_pct_per_lap") or 0.0) - 4.5) > 0.1
        or ps2.get("undercut_feasible") is not True
        or ps2.get("action") != "undercut"
    ):
        failures.append(f"S2 undercut failed: wear={tw2}, pit={ps2}")

    # Scenario 3: VSC pit-loss discount (~8s saved -> VSC box opportunity)
    r3 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1003,
        lap=18,
        total_laps=58,
        position=5,
        safety_car="VSC",
        tyres={"compound": "Medium", "age_laps": 17, "wear_pct": {"RL": 38.0, "RR": 37.0, "FL": 44.0, "FR": 40.0}},
        fuel={"kg": 62.0, "margin_laps": 1.1},
        ers={"battery_pct": 70.0},
    )
    ps3 = r3["models"]["pit_strategy"]
    if (
        ps3.get("pit_loss_s") != 13.0
        or ps3.get("sc_discount_s") != 8.0
        or ps3.get("action") != "box_sc_vsc"
    ):
        failures.append(f"S3 VSC discount failed: {ps3}")

    # Scenario 4: Normal slicks (80C -> nominal, NEVER overheating) vs 114C (critical)
    r4a = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1004,
        lap=5,
        total_laps=58,
        tyres={
            "compound": "Soft",
            "surface_c": {"RL": 79, "RR": 80, "FL": 80, "FR": 78},
            "brakes_c": {"RL": 420, "RR": 420, "FL": 460, "FR": 460},
        },
    )
    r4b = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1004,
        lap=6,
        total_laps=58,
        tyres={
            "compound": "Soft",
            "surface_c": {"RL": 114, "RR": 108, "FL": 101, "FR": 99},
            "brakes_c": {"RL": 960, "RR": 950, "FL": 1030, "FR": 1010},
        },
    )
    th4a = r4a["models"]["tyre_thermal"]
    th4b = r4b["models"]["tyre_thermal"]
    if (
        th4a.get("tyre_status") != "nominal"
        or "overheat" in th4a.get("verdict", "").lower()
        or th4b.get("tyre_status") != "critical"
        or th4b.get("brake_status") != "critical"
    ):
        failures.append(f"S4 thermal failed: 80C={th4a}, 114C={th4b}")

    # Scenario 5: Sub-second defense (0.1s behind, closing -> DEFEND + "1 tenth")
    eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1005,
        lap=14,
        total_laps=58,
        position=2,
        gap_ahead_s=4.5,
        gap_behind_s=0.4,
        ers={"battery_pct": 45.0},
    )
    r5 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1005,
        lap=15,
        total_laps=58,
        position=2,
        gap_ahead_s=4.6,
        gap_behind_s=0.1,
        ers={"battery_pct": 45.0},
    )
    od5 = r5["models"]["overtake_defense"]
    g5 = r5["models"]["gaps"]
    if (
        od5.get("action") != "defend"
        or "DEFEND" not in od5.get("verdict", "")
        or "1 tenth" not in od5.get("verdict", "")
        or "1 tenth" not in g5.get("gap_behind_spoken", "")
    ):
        failures.append(f"S5 sub-second defense failed: od={od5}, gaps={g5}")

    # Scenario 6: Hunting overtake opportunity (closing from 3.0s -> 2.5s at 0.50s/lap, ERS 60% -> target_lap + overtake_zone)
    eng.evaluate(
        track="Mexico",
        session_type="Race",
        session_uid=1006,
        lap=2,
        total_laps=20,
        position=4,
        gap_ahead_s=3.00,
        gap_behind_s=3.5,
        ers={"battery_pct": 60.0},
        tyres={"compound": "Medium", "wear_pct": {"RL": 12.0, "RR": 11.0, "FL": 14.0, "FR": 13.0}},
    )
    r6 = eng.evaluate(
        track="Mexico",
        session_type="Race",
        session_uid=1006,
        lap=3,
        total_laps=20,
        position=4,
        gap_ahead_s=2.50,
        gap_behind_s=3.8,
        ers={"battery_pct": 60.0},
        tyres={"compound": "Medium", "wear_pct": {"RL": 15.0, "RR": 14.0, "FL": 17.0, "FR": 16.0}},
    )
    od6 = r6["models"]["overtake_defense"]
    if (
        od6.get("action") != "overtake"
        or "OVERTAKE OPPORTUNITY" not in od6.get("verdict", "")
        or od6.get("laps_to_drs") != 3.0
        or od6.get("target_lap") != 6
        or "Turn 1" not in str(od6.get("overtake_zone") or "")
        or "Lap 6" not in od6.get("verdict", "")
    ):
        failures.append(f"S6 overtake opportunity failed: {od6}")

    # Scenario 7: Incoming rain (65% in 6 min -> inters crossover horizon)
    r7 = eng.evaluate(
        track="Melbourne",
        session_type="Race",
        session_uid=1007,
        lap=12,
        total_laps=58,
        weather={
            "current": "Overcast",
            "incoming_rain_pct": 65,
            "incoming_rain_min": 6,
            "forecast": [{"in_min": 6, "weather": "Light Rain", "rain_pct": 65}],
        },
    )
    w7 = r7["models"]["weather"]
    if (
        w7.get("rain_incoming") is not True
        or w7.get("crossover_compound") != "Inter"
        or "65%" not in w7.get("verdict", "")
        or "inter" not in w7.get("verdict", "").lower()
    ):
        failures.append(f"S7 incoming rain failed: {w7}")

    # Scenario 8: Time Trial isolation (fuel and gaps report Time Trial mode, no GP pit calls)
    r8 = eng.evaluate(
        track="Melbourne",
        session_type="Time Trial",
        session_uid=1008,
        lap=3,
        gap_ahead_s=0.5,
        gap_behind_s=0.2,
        fuel={"kg": 10.0, "margin_laps": 0.0},
        tyres={"compound": "Soft", "wear_pct": {"RL": 0.0, "RR": 0.0, "FL": 0.0, "FR": 0.0}},
    )
    if (
        r8["models"]["fuel"].get("mode") != "time_trial"
        or r8["models"]["gaps"].get("gap_ahead_s") is not None
        or r8["models"]["pit_strategy"].get("box_allowed") is not False
        or set(r8["brief"].keys()) != set(MODEL_NAMES)
        or set(r8["models"].keys()) != set(MODEL_NAMES)
    ):
        failures.append(f"S8 Time Trial isolation failed: {r8['brief']}")

    if failures:
        return False, " | ".join(failures)
    return True, "10 models / 8 scenarios OK (final-lap guard, undercut, VSC -8s, 80C nominal vs 114C, 1-tenth defend, overtake, rain inters, TT isolation)"
