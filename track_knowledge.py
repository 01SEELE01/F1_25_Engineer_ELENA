"""Lightweight NumPy Circuit Knowledge Base for all 24 Official F1 25 Circuits.

Stores per-corner geometry and risk metadata in compact `numpy.float32` structured
arrays (<50 KB total in RAM, <0.01% CPU for vectorized 20 Hz corner matching) and
provides a concise ~200-300 token engineering briefing for ONLY the active circuit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from memory_store import canonicalize_track

# Compact 24-byte float32 structured dtype per corner
# speed_class: 1.0 = slow (<120 km/h), 2.0 = medium (120-200 km/h), 3.0 = fast (>200 km/h)
# kerb_risk / lockup_risk: 0.0 (low) .. 1.0 (critical)
CORNER_DTYPE = np.dtype(
    [
        ("entry_frac", np.float32),
        ("apex_frac", np.float32),
        ("exit_frac", np.float32),
        ("speed_class", np.float32),
        ("kerb_risk", np.float32),
        ("lockup_risk", np.float32),
    ]
)


@dataclass(frozen=True)
class TrackProfile:
    name: str
    corner_names: tuple[str, ...]
    corners: np.ndarray  # shape (N,), dtype=CORNER_DTYPE
    tyre_limiter: str
    kerb_traps: str
    traction_braking: str
    setup_levers: str
    key_watchouts: str


def _make_profile(
    name: str,
    corner_rows: list[tuple[str, float, float, float, float, float, float]],
    *,
    tyre_limiter: str,
    kerb_traps: str,
    traction_braking: str,
    setup_levers: str,
    key_watchouts: str,
) -> TrackProfile:
    labels = tuple(row[0] for row in corner_rows)
    arr = np.array(
        [(r[1], r[2], r[3], r[4], r[5], r[6]) for r in corner_rows],
        dtype=CORNER_DTYPE,
    )
    return TrackProfile(
        name=name,
        corner_names=labels,
        corners=arr,
        tyre_limiter=tyre_limiter,
        kerb_traps=kerb_traps,
        traction_braking=traction_braking,
        setup_levers=setup_levers,
        key_watchouts=key_watchouts,
    )


# ---------------------------------------------------------------------------
# All 24 Official F1 25 Circuits
# ---------------------------------------------------------------------------

TRACK_PROFILES: dict[str, TrackProfile] = {
    "Melbourne": _make_profile(
        "Melbourne",
        [
            ("Turn 1-2", 0.05, 0.10, 0.16, 2.0, 0.70, 0.80),
            ("Turn 3-4", 0.22, 0.27, 0.32, 1.0, 0.55, 0.90),
            ("Turn 5-6", 0.35, 0.40, 0.44, 3.0, 0.75, 0.35),
            ("Turn 7-8", 0.49, 0.52, 0.56, 3.0, 0.45, 0.20),
            ("Turn 9-10", 0.58, 0.64, 0.69, 3.0, 0.85, 0.45),
            ("Turn 11-12", 0.75, 0.80, 0.84, 2.0, 0.70, 0.75),
            ("Turn 13-14", 0.86, 0.91, 0.96, 1.0, 0.65, 0.85),
        ],
        tyre_limiter="Front-left graining (Turn 6, Turn 9-10) & rear thermal degradation out of Turn 3 and Turn 13-14.",
        kerb_traps="Turn 6 exit sausage kerb & gravel; Turn 9-10 inside apex kerbs unsettle floor at 230+ km/h; Turn 12 exit kerb.",
        traction_braking="Heavy FL lockup into Turn 1 and Turn 3; Turn 13-14 off-camber exit causes sudden RR wheelspin & snap oversteer.",
        setup_levers="Medium-high aero, lower on-throttle diff (50-55%) for Turn 13-14 exit stability, soft rear suspension/ARB, brake bias ~55-56%.",
        key_watchouts="Turn 9-10 fast chicane rewards early entry commitment; Turn 13-14 off-camber exit punishes early full throttle with steering lock.",
    ),
    "Shanghai": _make_profile(
        "Shanghai",
        [
            ("Turn 1-3", 0.06, 0.13, 0.20, 2.0, 0.45, 0.75),
            ("Turn 6", 0.26, 0.31, 0.36, 1.0, 0.50, 0.85),
            ("Turn 7-10", 0.38, 0.45, 0.52, 3.0, 0.60, 0.45),
            ("Turn 11-13", 0.54, 0.61, 0.67, 2.0, 0.55, 0.80),
            ("Turn 14 Hairpin", 0.79, 0.84, 0.88, 1.0, 0.45, 0.95),
            ("Turn 16", 0.91, 0.94, 0.97, 2.0, 0.70, 0.55),
        ],
        tyre_limiter="Severe front-left wear and graining through long decreasing-radius T1-2 and banked T12-13.",
        kerb_traps="T3 inside kerb snaps rear; T16 exit kerb triggers track-limit strikes.",
        traction_braking="T14 hairpin after 1.2 km straight is peak FL lockup risk; T13 exit determines entire back-straight speed.",
        setup_levers="Strong front end without killing straight speed; shift BB rearward 1% for T14; protect FL with moderate front camber.",
        key_watchouts="Trail-brake deep into T1-2 spiral; patience on T13 apex pays huge dividends down the back straight.",
    ),
    "Suzuka": _make_profile(
        "Suzuka",
        [
            ("Turn 1-2", 0.07, 0.11, 0.16, 3.0, 0.50, 0.75),
            ("Esses (Turn 3-7)", 0.17, 0.25, 0.33, 3.0, 0.70, 0.25),
            ("Degner 1-2", 0.35, 0.40, 0.45, 2.0, 0.90, 0.70),
            ("Hairpin (Turn 11)", 0.49, 0.54, 0.58, 1.0, 0.55, 0.90),
            ("Spoon (Turn 13-14)", 0.62, 0.69, 0.75, 2.0, 0.75, 0.70),
            ("130R", 0.82, 0.85, 0.88, 3.0, 0.65, 0.20),
            ("Casio Chicane", 0.89, 0.93, 0.96, 1.0, 0.85, 0.90),
        ],
        tyre_limiter="Front-left thermal & lateral wear across Esses, Degners, and Spoon.",
        kerb_traps="Degner 2 high inside kerb launches floor; Casio Chicane kerbs destabilize braking & exit traction.",
        traction_braking="T11 Hairpin downhill braking locks inside front; Spoon exit off-camber kerb punishes early throttle.",
        setup_levers="High downforce, responsive front ARB/suspension for S1 rhythm, stable rear aero for 130R, lower on-diff for Hairpin/Spoon.",
        key_watchouts="Missing T3 rhythm ruins the entire Esses; Spoon second apex speed makes or breaks the run to 130R.",
    ),
    "Sakhir": _make_profile(
        "Sakhir",
        [
            ("Turn 1-3", 0.08, 0.13, 0.18, 1.0, 0.60, 0.90),
            ("Turn 4", 0.26, 0.30, 0.34, 2.0, 0.70, 0.70),
            ("Turn 5-7", 0.36, 0.42, 0.48, 3.0, 0.75, 0.35),
            ("Turn 8", 0.49, 0.53, 0.57, 1.0, 0.55, 0.80),
            ("Turn 9-10", 0.58, 0.64, 0.69, 1.0, 0.65, 0.98),
            ("Turn 11-13", 0.74, 0.79, 0.84, 2.0, 0.60, 0.65),
            ("Turn 14-15", 0.89, 0.93, 0.97, 2.0, 0.65, 0.80),
        ],
        tyre_limiter="Abrasive surface drives severe rear thermal wear (RL/RR) out of T1, T8, T10, and T13.",
        kerb_traps="T4 exit kerb & track limits; T6 inside kerb; T12 exit kerb unsettles rear.",
        traction_braking="T9-10 downhill off-camber braking is the #1 FL lockup trap on the calendar; T1 & T10 exit wheelspin.",
        setup_levers="Soft rear suspension/ARB, low on-throttle diff (50-55%), rearward brake bias (54-55%) for T10, watch rear tyre temps.",
        key_watchouts="Short-shift 2nd->3rd out of T1 and T10 to save rears; brake early and straight before turning into T10.",
    ),
    "Jeddah": _make_profile(
        "Jeddah",
        [
            ("Turn 1-2", 0.06, 0.10, 0.15, 1.0, 0.80, 0.90),
            ("Turn 4-10", 0.18, 0.25, 0.33, 3.0, 0.85, 0.30),
            ("Turn 13", 0.37, 0.43, 0.48, 2.0, 0.60, 0.75),
            ("Turn 16-17", 0.52, 0.58, 0.65, 3.0, 0.80, 0.35),
            ("Turn 22-24", 0.68, 0.74, 0.80, 3.0, 0.90, 0.65),
            ("Turn 27", 0.86, 0.90, 0.95, 1.0, 0.75, 0.92),
        ],
        tyre_limiter="Low deg smooth asphalt; front-left bite on cold tyres & rear traction out of T2 and T27.",
        kerb_traps="T22-23 blind high-speed kerbs push you straight into the T23/24 wall; T4-10 inside kerbs.",
        traction_braking="Heavy braking into T1-2 and T27 hairpin with low downforce causes easy FL/FR lockups.",
        setup_levers="Low drag wings, stiff responsive front for S1-S2 direction changes, careful ride height to absorb T22 kerb, BB ~55%.",
        key_watchouts="T13 banking carries huge mid-corner speed; lift slightly before T22 rather than clipping the inside sausage kerb.",
    ),
    "Miami": _make_profile(
        "Miami",
        [
            ("Turn 1-3", 0.05, 0.10, 0.15, 2.0, 0.70, 0.80),
            ("Turn 4-8", 0.19, 0.26, 0.33, 3.0, 0.75, 0.40),
            ("Turn 11-13", 0.44, 0.50, 0.56, 1.0, 0.80, 0.85),
            ("Turn 14-16 Chicane", 0.57, 0.62, 0.68, 1.0, 0.95, 0.80),
            ("Turn 17 Hairpin", 0.80, 0.85, 0.90, 1.0, 0.60, 0.95),
            ("Turn 18-19", 0.91, 0.94, 0.97, 3.0, 0.50, 0.25),
        ],
        tyre_limiter="Rear thermal overheating in hot ambient temps out of T11-16 and T17.",
        kerb_traps="T14-15 uphill blind chicane sausage kerbs launch the car into the T15 wall; T7-8 inside kerbs.",
        traction_braking="T11 curved braking zone locks FL; T17 end-of-straight braking is heavy lockup + rear wheelspin on exit.",
        setup_levers="Medium-low wings for long back straight, compliant suspension for T14-15 chicane, low on-diff for T16/T17 exit.",
        key_watchouts="Sacrifice T14 slightly to straighten T15-16 exit onto the long DRS straight; off-line dust is very slippery.",
    ),
    "Imola": _make_profile(
        "Imola",
        [
            ("Tamburello (Turn 2-4)", 0.12, 0.18, 0.24, 2.0, 0.85, 0.75),
            ("Villeneuve (Turn 5-6)", 0.28, 0.33, 0.38, 2.0, 0.85, 0.65),
            ("Tosa (Turn 7)", 0.40, 0.45, 0.49, 1.0, 0.60, 0.85),
            ("Piratella (Turn 9)", 0.54, 0.59, 0.63, 3.0, 0.80, 0.55),
            ("Acque Minerali (Turn 11-13)", 0.65, 0.71, 0.76, 2.0, 0.90, 0.90),
            ("Variante Alta (Turn 14-15)", 0.79, 0.83, 0.87, 1.0, 0.98, 0.80),
            ("Rivazza (Turn 17-18)", 0.89, 0.93, 0.97, 1.0, 0.75, 0.92),
        ],
        tyre_limiter="Front-left thermal load in Piratella/Acque Minerali; rear traction out of Tosa & Rivazza 2.",
        kerb_traps="Variante Alta violent double kerbs throw car off-line; Acque Minerali exit gravel; Tamburello apex kerbs.",
        traction_braking="Downhill braking into Acque Minerali (T12) and Rivazza 1 (T17) causes severe inside-front lockups.",
        setup_levers="Higher ride height & softer suspension/ARB to ride Variante Alta and Tamburello kerbs; rearward BB for Rivazza.",
        key_watchouts="Brake in a straight line into T12 and T17; T18 exit momentum carries all the way down the main straight.",
    ),
    "Monaco": _make_profile(
        "Monaco",
        [
            ("Sainte Devote (Turn 1)", 0.05, 0.10, 0.14, 1.0, 0.75, 0.90),
            ("Massenet-Casino (Turn 3-4)", 0.22, 0.27, 0.33, 2.0, 0.65, 0.70),
            ("Mirabeau-Hairpin (Turn 5-7)", 0.36, 0.43, 0.49, 1.0, 0.75, 0.92),
            ("Portier (Turn 8)", 0.50, 0.54, 0.58, 1.0, 0.65, 0.70),
            ("Nouvelle Chicane (Turn 10-11)", 0.65, 0.70, 0.75, 1.0, 0.85, 0.95),
            ("Tabac-Swimming Pool (Turn 12-16)", 0.76, 0.82, 0.87, 2.0, 0.95, 0.65),
            ("Rascasse-Noghes (Turn 18-19)", 0.88, 0.93, 0.98, 1.0, 0.75, 0.85),
        ],
        tyre_limiter="Low wear, front-end bite and low-speed rear traction dominate; tyre warmup on out-laps is critical.",
        kerb_traps="Swimming Pool T15-16 inside kerb launches straight into exit barrier; Casino bump; Nouvelle Chicane kerb.",
        traction_braking="Bumpy downhill braking into Mirabeau & Nouvelle Chicane (high lockup); Portier exit wheelspin kills tunnel speed.",
        setup_levers="Max downforce (50/50 wings), softest suspension/ARB for bumps & kerbs, high ride height, very low on-diff (50%).",
        key_watchouts="Avoid the bump on the right exiting Casino; smooth throttle out of Portier and Rascasse saves walls and tenths.",
    ),
    "Catalunya": _make_profile(
        "Catalunya",
        [
            ("Turn 1-2", 0.11, 0.16, 0.21, 2.0, 0.75, 0.80),
            ("Turn 3", 0.22, 0.28, 0.33, 3.0, 0.45, 0.25),
            ("Turn 4", 0.36, 0.41, 0.45, 2.0, 0.65, 0.75),
            ("Turn 5", 0.47, 0.51, 0.56, 1.0, 0.70, 0.88),
            ("Turn 7-9", 0.60, 0.66, 0.71, 3.0, 0.80, 0.40),
            ("Turn 10", 0.75, 0.80, 0.85, 1.0, 0.65, 0.90),
            ("Turn 11-14", 0.86, 0.91, 0.96, 3.0, 0.70, 0.45),
        ],
        tyre_limiter="Brutal front-left wear through high-energy right-handers T3, T9, and fast final T13-14.",
        kerb_traps="T9 exit kerb & gravel trap; T1-2 sausage kerbs; T5 downhill inside kerb.",
        traction_braking="T5 downhill off-camber entry locks FL; T10 heavy braking locks fronts; T12 exit traction feeds fast T13-14.",
        setup_levers="High downforce, strong front-end aero balance without overheating FL, firm platform for T3/T9/T14.",
        key_watchouts="Manage FL surface temp through T3 and T9 in race stints; T13-14 flat-out commitment decides main-straight overtakes.",
    ),
    "Montreal": _make_profile(
        "Montreal",
        [
            ("Turn 1-2", 0.06, 0.11, 0.17, 1.0, 0.75, 0.85),
            ("Turn 3-4", 0.21, 0.26, 0.31, 2.0, 0.90, 0.75),
            ("Turn 6-7", 0.36, 0.41, 0.47, 2.0, 0.90, 0.80),
            ("Turn 8-9", 0.54, 0.59, 0.64, 2.0, 0.90, 0.85),
            ("Turn 10 Hairpin", 0.69, 0.74, 0.79, 1.0, 0.60, 0.95),
            ("Wall of Champions (Turn 13-14)", 0.88, 0.92, 0.97, 2.0, 0.98, 0.85),
        ],
        tyre_limiter="Brake thermal stress (highest on calendar) & rear traction wear out of chicanes and T10 hairpin.",
        kerb_traps="T3-4, T8-9, and T13-14 Wall of Champions kerbs kick rear end sideways into exit walls.",
        traction_braking="Heavy straight-line braking into T10 and T13 with hot brakes -> frequent lockups; T10 exit wheelspin.",
        setup_levers="Low-medium wings, soft suspension + higher ride height to eat chicane kerbs, low on-diff for T10 traction.",
        key_watchouts="Watch brake temps (>900C) in traffic; take less T14 kerb if rear feels lively to stay off the Wall of Champions.",
    ),
    "Austria": _make_profile(
        "Austria",
        [
            ("Turn 1", 0.06, 0.11, 0.15, 2.0, 0.90, 0.80),
            ("Turn 3", 0.26, 0.31, 0.36, 1.0, 0.70, 0.95),
            ("Turn 4", 0.44, 0.49, 0.54, 1.0, 0.70, 0.92),
            ("Turn 6-7", 0.60, 0.67, 0.73, 3.0, 0.85, 0.45),
            ("Turn 9-10", 0.79, 0.87, 0.94, 3.0, 0.95, 0.40),
        ],
        tyre_limiter="Rear thermal degradation out of uphill T1/T3 and high-speed lateral load on left-side tyres in T6-7/T9-10.",
        kerb_traps="T1, T9, and T10 yellow exit sausage kerbs & strict track-limit white lines; T6-7 exit gravel.",
        traction_braking="Uphill T3 hairpin and downhill T4 braking trigger easy FL lockups; T3 exit wheelspin hurts entire DRS run.",
        setup_levers="Medium wings, low on-throttle diff for T3 exit, stable rear aero for T6-7/T9-10, slightly higher ride height for kerbs.",
        key_watchouts="Strict track limits at T9 and T10; nail T3 straight-line exit rather than over-cooking entry speed.",
    ),
    "Silverstone": _make_profile(
        "Silverstone",
        [
            ("Abbey-Farm (Turn 1-2)", 0.05, 0.10, 0.14, 3.0, 0.65, 0.25),
            ("Village-Loop (Turn 3-4)", 0.15, 0.20, 0.24, 1.0, 0.70, 0.85),
            ("Brooklands-Luffield (Turn 6-7)", 0.32, 0.37, 0.42, 1.0, 0.60, 0.85),
            ("Copse (Turn 9)", 0.47, 0.51, 0.55, 3.0, 0.80, 0.30),
            ("Maggotts-Becketts (Turn 10-14)", 0.58, 0.65, 0.72, 3.0, 0.75, 0.45),
            ("Stowe (Turn 15)", 0.80, 0.84, 0.88, 3.0, 0.75, 0.70),
            ("Vale-Club (Turn 16-18)", 0.89, 0.93, 0.97, 1.0, 0.80, 0.90),
        ],
        tyre_limiter="Extreme front-left lateral wear through Copse, Maggotts-Becketts, and Stowe.",
        kerb_traps="Copse exit kerb & track limits; Chapel (T14) kerb unsettles exit onto Hangar Straight; Vale braking kerb.",
        traction_braking="Trail-braking into Brooklands and Vale locks FL; Stowe entry punishes late braking with understeer.",
        setup_levers="Medium-high downforce, stiff aero platform & responsive front ARB for Maggotts-Becketts, watch FL pressures/temps.",
        key_watchouts="Sacrifice Becketts middle apex slightly to nail Chapel (T14) full-throttle exit onto the Hangar Straight.",
    ),
    "Spa": _make_profile(
        "Spa",
        [
            ("La Source (Turn 1)", 0.04, 0.08, 0.11, 1.0, 0.60, 0.90),
            ("Eau Rouge-Raidillon (Turn 2-4)", 0.13, 0.18, 0.22, 3.0, 0.85, 0.15),
            ("Les Combes (Turn 5-7)", 0.30, 0.35, 0.40, 2.0, 0.80, 0.85),
            ("Bruxelles (Turn 8)", 0.42, 0.46, 0.50, 1.0, 0.65, 0.85),
            ("Pouhon (Turn 10)", 0.54, 0.59, 0.64, 3.0, 0.75, 0.40),
            ("Campus-Stavelot (Turn 12-15)", 0.66, 0.72, 0.77, 2.0, 0.75, 0.65),
            ("Bus Stop Chicane (Turn 18-19)", 0.88, 0.93, 0.97, 1.0, 0.85, 0.95),
        ],
        tyre_limiter="High vertical/lateral load in Raidillon & Pouhon; rear traction deg out of La Source and Bus Stop.",
        kerb_traps="Raidillon left kerb bottoming & track limits; Les Combes inside kerbs; Bus Stop exit kerb.",
        traction_braking="Bus Stop heavy braking from 330+ km/h locks fronts; La Source & T19 exit wheelspin; Bruxelles downhill lockup.",
        setup_levers="Low-medium wings (balance S1/S3 straight speed vs S2 Pouhon grip), enough ride height to prevent Raidillon plank slap.",
        key_watchouts="Zero compromise on La Source exit and Raidillon line—any lift costs 0.3s all the way up Kemmel Straight.",
    ),
    "Hungaroring": _make_profile(
        "Hungaroring",
        [
            ("Turn 1", 0.08, 0.13, 0.17, 1.0, 0.60, 0.90),
            ("Turn 2-3", 0.20, 0.25, 0.30, 2.0, 0.70, 0.65),
            ("Turn 4-5", 0.34, 0.40, 0.45, 3.0, 0.85, 0.45),
            ("Turn 6-7 Chicane", 0.47, 0.52, 0.57, 1.0, 0.95, 0.80),
            ("Turn 8-11", 0.58, 0.65, 0.72, 2.0, 0.75, 0.50),
            ("Turn 12-13", 0.75, 0.80, 0.85, 1.0, 0.65, 0.85),
            ("Turn 14", 0.87, 0.92, 0.96, 2.0, 0.70, 0.65),
        ],
        tyre_limiter="Relentless rear thermal overheating in hot S2-S3 with almost no cooling straights.",
        kerb_traps="T6-7 chicane high kerbs kick the rear; T4 blind crest kerb & track limits; T11 exit kerb.",
        traction_braking="T1 downhill braking locks FL; T2 & T13 off-camber exits trigger rear wheelspin when rears exceed 105C.",
        setup_levers="Maximum downforce, sharp front turn-in, low on-throttle diff, manage rear tyre temps early in race stints.",
        key_watchouts="Never overdrive S2—overheating rears by T11 destroys T13-14 traction onto the main straight.",
    ),
    "Zandvoort": _make_profile(
        "Zandvoort",
        [
            ("Tarzan (Turn 1)", 0.08, 0.13, 0.17, 1.0, 0.65, 0.90),
            ("Hugenholtz (Turn 3)", 0.20, 0.26, 0.31, 1.0, 0.80, 0.70),
            ("Scheivlak (Turn 7)", 0.40, 0.47, 0.53, 3.0, 0.85, 0.40),
            ("Turn 8-10", 0.56, 0.63, 0.70, 2.0, 0.75, 0.75),
            ("Chicane (Turn 11-12)", 0.73, 0.79, 0.85, 1.0, 0.85, 0.90),
            ("Luyendyk (Turn 13-14)", 0.87, 0.92, 0.96, 3.0, 0.55, 0.20),
        ],
        tyre_limiter="High front-left load through Scheivlak, T8, and banked T3/T14; sand/wind shifts grip.",
        kerb_traps="T3 inside kerb is unforgiving; Scheivlak exit gravel; T11-12 chicane kerbs unsettle exit.",
        traction_braking="T1 Tarzan braking locks fronts; T11 heavy braking into narrow chicane; T10 exit wheelspin.",
        setup_levers="High downforce, strong front turn-in, compliant ride height for banked T3/T14 transitions, soft rear for T12 exit.",
        key_watchouts="Use the high banked line through T3 Hugenholtz to carry exit speed all the way up the hill toward Scheivlak.",
    ),
    "Monza": _make_profile(
        "Monza",
        [
            ("Turn 1-2 Chicane", 0.12, 0.17, 0.22, 1.0, 0.90, 0.98),
            ("Curva Grande (Turn 3)", 0.25, 0.30, 0.34, 3.0, 0.40, 0.15),
            ("Roggia Chicane (Turn 4-5)", 0.38, 0.43, 0.47, 1.0, 0.92, 0.95),
            ("Lesmo 1-2 (Turn 6-7)", 0.50, 0.57, 0.63, 2.0, 0.85, 0.75),
            ("Ascari (Turn 8-10)", 0.70, 0.76, 0.81, 3.0, 0.95, 0.80),
            ("Parabolica (Turn 11)", 0.88, 0.92, 0.96, 2.0, 0.75, 0.80),
        ],
        tyre_limiter="Low aero creates heavy braking instability & rear traction slip out of T2, T5, and Parabolica.",
        kerb_traps="Ascari T8-9 kerbs snap the rear at 200+ km/h; T1-2 & Roggia sausage kerbs launch car; Lesmo 2 exit gravel.",
        traction_braking="Peak calendar lockup zones at T1 (340->70 km/h) and Roggia with skinny wings; T2/T5 exit wheelspin.",
        setup_levers="Minimum drag wings, high ride height/compliant suspension for Ascari/Roggia kerbs, rearward BB (~54-55%), low on-diff.",
        key_watchouts="Brake early enough into T1 & Roggia to square the exit; Ascari exit speed and Parabolica apex decide lap time.",
    ),
    "Baku": _make_profile(
        "Baku",
        [
            ("Turn 1", 0.05, 0.09, 0.13, 1.0, 0.60, 0.95),
            ("Turn 2-3", 0.16, 0.21, 0.26, 1.0, 0.65, 0.95),
            ("Turn 4-7", 0.30, 0.36, 0.42, 1.0, 0.70, 0.85),
            ("Castle Section (Turn 8-11)", 0.44, 0.50, 0.56, 1.0, 0.85, 0.75),
            ("Turn 15-16", 0.60, 0.66, 0.72, 1.0, 0.80, 0.92),
            ("Main Straight (Turn 17-20)", 0.76, 0.85, 0.95, 3.0, 0.55, 0.20),
        ],
        tyre_limiter="Rear thermal degradation from repeated 90-degree traction zones; front tyres cool down on the 2.2 km straight.",
        kerb_traps="Castle T8-9 inside kerb clips the barrier; T15 exit kerb pulls you into the outside wall.",
        traction_braking="Cold fronts into T1/T3 after the main straight -> #1 lockup risk; T15 downhill braking locks FL; T16 exit wheelspin.",
        setup_levers="Low-medium wings for straight speed, low on-throttle diff (50-55%), rearward BB for T1/T3/T15, watch rear temps.",
        key_watchouts="T16 exit is worth half a second down the 2.2 km flat-out section; warm fronts gently before committing to T1.",
    ),
    "Singapore": _make_profile(
        "Singapore",
        [
            ("Turn 1-3", 0.05, 0.11, 0.16, 1.0, 0.80, 0.90),
            ("Turn 5", 0.21, 0.26, 0.31, 2.0, 0.75, 0.70),
            ("Turn 7-8", 0.37, 0.42, 0.47, 1.0, 0.75, 0.92),
            ("Turn 10-13", 0.51, 0.58, 0.64, 1.0, 0.90, 0.85),
            ("Turn 14-16", 0.70, 0.76, 0.81, 1.0, 0.85, 0.88),
            ("Turn 17-19", 0.84, 0.90, 0.96, 2.0, 0.80, 0.75),
        ],
        tyre_limiter="Extreme rear tyre overheating across 19 bumpy street-circuit traction zones; heavy brake heat.",
        kerb_traps="T10 chicane kerbs; T13 hairpin bumpy exit; T16-17 wall-lined apex kerbs.",
        traction_braking="Bumpy braking into T7, T13, and T14 causes front lockups; relentless rear wheelspin on humid street paint.",
        setup_levers="High downforce, soft suspension/ARB for street bumps & kerbs, low on-throttle diff (50%), protect rear temps.",
        key_watchouts="Stay off painted white lines under braking/traction; manage rear surface temp in S2 or S3 turns to ice.",
    ),
    "Texas": _make_profile(
        "Texas",
        [
            ("Turn 1", 0.05, 0.10, 0.14, 1.0, 0.60, 0.85),
            ("Esses (Turn 3-9)", 0.15, 0.24, 0.32, 3.0, 0.80, 0.35),
            ("Turn 11 Hairpin", 0.35, 0.40, 0.45, 1.0, 0.60, 0.92),
            ("Turn 12-15", 0.56, 0.62, 0.68, 1.0, 0.75, 0.95),
            ("Turn 16-18", 0.70, 0.77, 0.84, 3.0, 0.65, 0.45),
            ("Turn 19-20", 0.86, 0.91, 0.96, 2.0, 0.85, 0.75),
        ],
        tyre_limiter="High combined deg: front-left in Esses/T16-18 and rear overheating in T11-15 stadium.",
        kerb_traps="T6-9 inside kerbs & bumps; T19 exit track-limit magnet; T15 bumpy braking kerb.",
        traction_braking="T11 hairpin exit makes or breaks the back straight; T12 heavy braking + T13-15 off-camber trail braking locks FL.",
        setup_levers="Medium-high wings, balanced front response for S1 Esses without making bumpy S3 nervous, low on-diff for T11/T15.",
        key_watchouts="T1 uphill lets you brake surprisingly late; watch strict track limits at T19 and T20 exit.",
    ),
    "Mexico": _make_profile(
        "Mexico",
        [
            ("Turn 1-3", 0.13, 0.18, 0.24, 1.0, 0.85, 0.95),
            ("Turn 4-6", 0.32, 0.38, 0.43, 1.0, 0.85, 0.90),
            ("Esses (Turn 7-11)", 0.47, 0.57, 0.66, 3.0, 0.90, 0.40),
            ("Foro Sol (Turn 12-15)", 0.74, 0.80, 0.86, 1.0, 0.80, 0.90),
            ("Turn 16-17", 0.88, 0.92, 0.96, 2.0, 0.75, 0.55),
        ],
        tyre_limiter="Thin altitude air cuts downforce ~20% -> severe sliding, brake/PU cooling stress, and rear deg out of T3/T6/Foro Sol.",
        kerb_traps="T1-3 and T4-5 high chicane kerbs; S2 Esses kerbs kick rear in thin air; Foro Sol T14-15 kerbs.",
        traction_braking="350+ km/h into T1 with low effective aero = massive front lockup risk; T6 and T15 exit wheelspin.",
        setup_levers="Max downforce wings (still low drag at altitude), soft rear suspension/ARB, low on-diff, monitor brake temps closely.",
        key_watchouts="Car feels looser than wing numbers suggest due to altitude; smooth steering through S2 Esses avoids snap spins.",
    ),
    "Brazil": _make_profile(
        "Brazil",
        [
            ("Senna S (Turn 1-2)", 0.05, 0.11, 0.16, 1.0, 0.80, 0.92),
            ("Descida do Lago (Turn 4)", 0.26, 0.31, 0.36, 2.0, 0.75, 0.85),
            ("Ferradura-Laranjinha (Turn 6-8)", 0.42, 0.49, 0.56, 2.0, 0.70, 0.75),
            ("Pinheirinho-Bico (Turn 9-10)", 0.58, 0.65, 0.72, 1.0, 0.75, 0.88),
            ("Juncao (Turn 12)", 0.75, 0.81, 0.86, 1.0, 0.75, 0.85),
        ],
        tyre_limiter="Rear thermal degradation across technical S2 & front-right wear in anti-clockwise left-handers T4/T12.",
        kerb_traps="T2 inside sausage kerb; T4 exit kerb & bumpy run-off; T8-9 inside kerbs; Juncao exit kerb.",
        traction_braking="Downhill off-camber braking into T1 Senna S & T4 locks inside front; Juncao (T12) traction decides entire uphill climb.",
        setup_levers="Medium-high wings (don't sacrifice S2 grip too far), soft rear/low on-diff for T10 & Juncao, rearward BB for T1.",
        key_watchouts="Nail Juncao (T12) exit—losing 5 km/h there bleeds time all the way up the hill to the finish line.",
    ),
    "Las Vegas": _make_profile(
        "Las Vegas",
        [
            ("Turn 1-4", 0.05, 0.10, 0.16, 1.0, 0.65, 0.92),
            ("Turn 5-6", 0.22, 0.28, 0.34, 1.0, 0.75, 0.85),
            ("Turn 7-9 Sphere", 0.37, 0.43, 0.49, 2.0, 0.85, 0.75),
            ("Turn 12", 0.54, 0.59, 0.64, 1.0, 0.70, 0.90),
            ("Turn 14-16 Chicane", 0.78, 0.85, 0.92, 1.0, 0.85, 0.98),
        ],
        tyre_limiter="Cold night track causes severe front tyre graining & lack of braking bite after the 1.9 km Strip straight.",
        kerb_traps="T7-9 Sphere chicane kerbs; T14-16 tight chicane kerbs punish late entry.",
        traction_braking="T14 braking from 345+ km/h on cold fronts is peak lockup zone; T12 exit traction feeds entire Strip straight.",
        setup_levers="Minimum drag wings, higher front tyre pressures/warmup focus, rearward BB (~54-55%) for T14, low on-diff for T12.",
        key_watchouts="T12 exit onto the Strip is the #1 lap-time corner; keep front brake/tyre temp alive before hitting T14.",
    ),
    "Losail": _make_profile(
        "Losail",
        [
            ("Turn 1-2", 0.08, 0.13, 0.18, 2.0, 0.80, 0.80),
            ("Turn 4-6", 0.22, 0.29, 0.35, 2.0, 0.85, 0.70),
            ("Turn 7-10", 0.40, 0.47, 0.54, 3.0, 0.85, 0.45),
            ("Turn 12-14 Triple Right", 0.58, 0.66, 0.74, 3.0, 0.95, 0.30),
            ("Turn 15-16", 0.78, 0.85, 0.92, 2.0, 0.85, 0.65),
        ],
        tyre_limiter="Punishing front-left lateral wear & overheating through T4, T12-14 triple right, and T15.",
        kerb_traps="Harsh pyramid kerbs & strict track limits at T4, T10, T12-14, and T16.",
        traction_braking="T6 hairpin braking locks FL; flowing mid-speed entries reward trail-braking over aggressive kerb riding.",
        setup_levers="High downforce, strong aero stability for T12-14, watch FL surface temps (>108C) and camber wear.",
        key_watchouts="Stay smooth through T12-14 triple right—scrubbing front-left there kills pace for the whole stint.",
    ),
    "Abu Dhabi": _make_profile(
        "Abu Dhabi",
        [
            ("Turn 1", 0.05, 0.10, 0.14, 2.0, 0.75, 0.75),
            ("Turn 2-4", 0.17, 0.23, 0.28, 3.0, 0.70, 0.30),
            ("Turn 5 Hairpin", 0.32, 0.37, 0.42, 1.0, 0.60, 0.92),
            ("Turn 6-7 Chicane", 0.50, 0.55, 0.60, 1.0, 0.85, 0.90),
            ("Turn 9 Banked", 0.66, 0.71, 0.76, 3.0, 0.75, 0.55),
            ("Hotel Section (Turn 12-16)", 0.78, 0.87, 0.96, 1.0, 0.80, 0.85),
        ],
        tyre_limiter="Rear thermal overheating in S3 Hotel Section (T12-16) after S1-S2 load.",
        kerb_traps="T1 exit track limits; T6-7 chicane kerbs; T9 exit track limits; T14 off-camber hotel kerb.",
        traction_braking="T5 hairpin & T6 chicane heavy braking lockups; T12-16 off-camber exits punish aggressive throttle with wheelspin.",
        setup_levers="Medium downforce, soft rear & low on-throttle diff (50-55%) for S3 traction, protect rear temps on flying laps.",
        key_watchouts="Don't cook rears in T5-T9—the lap is won or lost on rear grip through the T12-16 Hotel Section.",
    ),
}


def get_track_profile(track_name: str) -> TrackProfile | None:
    """Resolve any track alias to its TrackProfile, or None if unknown."""
    canon = canonicalize_track(track_name)
    if not canon:
        return None
    return TRACK_PROFILES.get(canon)


def match_corner_vectorized(track_name: str, lap_frac: float) -> dict[str, Any] | None:
    """Fast vectorized NumPy corner lookup at 20 Hz using float32 structured arrays."""
    profile = get_track_profile(track_name)
    if profile is None or profile.corners.size == 0:
        return None
    f = np.float32(max(0.0, min(1.0, float(lap_frac))))
    arr = profile.corners
    mask = (arr["entry_frac"] <= f) & (f <= arr["exit_frac"])
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return None
    idx = int(hits[0])
    row = arr[idx]
    return {
        "index": idx,
        "name": profile.corner_names[idx],
        "entry_frac": float(row["entry_frac"]),
        "apex_frac": float(row["apex_frac"]),
        "exit_frac": float(row["exit_frac"]),
        "speed_class": int(row["speed_class"]),
        "kerb_risk": round(float(row["kerb_risk"]), 2),
        "lockup_risk": round(float(row["lockup_risk"]), 2),
    }


def resolve_zone_corner(track_name: str, zone_idx: int, num_zones: int = 20) -> dict[str, Any] | None:
    """Map micro-sector index (0..num_zones-1) to its corner metadata via NumPy lookup."""
    mid_frac = (zone_idx + 0.5) / max(1, num_zones)
    return match_corner_vectorized(track_name, mid_frac)


def get_primary_overtake_zone(track_name: str) -> str:
    """Return the track's primary heavy-braking passing corner from the NumPy corner array."""
    profile = get_track_profile(track_name)
    if profile is None or profile.corners.size == 0:
        return "Turn 1"
    arr = profile.corners
    braking_mask = arr["speed_class"] <= 2.0
    cand_indices = np.flatnonzero(braking_mask)
    if cand_indices.size == 0:
        cand_indices = np.arange(arr.size)
    best_idx = int(
        max(
            cand_indices,
            key=lambda i: (
                float(arr["lockup_risk"][int(i)]),
                -float(arr["speed_class"][int(i)]),
                -int(i),
            ),
        )
    )
    return profile.corner_names[best_idx]


def get_track_briefing(track_name: str) -> str:
    """Return a concise ~200-300 token engineering cheat sheet for ONLY the active circuit."""
    profile = get_track_profile(track_name)
    if profile is None:
        return ""

    # Highlight top 2-3 high-risk corners directly from the NumPy array
    arr = profile.corners
    risk_score = arr["kerb_risk"] + arr["lockup_risk"]
    top_indices = np.argsort(risk_score)[::-1][:3]
    hot_corners: list[str] = []
    for idx in top_indices:
        i = int(idx)
        row = arr[i]
        tags: list[str] = []
        if float(row["lockup_risk"]) >= 0.85:
            tags.append("high-lockup")
        if float(row["kerb_risk"]) >= 0.80:
            tags.append("kerb-trap")
        spd = {1: "slow", 2: "med", 3: "fast"}.get(int(row["speed_class"]), "med")
        tag_str = f", {'/'.join(tags)}" if tags else ""
        hot_corners.append(f"{profile.corner_names[i]} ({spd}{tag_str})")

    return (
        f"[CIRCUIT BRIEFING — {profile.name}] (Silent active-track engineering cheat sheet; "
        f"use naturally when coaching corners or setups—never recite verbatim):\n"
        f"- Key Corners: {'; '.join(hot_corners)}.\n"
        f"- Tyre Limiter: {profile.tyre_limiter}\n"
        f"- Kerb Traps: {profile.kerb_traps}\n"
        f"- Braking & Traction: {profile.traction_braking}\n"
        f"- Primary Setup Levers: {profile.setup_levers}\n"
        f"- Engineering Watchouts: {profile.key_watchouts}"
    )


def get_memory_footprint_bytes() -> int:
    """Return total byte footprint of all 24 circuits' NumPy arrays + text notes."""
    total = 0
    for prof in TRACK_PROFILES.values():
        total += int(prof.corners.nbytes)
        total += sum(len(n.encode("utf-8")) for n in prof.corner_names)
        total += (
            len(prof.tyre_limiter.encode("utf-8"))
            + len(prof.kerb_traps.encode("utf-8"))
            + len(prof.traction_braking.encode("utf-8"))
            + len(prof.setup_levers.encode("utf-8"))
            + len(prof.key_watchouts.encode("utf-8"))
        )
    return total


def self_test_track_knowledge() -> tuple[bool, str]:
    """Verify all 24 official F1 25 circuits, <50 KB footprint, vectorized lookup, and briefing."""
    count = len(TRACK_PROFILES)
    mem_bytes = get_memory_footprint_bytes()
    if count != 24:
        return False, f"Expected 24 F1 25 circuits, found {count}."
    if mem_bytes >= 50_000:
        return False, f"Knowledge base too large: {mem_bytes} bytes (>= 50 KB)."

    briefing = get_track_briefing("Melbourne")
    if not briefing or "Turn 13-14" not in briefing or "Turn 9-10" not in briefing:
        return False, f"Melbourne briefing missing expected corner details: {briefing[:120]}"

    alias_briefing = get_track_briefing("Albert Park")
    if alias_briefing != briefing:
        return False, "Alias canonicalization ('Albert Park' -> 'Melbourne') failed."

    hit = match_corner_vectorized("Melbourne", 0.64)
    if not hit or hit.get("name") != "Turn 9-10" or hit.get("speed_class") != 3:
        return False, f"Vectorized corner lookup failed at Melbourne 0.64: {hit}"

    shanghai_pass = get_primary_overtake_zone("Shanghai")
    mexico_pass = get_primary_overtake_zone("Mexico")
    if "Turn 14" not in shanghai_pass or "Turn 1" not in mexico_pass:
        return False, f"Primary overtake zone mismatch: Shanghai={shanghai_pass}, Mexico={mexico_pass}"

    return True, (
        f"24 circuits OK ({mem_bytes / 1024:.1f} KB < 50 KB) | "
        f"Melbourne briefing={len(briefing)} chars | 0.64 -> {hit['name']} (kerb={hit['kerb_risk']})"
    )
