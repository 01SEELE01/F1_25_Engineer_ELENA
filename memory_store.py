"""Lightweight atomic JSON driver memory store for F1 25 AI Race Engineer.

Persists driver preferences, per-track setup notes, recurring driving errors,
strategy notes, and rolling recent session takeaways in `driver_memory.json`
with zero runtime overhead while driving.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

# Caps to keep injected context compact (<300 tokens)
MAX_PROFILE_NOTES = 12
MAX_NOTES_PER_TRACK_BUCKET = 5  # 3 buckets x 5 <= 15 entries max per track
MAX_RECENT_SESSIONS = 10
MAX_NOTE_LEN = 180

VALID_CATEGORIES = ("setup", "error", "strategy", "preference")

_CATEGORY_TO_TRACK_KEY = {
    "setup": "setup_notes",
    "error": "driving_errors",
    "strategy": "best_laps_and_strategy",
}

_TRACK_ALIASES: dict[str, str] = {
    "albert park": "Melbourne",
    "australia": "Melbourne",
    "melbourne": "Melbourne",
    "bahrain": "Sakhir",
    "sakhir": "Sakhir",
    "saudi": "Jeddah",
    "saudi arabia": "Jeddah",
    "jeddah": "Jeddah",
    "jeddah corniche": "Jeddah",
    "china": "Shanghai",
    "shanghai": "Shanghai",
    "japan": "Suzuka",
    "suzuka": "Suzuka",
    "miami": "Miami",
    "imola": "Imola",
    "monaco": "Monaco",
    "montreal": "Montreal",
    "canada": "Montreal",
    "spain": "Catalunya",
    "barcelona": "Catalunya",
    "catalunya": "Catalunya",
    "austria": "Austria",
    "red bull ring": "Austria",
    "spielberg": "Austria",
    "silverstone": "Silverstone",
    "britain": "Silverstone",
    "uk": "Silverstone",
    "hungary": "Hungaroring",
    "hungaroring": "Hungaroring",
    "budapest": "Hungaroring",
    "spa": "Spa",
    "spa francorchamps": "Spa",
    "spa-francorchamps": "Spa",
    "belgium": "Spa",
    "zandvoort": "Zandvoort",
    "netherlands": "Zandvoort",
    "dutch": "Zandvoort",
    "monza": "Monza",
    "italy": "Monza",
    "baku": "Baku",
    "azerbaijan": "Baku",
    "singapore": "Singapore",
    "marina bay": "Singapore",
    "cota": "Texas",
    "austin": "Texas",
    "texas": "Texas",
    "mexico": "Mexico",
    "mexico city": "Mexico",
    "interlagos": "Brazil",
    "sao paulo": "Brazil",
    "brazil": "Brazil",
    "las vegas": "Las Vegas",
    "vegas": "Las Vegas",
    "qatar": "Losail",
    "lusail": "Losail",
    "losail": "Losail",
    "abu dhabi": "Abu Dhabi",
    "yas marina": "Abu Dhabi",
    "portimao": "Portimao",
    "paul ricard": "Paul Ricard",
    "madrid": "Madrid",
    "silverstone reverse": "Silverstone Reverse",
    "austria reverse": "Austria Reverse",
    "zandvoort reverse": "Zandvoort Reverse",
}


def canonicalize_track(track: str) -> str:
    """Normalize track names consistently across telemetry, voice, and files."""
    cleaned = re.sub(r"[_]+", " ", (track or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in _TRACK_ALIASES:
        return _TRACK_ALIASES[low]
    return cleaned.title() if cleaned.islower() or cleaned.isupper() else cleaned


def _normalize_note(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) > MAX_NOTE_LEN:
        cleaned = cleaned[: MAX_NOTE_LEN - 3].rstrip() + "..."
    return cleaned


def _dedup_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _append_dedup(items: list[str], note: str, cap: int) -> bool:
    """Append note with case/punctuation-insensitive dedup; returns True if new."""
    key = _dedup_key(note)
    if not key:
        return False
    existed = False
    filtered: list[str] = []
    for existing in items:
        if _dedup_key(existing) == key:
            existed = True
            continue
        filtered.append(existing)
    filtered.append(note)
    items[:] = filtered[-cap:]
    return not existed


def _default_memory() -> dict[str, Any]:
    return {
        "version": 1,
        "driver_profile": [],
        "tracks": {},
        "recent_sessions": [],
        "meta": {"last_learned_file": ""},
    }


def _default_track_entry() -> dict[str, list[str]]:
    return {
        "setup_notes": [],
        "driving_errors": [],
        "best_laps_and_strategy": [],
    }


class DriverMemoryStore:
    """Thread-safe, atomic local JSON memory store (`driver_memory.json`)."""

    def __init__(self, path: str | Path = "driver_memory.json"):
        self.path = Path(path).resolve()
        self._lock = threading.Lock()
        self._data: dict[str, Any] = _default_memory()
        self.session_notes: list[dict[str, str]] = []
        self.load()

    def load(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.exists():
                self._data = _default_memory()
                self._write_atomic_unlocked()
                return self._data
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("Root JSON must be an object")
                data = _default_memory()
                profile = raw.get("driver_profile")
                if isinstance(profile, list):
                    data["driver_profile"] = [str(x) for x in profile if str(x).strip()][-MAX_PROFILE_NOTES:]
                elif isinstance(profile, dict):
                    data["driver_profile"] = [
                        f"{k}: {v}" for k, v in profile.items() if v is not None and str(v).strip()
                    ][-MAX_PROFILE_NOTES:]

                tracks = raw.get("tracks")
                if isinstance(tracks, dict):
                    for t_name, t_val in tracks.items():
                        canon = canonicalize_track(str(t_name))
                        if not canon or not isinstance(t_val, dict):
                            continue
                        entry = _default_track_entry()
                        for bucket in entry:
                            vals = t_val.get(bucket)
                            if isinstance(vals, list):
                                entry[bucket] = [str(x) for x in vals if str(x).strip()][
                                    -MAX_NOTES_PER_TRACK_BUCKET:
                                ]
                        data["tracks"][canon] = entry

                recent = raw.get("recent_sessions")
                if isinstance(recent, list):
                    cleaned_recent = [r for r in recent if isinstance(r, dict) and r.get("summary")]
                    data["recent_sessions"] = cleaned_recent[-MAX_RECENT_SESSIONS:]

                meta = raw.get("meta")
                if isinstance(meta, dict):
                    data["meta"]["last_learned_file"] = str(meta.get("last_learned_file") or "")

                self._data = data
            except Exception as exc:
                backup_path = self.path.with_name(
                    f"{self.path.stem}.corrupt-{int(time.time())}.json"
                )
                try:
                    shutil.copy2(self.path, backup_path)
                except Exception as backup_exc:
                    print(
                        f"[Memory] Could not read {self.path.name} ({exc}) and backup failed "
                        f"({backup_exc}); refusing to overwrite."
                    )
                    raise
                print(
                    f"[Memory] Could not read {self.path.name} ({exc}); "
                    f"backed up corrupt file to {backup_path.name} and starting fresh."
                )
                self._data = _default_memory()
                self._write_atomic_unlocked()
            return self._data

    def _write_atomic_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.stem}_",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def save_note(
        self,
        category: str,
        note: str,
        track: str = "",
        *,
        record_for_session: bool = True,
    ) -> dict[str, Any]:
        """Persist a single categorized driver note atomically."""
        cat = (category or "").strip().lower()
        alias_map = {
            "setup_notes": "setup",
            "car_setup": "setup",
            "driving_error": "error",
            "driving_errors": "error",
            "mistake": "error",
            "best_laps_and_strategy": "strategy",
            "tyre": "strategy",
            "pit": "strategy",
            "profile": "preference",
            "driver_profile": "preference",
            "pref": "preference",
        }
        cat = alias_map.get(cat, cat)
        if cat not in VALID_CATEGORIES:
            return {
                "saved": False,
                "error": f"Invalid category '{category}'. Use one of: {', '.join(VALID_CATEGORIES)}.",
            }

        clean_note = _normalize_note(note)
        if not clean_note:
            return {"saved": False, "error": "Note text cannot be empty."}

        canon_track = canonicalize_track(track)

        with self._lock:
            if cat == "preference":
                is_new = _append_dedup(self._data["driver_profile"], clean_note, MAX_PROFILE_NOTES)
                scope = "driver_profile"
            else:
                if not canon_track:
                    canon_track = "General"
                track_entry = self._data["tracks"].setdefault(canon_track, _default_track_entry())
                bucket = _CATEGORY_TO_TRACK_KEY[cat]
                is_new = _append_dedup(track_entry[bucket], clean_note, MAX_NOTES_PER_TRACK_BUCKET)
                scope = f"tracks.{canon_track}.{bucket}"

            self._write_atomic_unlocked()

        if record_for_session:
            self.session_notes.append(
                {
                    "category": cat,
                    "track": canon_track,
                    "note": clean_note,
                }
            )

        return {
            "saved": True,
            "deduplicated": not is_new,
            "scope": scope,
            "track": canon_track or "profile",
            "note": clean_note,
        }

    def add_session_summary(
        self,
        track: str,
        session_type: str,
        summary: str,
        *,
        date_str: str = "",
        source_file: str = "",
        best_lap: str = "",
        lap_count: int | None = None,
        top_corner_hotspot: str = "",
    ) -> None:
        """Append a compact 1-2 line session takeaway into the rolling 10-session log."""
        clean_summary = _normalize_note(summary)
        if not clean_summary:
            return
        canon_track = canonicalize_track(track) or "Unknown"
        entry: dict[str, Any] = {
            "date": date_str or datetime.now().strftime("%Y-%m-%d"),
            "track": canon_track,
            "session_type": (session_type or "Session").strip()[:32],
            "summary": clean_summary,
        }
        if best_lap:
            entry["best_lap"] = best_lap.strip()[:20]
        if lap_count is not None and lap_count >= 0:
            entry["lap_count"] = int(lap_count)
        if top_corner_hotspot:
            entry["top_corner_hotspot"] = _normalize_note(top_corner_hotspot)[:90]
        with self._lock:
            recent: list[dict[str, Any]] = self._data["recent_sessions"]
            # Avoid exact duplicate consecutive entry
            if not (
                recent
                and recent[-1].get("track") == entry["track"]
                and _dedup_key(str(recent[-1].get("summary", ""))) == _dedup_key(clean_summary)
            ):
                recent.append(entry)
                self._data["recent_sessions"] = recent[-MAX_RECENT_SESSIONS:]
            if source_file:
                self._data["meta"]["last_learned_file"] = source_file
            self._write_atomic_unlocked()

    def get_last_learned_file(self) -> str:
        with self._lock:
            return str(self._data.get("meta", {}).get("last_learned_file") or "")

    def get_memory(self, track: str = "") -> dict[str, Any]:
        """Return compact driver profile + track-specific notes + last 3 session takeaways."""
        canon_track = canonicalize_track(track)
        with self._lock:
            out: dict[str, Any] = {
                "driver_profile": list(self._data.get("driver_profile") or []),
                "recent_sessions": list((self._data.get("recent_sessions") or [])[-3:]),
            }
            tracks = self._data.get("tracks") or {}
            if canon_track and canon_track in tracks:
                out["track"] = canon_track
                out["track_notes"] = {
                    k: list(v) for k, v in tracks[canon_track].items() if v
                }
            elif canon_track:
                out["track"] = canon_track
                out["track_notes"] = {}
            else:
                out["known_tracks"] = sorted(tracks.keys())
            return out

    def format_startup_context(self, max_chars: int = 900) -> str:
        """Compact profile + recent session summary for startup system instruction (<250 tokens)."""
        with self._lock:
            profile = list(self._data.get("driver_profile") or [])[-8:]
            recent = list(self._data.get("recent_sessions") or [])[-4:]

        if not profile and not recent:
            return ""

        lines: list[str] = ["Driver Memory (Persistent):"]
        if profile:
            lines.append("Preferences: " + " | ".join(profile))
        if recent:
            sess_parts = [
                f"{r.get('date', '')} {r.get('track', '?')} ({r.get('session_type', '')}): {r.get('summary', '')}"
                for r in recent
            ]
            lines.append("Recent sessions: " + " ; ".join(sess_parts))

        text = "\n".join(lines)
        return text[:max_chars]

    def format_track_context(self, track: str, max_chars: int = 850) -> str:
        """Compact circuit-specific memory string for silent injection on track change."""
        canon = canonicalize_track(track)
        if not canon:
            return ""
        with self._lock:
            entry = (self._data.get("tracks") or {}).get(canon)
            if not entry:
                return ""
            setups = list(entry.get("setup_notes") or [])[-MAX_NOTES_PER_TRACK_BUCKET:]
            errors = list(entry.get("driving_errors") or [])[-MAX_NOTES_PER_TRACK_BUCKET:]
            strat = list(entry.get("best_laps_and_strategy") or [])[-MAX_NOTES_PER_TRACK_BUCKET:]

        if not (setups or errors or strat):
            return ""

        lines = [f"[TRACK MEMORY - {canon}] (Silent context for the driver; reference naturally when relevant):"]
        if setups:
            lines.append("Setup notes: " + " | ".join(setups))
        if errors:
            lines.append("Watch-out errors: " + " | ".join(errors))
        if strat:
            lines.append("Strategy/pace: " + " | ".join(strat))

        return "\n".join(lines)[:max_chars]

    def verify_round_trip(self) -> tuple[bool, str]:
        """Non-destructive read/write self-test for `--test`."""
        probe_note = "__self_test_memory_probe__"
        try:
            with self._lock:
                original = json.loads(json.dumps(self._data))
                self._data["driver_profile"].append(probe_note)
                self._write_atomic_unlocked()
            # Reload from disk and confirm persistence
            reloaded = json.loads(self.path.read_text(encoding="utf-8"))
            ok = probe_note in (reloaded.get("driver_profile") or [])
            with self._lock:
                self._data = original
                self._write_atomic_unlocked()
            if not ok:
                return False, "Probe note not found after reload."
            return True, f"Read/write OK ({self.path})"
        except Exception as exc:
            return False, f"Memory self-test failed: {exc}"


# ---------------------------------------------------------------------------
# All-Time Track PB Store (`track_pbs.json`, atomic JSON)
# ---------------------------------------------------------------------------


class TrackPBStore:
    """Thread-safe, atomic local store for per-circuit all-time PBs & 20-zone reference laps."""

    def __init__(self, path: str | Path = "track_pbs.json"):
        self.path = Path(path).resolve()
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {"version": 1, "tracks": {}}
        self.load()

    def load(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.exists():
                self._data = {"version": 1, "tracks": {}}
                self._write_atomic_unlocked()
                return self._data
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("tracks"), dict):
                    self._data = raw
                else:
                    raise ValueError("Invalid track PBs JSON structure")
            except Exception as exc:
                backup_path = self.path.with_name(
                    f"{self.path.stem}.corrupt-{int(time.time())}.json"
                )
                try:
                    shutil.copy2(self.path, backup_path)
                except Exception as backup_exc:
                    print(
                        f"[TrackPB] Could not read {self.path.name} ({exc}) and backup failed "
                        f"({backup_exc}); refusing to overwrite."
                    )
                    raise
                print(
                    f"[TrackPB] Could not read {self.path.name} ({exc}); "
                    f"backed up corrupt file to {backup_path.name} and starting fresh."
                )
                self._data = {"version": 1, "tracks": {}}
                self._write_atomic_unlocked()
            return self._data

    def _write_atomic_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.stem}_",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def get_track_pb(self, track: str) -> dict[str, Any] | None:
        canon = canonicalize_track(track)
        if not canon:
            return None
        with self._lock:
            rec = self._data.get("tracks", {}).get(canon)
            return json.loads(json.dumps(rec)) if isinstance(rec, dict) else None

    def get_compact_pb(self, track: str) -> dict[str, Any] | None:
        """Compact PB summary (omits verbose 20-zone list) for low-token Elena prompts."""
        rec = self.get_track_pb(track)
        if not rec:
            return None
        return {
            "track": canonicalize_track(track),
            "best_lap_str": rec.get("best_lap_str"),
            "best_lap_ms": rec.get("best_lap_ms"),
            "s1_ms": rec.get("s1_ms"),
            "s2_ms": rec.get("s2_ms"),
            "s3_ms": rec.get("s3_ms"),
            "compound": rec.get("compound"),
            "date": rec.get("date"),
            "setup_snapshot": rec.get("setup_snapshot") or {},
        }

    def update_if_faster(
        self,
        *,
        track: str,
        best_lap_ms: int,
        best_lap_str: str,
        s1_ms: int = 0,
        s2_ms: int = 0,
        s3_ms: int = 0,
        compound: str = "",
        setup_snapshot: dict[str, Any] | None = None,
        zones: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Atomically persist a new all-time PB if faster than existing record."""
        canon = canonicalize_track(track)
        if not canon or best_lap_ms <= 20_000:
            return False
        with self._lock:
            tracks = self._data.setdefault("tracks", {})
            existing = tracks.get(canon)
            if isinstance(existing, dict):
                prev_ms = int(existing.get("best_lap_ms") or 0)
                if prev_ms > 0 and best_lap_ms >= prev_ms:
                    return False
            tracks[canon] = {
                "best_lap_ms": int(best_lap_ms),
                "best_lap_str": best_lap_str,
                "s1_ms": int(s1_ms),
                "s2_ms": int(s2_ms),
                "s3_ms": int(s3_ms),
                "compound": compound or "",
                "date": datetime.now().strftime("%Y-%m-%d"),
                "setup_snapshot": setup_snapshot or {},
                "zones": [
                    {
                        "z": int(z["z"]),
                        "t": int(z.get("t", 0)),
                        "entry": int(z.get("entry", 0)),
                        "apex": int(z.get("apex", 0)),
                        "max": int(z.get("max", 0)),
                    }
                    for z in (zones or [])
                    if isinstance(z, dict) and "z" in z
                ],
            }
            self._write_atomic_unlocked()
            return True

    def verify_round_trip(self) -> tuple[bool, str]:
        """Non-destructive atomic read/write self-test for `--test`."""
        probe_track = "__SelfTestCircuit__"
        try:
            with self._lock:
                original = json.loads(json.dumps(self._data))
                self._data.setdefault("tracks", {})[probe_track] = {
                    "best_lap_ms": 82400,
                    "best_lap_str": "1:22.400",
                    "zones": [{"z": 1, "t": 4100, "apex": 190, "max": 310}],
                }
                self._write_atomic_unlocked()
            reloaded = json.loads(self.path.read_text(encoding="utf-8"))
            ok = probe_track in (reloaded.get("tracks") or {})
            with self._lock:
                self._data = original
                self._write_atomic_unlocked()
            if not ok:
                return False, "Probe PB missing after reload."
            return True, f"Read/write OK ({self.path.name})"
        except Exception as exc:
            return False, f"track_pbs.json self-test failed: {exc}"


# ---------------------------------------------------------------------------
# Pits n' Giggles Saved Session Extractor (recursive subfolder discovery)
# ---------------------------------------------------------------------------


def _iter_png_session_files(data_dir: str | Path) -> list[Path]:
    """Recursively discover saved Pits n' Giggles session JSONs newest-first."""
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        return []

    candidates: list[Path] = []
    for pattern in ("*.json", "*.json.gz"):
        for p in root.rglob(pattern):
            if p.name.startswith(".") or "session_cache" in p.name.lower():
                continue
            if p.is_file():
                candidates.append(p)

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates


def find_latest_png_session_file(data_dir: str | Path) -> Path | None:
    """Find the newest Pits n' Giggles saved session JSON across all subfolders."""
    files = _iter_png_session_files(data_dir)
    return files[0] if files else None


def _parse_session_filename(path: Path) -> tuple[str, str, str]:
    """Parse fallback (session_type, track, date_str) from e.g. Practice_3_Melbourne_2026_12_22_20_01_15.json."""
    stem = path.name
    for ext in (".json.gz", ".json"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    m = re.match(r"^(.+?)_(\d{4}_\d{2}_\d{2})_\d{2}_\d{2}_\d{2}$", stem)
    date_str = m.group(2).replace("_", "-") if m else datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
    prefix = m.group(1) if m else stem
    tokens = prefix.split("_")
    # Match known track name at the end of prefix
    track = ""
    sess_type = ""
    for split_len in (2, 1):
        if len(tokens) > split_len:
            cand = " ".join(tokens[-split_len:])
            if cand.lower() in _TRACK_ALIASES:
                track = canonicalize_track(cand)
                sess_type = " ".join(tokens[:-split_len])
                break
    if not track and len(tokens) >= 2:
        track = canonicalize_track(tokens[-1])
        sess_type = " ".join(tokens[:-1])
    return sess_type, track, date_str


def _load_json_maybe_gz(path: Path) -> Any:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return json.load(fh)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        return json.load(fh)


def _find_player_entry(data: dict[str, Any]) -> dict[str, Any] | None:
    """Best-effort locator for the player's driver block in Pits n' Giggles saved JSON."""
    for key in ("classification-data", "classification_data", "drivers", "participants"):
        block = data.get(key)
        if isinstance(block, list):
            for item in block:
                if isinstance(item, dict) and (
                    item.get("is-player") is True
                    or item.get("is_player") is True
                    or item.get("isPlayer") is True
                ):
                    return item
            player_idx = data.get("player_index") or data.get("player-index")
            if isinstance(player_idx, int) and 0 <= player_idx < len(block) and isinstance(block[player_idx], dict):
                return block[player_idx]
    return None


def summarize_png_session_file(path: Path) -> dict[str, Any]:
    """Extract a compact, low-token summary from a Pits n' Giggles v4.4.2 saved session JSON."""
    fn_sess_type, fn_track, fn_date = _parse_session_filename(path)
    raw = _load_json_maybe_gz(path)
    if not isinstance(raw, dict):
        return {"file": path.name, "error": "Unexpected session JSON root"}

    sess_info = (
        raw.get("session-info")
        or raw.get("session_info")
        or raw.get("session")
        or {}
    )
    if not isinstance(sess_info, dict):
        sess_info = {}

    track = ""
    for k in ("track-id", "track_id", "track", "track-name", "track_name", "circuit"):
        v = sess_info.get(k)
        if isinstance(v, str) and v.strip():
            track = canonicalize_track(v)
            break
        if isinstance(v, dict):
            name = v.get("name") or v.get("track_name")
            if isinstance(name, str) and name.strip():
                track = canonicalize_track(name)
                break
    track = track or fn_track or "Unknown"

    session_type = ""
    for k in ("session-type", "session_type", "session_name"):
        v = sess_info.get(k)
        if isinstance(v, str) and v.strip():
            session_type = v.strip()
            break
    session_type = session_type or fn_sess_type or "Session"

    summary: dict[str, Any] = {
        "date": fn_date,
        "file": path.name,
        "track": track,
        "session_type": session_type,
    }

    for k in ("weather", "air-temperature", "track-temperature", "total-laps", "total_laps", "ai-difficulty"):
        if k in sess_info and sess_info[k] is not None:
            summary[k] = sess_info[k]

    player = _find_player_entry(raw)
    if player:
        fc = player.get("final-classification") or {}
        sh = player.get("session-history") or {}
        cs = player.get("car-setup") or {}
        cd = player.get("car-damage") or {}
        p_compact: dict[str, Any] = {
            "driver": player.get("driver-name"),
            "pos": fc.get("position") or player.get("track-position"),
            "best_lap": fc.get("best-lap-time-str"),
            "best_lap_ms": fc.get("best-lap-time-ms"),
            "laps": fc.get("num-laps") or sh.get("num-laps"),
            "top_kph": player.get("top-speed-kmph"),
            "tyres": fc.get("tyre-stints-visual"),
            "penalties_s": fc.get("penalties-time"),
            "warnings": len(player.get("warning-penalty-history") or []),
        }
        if isinstance(cs, dict) and cs.get("is-valid") is not False and cs:
            p_compact["setup"] = {
                "wings": f"{cs.get('front-wing')}/{cs.get('rear-wing')}",
                "diff": f"{cs.get('on-throttle')}/{cs.get('off-throttle')}",
                "brake_bias": cs.get("brake-bias"),
                "brake_pressure": cs.get("brake-pressure"),
                "susp": f"{cs.get('front-suspension')}/{cs.get('rear-suspension')}",
                "arb": f"{cs.get('front-anti-roll-bar')}/{cs.get('rear-anti-roll-bar')}",
                "ride_height": f"{cs.get('front-suspension-height')}/{cs.get('rear-suspension-height')}",
            }
        if isinstance(cd, dict) and cd.get("tyres-wear"):
            p_compact["end_tyre_wear"] = [round(float(x), 1) for x in cd["tyres-wear"][:4]]
        summary["player"] = {k: v for k, v in p_compact.items() if v is not None}

    return summary


def list_recent_png_sessions(
    data_dir: str | Path,
    track: str = "",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Recursively list compact summaries of recent saved Pits n' Giggles sessions."""
    canon_filter = canonicalize_track(track)
    files = _iter_png_session_files(data_dir)
    results: list[dict[str, Any]] = []
    for p in files:
        if len(results) >= limit:
            break
        if canon_filter:
            _, fn_track, _ = _parse_session_filename(p)
            if fn_track and fn_track != canon_filter:
                continue
        try:
            s = summarize_png_session_file(p)
            if canon_filter and canonicalize_track(str(s.get("track", ""))) != canon_filter:
                continue
            player = s.get("player") or {}
            compact_entry: dict[str, Any] = {
                "date": s.get("date"),
                "track": s.get("track"),
                "session": s.get("session_type"),
                "pos": player.get("pos"),
                "best_lap": player.get("best_lap"),
                "laps": player.get("laps"),
                "top_kph": player.get("top_kph"),
                "tyres": player.get("tyres"),
                "setup": player.get("setup"),
            }
            results.append({k: v for k, v in compact_entry.items() if v is not None})
        except Exception:
            continue
    return results
