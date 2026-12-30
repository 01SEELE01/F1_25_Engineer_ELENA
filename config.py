"""Single source of truth for F1 25 AI Race Engineer configuration and `.env` sync."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import tempfile

from dotenv import load_dotenv

from audio_engine import resolve_audio_device
from wheel_input import PTTBinding

APP_VERSION = "0.3.0-beta"
APP_VERSION_LABEL = "v0.3.0 (Early Beta)"
PLACEHOLDER_KEYS = {"", "paste_your_key_here", "your_gemini_api_key_here"}
_SECRET_KEYS = {"GEMINI_API_KEY"}


def get_app_dir() -> Path:
    """Resolve base app directory: next to the .exe when frozen, else the source folder."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


PROJECT_DIR = get_app_dir()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = os.getenv(name, "").strip()
    try:
        val = int(raw) if raw else default
    except ValueError:
        val = default
    return max(minimum, val) if minimum is not None else val


def _env_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = os.getenv(name, "").strip()
    try:
        val = float(raw) if raw else default
    except ValueError:
        val = default
    if minimum is not None:
        val = max(minimum, val)
    if maximum is not None:
        val = min(maximum, val)
    return val


def read_env_values(env_path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` (returns empty dict if missing)."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    try:
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            key = k.strip()
            if key:
                values[key] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return values


def needs_first_run_setup(env_path: Path) -> bool:
    """Return True if `.env` is missing or GEMINI_API_KEY is blank/placeholder."""
    if not env_path.exists():
        return True
    try:
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("GEMINI_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                return val.lower() in PLACEHOLDER_KEYS
    except Exception:
        return True
    return True


def _write_lines_atomic(target: Path, lines: list[str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".env_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def update_env_file(
    env_path: Path,
    updates: dict[str, str],
    example_path: Path | None = None,
) -> None:
    """Atomically update or append key=value pairs in `.env`, preserving comments & other keys."""
    if not env_path.exists() and example_path is not None and example_path.exists():
        lines = example_path.read_text(encoding="utf-8", errors="replace").splitlines()
    elif env_path.exists():
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    else:
        lines = []

    remaining = dict(updates)
    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                out_lines.append(f"{key}={remaining.pop(key)}")
                continue
        out_lines.append(line)

    if remaining:
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        for key, val in remaining.items():
            out_lines.append(f"{key}={val}")

    _write_lines_atomic(env_path, out_lines)


def sync_missing_env_keys(env_path: Path, example_path: Path) -> list[str]:
    """Append any missing non-secret keys from `.env.example` into an existing `.env`.

    Never modifies or overwrites `GEMINI_API_KEY` or any key already present in `.env`.
    Returns the list of newly appended key names.
    """
    if not env_path.exists() or not example_path.exists():
        return []

    env_lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    existing_keys: set[str] = set()
    for line in env_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            existing_keys.add(stripped.split("=", 1)[0].strip())

    missing_entries: list[tuple[str, str]] = []
    for line in example_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, default_val = stripped.split("=", 1)
        key = key.strip()
        if not key or key in _SECRET_KEYS or key in existing_keys:
            continue
        existing_keys.add(key)
        missing_entries.append((key, default_val.strip()))

    if not missing_entries:
        return []

    out_lines = list(env_lines)
    if out_lines and out_lines[-1].strip():
        out_lines.append("")
    out_lines.append("# Synced default keys from .env.example")
    for key, default_val in missing_entries:
        out_lines.append(f"{key}={default_val}")

    _write_lines_atomic(env_path, out_lines)
    return [key for key, _ in missing_entries]


@dataclass
class AppConfig:
    """Typed runtime configuration loaded from `.env`."""

    project_dir: Path
    env_path: Path
    example_path: Path

    # Secrets & models (api_key excluded from repr so it is never printed in logs)
    api_key: str = field(repr=False)
    live_model: str
    strategy_model: str
    enable_strategy_helper: bool

    # Personas & Factory
    driver_name: str
    engineer_name: str
    factory_engineer_name: str
    agy_cmd: str

    # Telemetry
    mcp_url: str
    udp_enabled: bool
    udp_host: str
    udp_port: int

    # Audio & Push-to-Talk
    mic_mode: str
    ptt_binding: PTTBinding
    radio_beep: bool
    radio_fx_enabled: bool
    playback_gain: float
    open_mic_echo_gate: bool
    echo_gate_tail_ms: int
    in_dev: int | None
    out_dev: int | None

    # Alerts & Automation
    alert_interval_sec: float
    alert_cooldown_sec: float
    auto_preflight_on_start: bool
    auto_wheel_check_on_start: bool
    auto_lap_callouts: bool
    auto_learn_on_exit: bool
    auto_factory_on_exit: bool

    # Local paths
    memory_path: Path
    track_pbs_path: Path
    queue_path: Path
    setups_dir: Path
    logs_dir: Path
    persona_path: Path
    custom_radio_beep_path: Path
    png_data_dir: Path
    synced_env_keys: list[str] = field(default_factory=list)


def load_config(project_dir: Path, *, sync_env: bool = True) -> AppConfig:
    """Sync missing keys from `.env.example`, load `.env`, and return a typed `AppConfig`."""
    project_dir = project_dir.resolve()
    env_path = project_dir / ".env"
    example_path = project_dir / ".env.example"

    synced_keys = sync_missing_env_keys(env_path, example_path) if sync_env else []
    load_dotenv(env_path, override=True)

    driver_name = os.getenv("DRIVER_NAME", "Driver").strip() or "Driver"
    engineer_name = os.getenv("ENGINEER_NAME", "Elena").strip() or "Elena"
    factory_name = os.getenv("FACTORY_ENGINEER_NAME", "Marco").strip() or "Marco"
    agy_cmd = os.getenv("AGY_CMD", "agy").strip() or "agy"

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    live_model = os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live").strip() or "gemini-4-live"
    strategy_model = os.getenv("GEMINI_STRATEGY_MODEL", "gemini-4-hydrogen").strip() or "gemini-4-hydrogen"
    enable_strategy = _env_bool("ENABLE_STRATEGY_HELPER", True)

    default_memory = project_dir / "driver_memory.json"
    default_png_data = project_dir.parent / "PitsNGiggles" / "data"
    raw_memory = Path(os.getenv("DRIVER_MEMORY_PATH", str(default_memory)).strip() or str(default_memory))
    memory_path = raw_memory if raw_memory.is_absolute() else (project_dir / raw_memory)
    png_data_dir = Path(os.getenv("PNG_DATA_DIR", str(default_png_data)).strip() or str(default_png_data))

    mic_mode = os.getenv("MIC_MODE", "ptt").strip().lower()
    if mic_mode not in ("ptt", "vad"):
        mic_mode = "ptt"

    ptt_source = os.getenv("PTT_SOURCE", "keyboard").strip().lower()
    if ptt_source not in ("wheel", "keyboard"):
        ptt_source = "keyboard"
    ptt_binding = PTTBinding(
        source=ptt_source,
        key_name=os.getenv("PTT_KEY", "RIGHT_CTRL").strip() or "RIGHT_CTRL",
        wheel_id=_env_int("PTT_WHEEL_ID", 0, minimum=0),
        wheel_button=_env_int("PTT_WHEEL_BUTTON", 1, minimum=1),
    )

    in_dev = resolve_audio_device(os.getenv("AUDIO_INPUT_DEVICE", ""), "input")
    out_dev = resolve_audio_device(os.getenv("AUDIO_OUTPUT_DEVICE", ""), "output")

    return AppConfig(
        project_dir=project_dir,
        env_path=env_path,
        example_path=example_path,
        api_key=api_key,
        live_model=live_model,
        strategy_model=strategy_model,
        enable_strategy_helper=enable_strategy,
        driver_name=driver_name,
        engineer_name=engineer_name,
        factory_engineer_name=factory_name,
        agy_cmd=agy_cmd,
        mcp_url=os.getenv("PNG_MCP_URL", "http://localhost:4770").strip() or "http://localhost:4770",
        udp_enabled=_env_bool("UDP_FALLBACK_ENABLE", True),
        udp_host=os.getenv("UDP_FALLBACK_HOST", "127.0.0.1").strip() or "127.0.0.1",
        udp_port=_env_int("UDP_FALLBACK_PORT", 20777, minimum=1),
        mic_mode=mic_mode,
        ptt_binding=ptt_binding,
        radio_beep=_env_bool("RADIO_BEEP", True),
        radio_fx_enabled=_env_bool("RADIO_FX", True),
        playback_gain=_env_float("PLAYBACK_GAIN", 1.25, minimum=0.5, maximum=2.5),
        open_mic_echo_gate=_env_bool("OPEN_MIC_ECHO_GATE", True),
        echo_gate_tail_ms=_env_int("ECHO_GATE_TAIL_MS", 350, minimum=0),
        in_dev=in_dev,
        out_dev=out_dev,
        alert_interval_sec=_env_float("ALERT_POLL_INTERVAL_SEC", 4.0, minimum=3.0, maximum=5.0),
        alert_cooldown_sec=_env_float("ALERT_COOLDOWN_SEC", 60.0, minimum=15.0),
        auto_preflight_on_start=_env_bool("AUTO_PREFLIGHT_ON_START", True),
        auto_wheel_check_on_start=_env_bool("AUTO_WHEEL_CHECK_ON_START", True),
        auto_lap_callouts=_env_bool("AUTO_LAP_CALLOUTS", True),
        auto_learn_on_exit=_env_bool("AUTO_LEARN_ON_EXIT", True),
        auto_factory_on_exit=(
            False if getattr(sys, "frozen", False)
            else _env_bool("AUTO_FACTORY_ON_EXIT", False)
        ),
        memory_path=memory_path,
        track_pbs_path=project_dir / "track_pbs.json",
        queue_path=project_dir / "factory_queue.json",
        setups_dir=project_dir / "setups",
        logs_dir=project_dir / "logs",
        persona_path=project_dir / "persona.md",
        custom_radio_beep_path=project_dir / "assets" / "f1_radio_beep.wav",
        png_data_dir=png_data_dir,
        synced_env_keys=synced_keys,
    )
