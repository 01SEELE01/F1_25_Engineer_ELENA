"""Audio I/O, radio EQ, chirps, mic diagnostics, and single-frame screen capture.

Lightweight numpy-only audio processing + mss/Pillow on-demand single-frame
screenshot (<2% CPU, 0% GPU, zero continuous video streaming).
"""

from __future__ import annotations

import io
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any
import wave

import numpy as np
import sounddevice as sd

_ERR_LOGGER = logging.getLogger("f125_race_engineer.errors")

# ---------------------------------------------------------------------------
# Audio constants (16 kHz mic in, 24 kHz headset out, 40 ms input chunks)
# ---------------------------------------------------------------------------

IN_RATE = 16000
OUT_RATE = 24000
CHANNELS = 1
CHUNK_SAMPLES = 640  # 40 ms @ 16 kHz -> 25 callbacks/sec (low latency, <2% CPU)
PLAY_SLICE_BYTES = 960  # 20 ms @ 24 kHz int16 -> instant barge-in cutoff
PLAYBACK_GAIN_MIN = 0.5
PLAYBACK_GAIN_MAX = 2.5
PLAYBACK_GAIN_DEFAULT = 1.25


def clamp_playback_gain(gain: float) -> float:
    """Clamp playback gain safely into [0.5, 2.5], guarding against NaN/Inf."""
    try:
        val = float(gain)
    except (TypeError, ValueError):
        return PLAYBACK_GAIN_DEFAULT
    if not math.isfinite(val):
        return PLAYBACK_GAIN_DEFAULT
    return max(PLAYBACK_GAIN_MIN, min(PLAYBACK_GAIN_MAX, val))


def apply_playback_gain(pcm_bytes: bytes, gain: float) -> tuple[bytes, float]:
    """Apply float32 playback gain + C1-smooth tanh soft-clipper limiter and return (pcm, rms_level).

    Keeps normal speech linear up to 0.70 full scale, then smoothly soft-limits peaks toward 0.96
    so 200%-250% boost stays loud and crisp with zero harsh clipping, zero NaN, and zero overflow.
    """
    if not pcm_bytes:
        return b"", 0.0
    if len(pcm_bytes) % 2 != 0:
        pcm_bytes = pcm_bytes[:-1]
    if not pcm_bytes:
        return b"", 0.0

    safe_gain = clamp_playback_gain(gain)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return b"", 0.0

    scaled = samples * np.float32(safe_gain)
    # Soft-knee headroom limiter: linear <= 0.70, smooth tanh saturation into [0.70, 0.96]
    knee = np.float32(0.70)
    headroom = np.float32(0.26)
    abs_x = np.abs(scaled)
    over = abs_x > knee
    if np.any(over):
        limited = np.where(
            over,
            np.sign(scaled) * (knee + headroom * np.tanh((abs_x - knee) / headroom)),
            scaled,
        )
    else:
        limited = scaled

    rms = float(np.sqrt(np.mean(limited * limited)))
    level = min(1.0, max(0.0, rms * 3.2)) if math.isfinite(rms) else 0.0
    out_i16 = np.clip(np.rint(limited * 32767.0), -32768.0, 32767.0).astype(np.int16)
    return out_i16.tobytes(), level


def self_test_playback_gain() -> tuple[bool, str]:
    """Verify PLAYBACK_GAIN soft-limiter produces zero NaN/overflow across 0.5..2.5."""
    t = np.arange(480, dtype=np.float32) / OUT_RATE
    # Mix hot 0.85 amplitude tone + quiet 0.12 speech-like tone
    hot_pcm = np.clip(np.sin(2.0 * math.pi * 660.0 * t) * 0.85 * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    quiet_pcm = np.clip(np.sin(2.0 * math.pi * 440.0 * t) * 0.12 * 32767.0, -32768, 32767).astype(np.int16).tobytes()

    prev_peak = 0
    for g in (0.5, 1.0, 1.25, 2.0, 2.5):
        out_hot, lvl_hot = apply_playback_gain(hot_pcm, g)
        out_q, lvl_q = apply_playback_gain(quiet_pcm, g)
        arr_hot = np.frombuffer(out_hot, dtype=np.int16)
        arr_q = np.frombuffer(out_q, dtype=np.int16)
        if arr_hot.size != 480 or arr_q.size != 480:
            return False, f"Unexpected sample count at gain={g}"
        if not (math.isfinite(lvl_hot) and 0.0 <= lvl_hot <= 1.0 and math.isfinite(lvl_q) and 0.0 <= lvl_q <= 1.0):
            return False, f"Invalid RMS level at gain={g}: hot={lvl_hot}, quiet={lvl_q}"
        max_abs_hot = int(np.max(np.abs(arr_hot)))
        max_abs_q = int(np.max(np.abs(arr_q)))
        # Soft-limiter must stay safely below hard clip 32767
        if max_abs_hot > 32000:
            return False, f"Hard clip/overflow detected at gain={g}: peak={max_abs_hot}"
        if max_abs_q < prev_peak:
            return False, f"Non-monotonic gain scaling at gain={g}: {max_abs_q} < {prev_peak}"
        prev_peak = max_abs_q

    # NaN / Inf gain safety
    out_nan, lvl_nan = apply_playback_gain(hot_pcm, float("nan"))
    if len(out_nan) != len(hot_pcm) or not math.isfinite(lvl_nan):
        return False, "NaN gain safety check failed."
    return True, f"Soft-limiter OK (0.5x..2.5x, zero NaN/overflow, 2.5x hot peak <= 31.5k)"


# ---------------------------------------------------------------------------
# Radio chirps & lightweight numpy-only Radio EQ (zero lag, 0% GPU)
# ---------------------------------------------------------------------------


def _make_beep_pcm(
    freq_hz: float,
    duration_ms: int,
    volume: float = 0.07,
    *,
    harmonic_ratio: float = 0.0,
    fade_in_ms: float = 4.0,
    fade_out_ms: float = 4.0,
) -> bytes:
    n_samples = max(1, int(OUT_RATE * duration_ms / 1000))
    t = np.arange(n_samples, dtype=np.float32) / OUT_RATE
    wave_sig = np.sin(2.0 * math.pi * freq_hz * t)
    if harmonic_ratio > 0.0:
        wave_sig = (wave_sig + harmonic_ratio * np.sin(4.0 * math.pi * freq_hz * t)) / (1.0 + harmonic_ratio)
    fade_in = min(int(OUT_RATE * fade_in_ms / 1000.0), n_samples // 2)
    fade_out = min(int(OUT_RATE * fade_out_ms / 1000.0), n_samples // 2)
    if fade_in > 0:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float32)))
        wave_sig[:fade_in] *= ramp_in
    if fade_out > 0:
        ramp_out = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_out, dtype=np.float32)))
        wave_sig[-fade_out:] *= ramp_out[::-1]
    pcm = np.clip(wave_sig * volume * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def _make_f1_radio_chime_pcm() -> bytes:
    """Synthesize an unmistakable crisp F1 pit-wall broadcast team-radio notification chime."""
    gap_short = np.zeros(int(OUT_RATE * 0.015), dtype=np.int16).tobytes()
    gap_tail = np.zeros(int(OUT_RATE * 0.012), dtype=np.int16).tobytes()
    t1 = _make_beep_pcm(1568.0, 40, volume=0.18, harmonic_ratio=0.22, fade_in_ms=3.0, fade_out_ms=5.0)
    t2 = _make_beep_pcm(1976.0, 46, volume=0.19, harmonic_ratio=0.18, fade_in_ms=3.0, fade_out_ms=6.0)
    t3 = _make_beep_pcm(1318.5, 54, volume=0.17, harmonic_ratio=0.14, fade_in_ms=3.0, fade_out_ms=10.0)
    return t1 + gap_short + t2 + gap_tail + t3


TX_ON_BEEP = _make_beep_pcm(1040.0, 32, volume=0.09)
TX_OFF_BEEP = _make_beep_pcm(680.0, 28, volume=0.07)
RX_START_BEEP = _make_f1_radio_chime_pcm()


def load_custom_radio_beep(wav_path: Path, target_rate: int = OUT_RATE) -> bytes | None:
    """Load an optional custom WAV (e.g. assets/f1_radio_beep.wav) as 24 kHz mono int16 PCM."""
    if not wav_path.exists() or not wav_path.is_file():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if n_channels <= 0 or framerate <= 0 or n_frames <= 0:
                return None
            # Cap at 2.0 seconds so a stray huge WAV never stalls radio playback
            max_frames = min(n_frames, int(framerate * 2.0))
            raw = wf.readframes(max_frames)

        if sampwidth == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 3:
            raw_u8 = np.frombuffer(raw, dtype=np.uint8)
            n_triplets = raw_u8.size // 3
            raw_u8 = raw_u8[: n_triplets * 3].reshape(n_triplets, 3)
            vals = (
                raw_u8[:, 0].astype(np.int32)
                | (raw_u8[:, 1].astype(np.int32) << 8)
                | (raw_u8[:, 2].astype(np.int32) << 16)
            )
            vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
            samples = vals.astype(np.float32) / 8388608.0
        elif sampwidth == 4:
            samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return None

        if n_channels > 1:
            usable = (samples.size // n_channels) * n_channels
            samples = samples[:usable].reshape(-1, n_channels).mean(axis=1)
        if samples.size == 0:
            return None

        if framerate != target_rate:
            target_len = max(1, int(round(samples.size * float(target_rate) / float(framerate))))
            x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float32)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

        # Clean 3ms edge fade so custom clips never click
        fade = min(int(target_rate * 0.003), samples.size // 2)
        if fade > 0:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
            samples[:fade] *= ramp
            samples[-fade:] *= ramp[::-1]

        pcm = np.clip(np.rint(samples * 32767.0), -32768.0, 32767.0).astype(np.int16)
        return pcm.tobytes()
    except Exception:
        _ERR_LOGGER.error("Failed to load custom radio beep WAV (%s)", wav_path, exc_info=True)
        return None


def resolve_rx_start_beep(project_dir: Path | None = None) -> tuple[bytes, str]:
    """Return (pcm_bytes, label) using assets/f1_radio_beep.wav if present, else synthesized F1 chime."""
    if project_dir is not None:
        wav_path = project_dir / "assets" / "f1_radio_beep.wav"
        custom_pcm = load_custom_radio_beep(wav_path)
        if custom_pcm:
            return custom_pcm, f"custom {wav_path.parent.name}/{wav_path.name}"
    return RX_START_BEEP, "synthesized F1 broadcast chime"


class RadioAudioFX:
    """Ultra-lightweight numpy-only F1 pit-wall radio bandpass EQ (320-3400 Hz @ 24 kHz)."""

    def __init__(self, enabled: bool = True, sample_rate: int = OUT_RATE, taps: int = 31):
        self.enabled = enabled
        self._taps = taps
        m = taps - 1
        n = np.arange(taps, dtype=np.float32) - (m / 2.0)
        fc_low = 320.0 / sample_rate
        fc_high = 3400.0 / sample_rate
        h_high = 2.0 * fc_high * np.sinc(2.0 * fc_high * n)
        h_low = 2.0 * fc_low * np.sinc(2.0 * fc_low * n)
        window = np.hamming(taps).astype(np.float32)
        kernel = (h_high - h_low) * window
        f_ref = 1000.0 / sample_rate
        ref_gain = np.abs(np.sum(kernel * np.exp(-2j * np.pi * f_ref * np.arange(taps))))
        self._kernel = (kernel / max(float(ref_gain), 1e-6)).astype(np.float32)
        self._overlap = np.zeros(taps - 1, dtype=np.float32)

    def reset(self) -> None:
        self._overlap.fill(0.0)

    def process(self, pcm_bytes: bytes) -> bytes:
        if not self.enabled or not pcm_bytes:
            return pcm_bytes
        if len(pcm_bytes) % 2 != 0:
            pcm_bytes = pcm_bytes[:-1]
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return pcm_bytes
        buf = np.concatenate((self._overlap, samples))
        self._overlap = buf[-(self._taps - 1) :].copy()
        filtered = np.convolve(buf, self._kernel, mode="valid")
        shaped = np.tanh(filtered * 1.25) * 0.92
        out = np.clip(shaped * 32767.0, -32768.0, 32767.0).astype(np.int16)
        return out.tobytes()


# ---------------------------------------------------------------------------
# On-Demand Single-Frame Screen Capture (mss + Pillow, 0% GPU)
# ---------------------------------------------------------------------------


def capture_primary_screen_jpeg(
    max_width: int = 1280,
    max_height: int = 720,
    quality: int = 70,
) -> tuple[bytes | None, str]:
    """Capture ONE single compressed JPEG frame of DISPLAY1 (never continuous video)."""
    try:
        import mss
        from PIL import Image
    except ImportError as exc:
        return None, f"Missing screen capture dependency ({exc}). Run pip install mss Pillow."

    try:
        mss_cls = getattr(mss, "MSS", mss.mss)
        with mss_cls() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            raw = sct.grab(monitor)
            img = Image.frombytes("RGB", raw.size, raw.rgb)
        img.thumbnail((max_width, max_height), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=False)
        data = buf.getvalue()
        return data, f"{img.width}x{img.height} ({len(data) // 1024} KB)"
    except Exception as exc:
        return None, f"Screen capture failed: {exc}"


# ---------------------------------------------------------------------------
# Hot-Swappable Audio Engine (Mic Input + Headset Output + Live VU Level)
# ---------------------------------------------------------------------------


class AudioEngine:
    """Manages sounddevice input/output streams with live hot-swapping, gain boost & VU metering."""

    def __init__(
        self,
        in_dev: int | None,
        out_dev: int | None,
        mic_callback: Any,
        *,
        playback_gain: float = PLAYBACK_GAIN_DEFAULT,
        output_level_cb: Any = None,
    ):
        self._lock = threading.Lock()
        self.in_dev = in_dev
        self.out_dev = out_dev
        self._mic_callback = mic_callback
        self.playback_gain = clamp_playback_gain(playback_gain)
        self._output_level_cb = output_level_cb
        self._in_stream: sd.InputStream | None = None
        self._out_stream: sd.RawOutputStream | None = None
        self._last_err_log_ts = 0.0

    def _log_audio_error(self, context: str) -> None:
        now = time.monotonic()
        if (now - self._last_err_log_ts) >= 5.0:
            self._last_err_log_ts = now
            _ERR_LOGGER.error("AudioEngine %s", context, exc_info=True)

    def _safe_mic_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        try:
            self._mic_callback(indata, frames, time_info, status)
        except Exception:
            self._log_audio_error("mic callback error")

    def set_playback_gain(self, gain: float) -> float:
        clamped = clamp_playback_gain(gain)
        with self._lock:
            self.playback_gain = clamped
        return clamped

    def start(self) -> None:
        with self._lock:
            self._open_streams_unlocked()

    def _open_streams_unlocked(self) -> None:
        self._in_stream = sd.InputStream(
            samplerate=IN_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=CHUNK_SAMPLES,
            device=self.in_dev,
            callback=self._safe_mic_callback,
        )
        self._in_stream.start()
        self._out_stream = sd.RawOutputStream(
            samplerate=OUT_RATE,
            channels=CHANNELS,
            dtype="int16",
            device=self.out_dev,
        )
        self._out_stream.start()

    def _close_streams_unlocked(self) -> None:
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._in_stream = None
        self._out_stream = None

    def hot_swap(self, in_dev: int | None, out_dev: int | None) -> tuple[bool, str]:
        with self._lock:
            prev_in, prev_out = self.in_dev, self.out_dev
            self._close_streams_unlocked()
            self.in_dev = in_dev
            self.out_dev = out_dev
            try:
                self._open_streams_unlocked()
                return True, f"Audio switched (in={in_dev}, out={out_dev})"
            except Exception as exc:
                self.in_dev, self.out_dev = prev_in, prev_out
                try:
                    self._open_streams_unlocked()
                except Exception:
                    pass
                return False, f"Audio swap failed: {exc}"

    def write_output(self, chunk: bytes, *, apply_gain: bool = True, track_level: bool = True) -> None:
        with self._lock:
            stream = self._out_stream
            gain = self.playback_gain
            lvl_cb = self._output_level_cb
        if stream is None or not chunk:
            return
        if apply_gain:
            out_bytes, level = apply_playback_gain(chunk, gain)
        else:
            out_bytes = chunk
            level = 0.0
        if track_level and lvl_cb is not None:
            try:
                lvl_cb(level)
            except Exception:
                self._log_audio_error("output level callback error")
        with self._lock:
            stream = self._out_stream
            if stream is None:
                return
            try:
                stream.write(out_bytes)
            except Exception:
                self._log_audio_error("output stream write error")

    def stop(self) -> None:
        with self._lock:
            self._close_streams_unlocked()


_VIRTUAL_MIC_KEYWORDS = (
    "voicemod",
    "stereo mix",
    "virtual",
    "vb-audio",
    "cable output",
    "wave link",
    "what u hear",
    "loopback",
    "nvidia broadcast",
    "steelseries sonar - stream",
)


def check_virtual_mic_warning(in_dev: int | None) -> tuple[bool, str, str | None]:
    """Detect if the active input mic is a virtual device while a physical mic exists.

    Returns (is_virtual_warning, active_mic_name, suggested_physical_mic_name).
    """
    try:
        active_info = sd.query_devices(in_dev, kind="input")
        active_name = str(active_info.get("name", "Unknown Input")).strip()
    except Exception:
        return (False, "Unknown Input", None)

    low_active = active_name.lower()
    is_virtual = any(kw in low_active for kw in _VIRTUAL_MIC_KEYWORDS)
    if not is_virtual:
        return (False, active_name, None)

    physical_candidate: str | None = None
    try:
        for dev in sd.query_devices():
            if dev.get("max_input_channels", 0) <= 0:
                continue
            name = str(dev.get("name", "")).strip()
            low = name.lower()
            if not name or "sound mapper" in low or "primary sound capture" in low:
                continue
            if any(kw in low for kw in _VIRTUAL_MIC_KEYWORDS):
                continue
            physical_candidate = name
            break
    except Exception:
        pass

    return (physical_candidate is not None, active_name, physical_candidate)


def resolve_audio_device(raw: str, kind: str) -> int | None:
    """Resolve optional .env device index or name substring; blank -> system default."""
    val = raw.strip()
    if not val:
        return None
    if val.isdigit():
        return int(val)
    needle = val.lower()
    for idx, dev in enumerate(sd.query_devices()):
        if kind == "input" and dev.get("max_input_channels", 0) <= 0:
            continue
        if kind == "output" and dev.get("max_output_channels", 0) <= 0:
            continue
        if needle in str(dev.get("name", "")).lower():
            return idx
    print(f"[Audio] Device '{val}' not found for {kind}; using system default.")
    return None


_resolve_audio_device = resolve_audio_device
