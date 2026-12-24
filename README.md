# F1 25 AI Race Engineer — Elena Moretti (`v0.2.4 Early Beta`)

Real-time Formula 1 pit-wall race engineer for **EA Sports F1 25** with live two-way voice radio, 20-zone micro-sector corner coaching, and a composable 2-tier deterministic pit-wall strategy engine.

- **Zero FPS Impact:** `<2% CPU`, `0% GPU` (all speech recognition, reasoning, and voice synthesis run in the cloud via Google Gemini).
- **100% Read-Only & EA-Anticheat Safe:** Listens only to official F1 25 UDP telemetry packets on `127.0.0.1` — never reads game memory, hooks DirectX, or injects into the game process.
- **Deterministic Pit-Wall Engine:** 10 pure-Python models for tyre wear cliff projections, compound-aware thermals, fuel margin, ERS readiness, sub-second gap tracking, weather crossover horizons, damage health, overtake/defense windows (with target lap & passing corner), and pit strategy (VSC/SC pit-loss discount, undercut/overcut, final-lap box guard).

---

## Quick Start

### Option A — Easy Windows `.exe` (Recommended for Testers)
1. Download and unzip **`F1_25_Engineer_ELENA_v0.2.4_Windows.zip`** anywhere on your PC (e.g., `Desktop\Elena_PitWall\`).
2. Double-click **`Elena_PitWall.exe`**.
   > **Note (Windows SmartScreen):** Because this Early Beta `.exe` is unsigned, Windows Defender SmartScreen may show *"Windows protected your PC"*. Click **More info → Run anyway**.

### Option B — Run from Source (Python 3.11+)
1. Install **Python 3.11+** from [python.org/downloads](https://www.python.org/downloads/) — be sure to check **"Add python.exe to PATH"** during setup.
2. Clone or download this repository and double-click **`run_engineer.bat`** (automatically creates `.venv`, installs dependencies, and launches the Control Panel).

---

## First-Time Setup (2 Minutes)

1. **Get a Free Gemini API Key:**
   - Visit [Google AI Studio API Keys](https://aistudio.google.com/apikey) and create a key.
   - Paste it into the 3-step **Setup Wizard** on first launch (saved locally in `.env` right next to the app; never shared).
2. **Configure F1 25 In-Game Telemetry Settings:**
   Open F1 25 → **Settings → Telemetry Settings** and set:

   | Setting | Value |
   | :--- | :--- |
   | **UDP Telemetry** | `On` |
   | **Broadcast Mode** | `Off` |
   | **UDP IP Address** | `127.0.0.1` |
   | **UDP Port** | `20777` |
   | **UDP Send Rate** | `20Hz` |
   | **UDP Format** | `2025` |

---

## Quick Tips

- **Push-to-Talk (PTT) & Open Mic:** Bind any racing wheel button (native Windows `winmm.dll`) or keyboard key (`Right Ctrl` by default) in the Control Panel, or switch to **Open Mic (VAD)** with built-in speaker echo gating and instant PTT override.
- **Radio Indicator HUD:** A tiny, 0%-GPU click-through glowing dot on the right edge of your primary monitor lights up cyan/green when Elena speaks and red when you transmit — zero screen clutter.
- **Ask Naturally on Radio:** *"Tyre wear?"*, *"What's the fastest lap?"*, *"Was that corner good?"*, *"Check pit window / undercut"*, or *"Check my setup"*.
- **Optional Pits n' Giggles Mode:** Already using **Pits n' Giggles** on port `20777`? Switch Telemetry Mode in the Control Panel to **`Pits n' Giggles 20778`** and enable Pits n' Giggles MCP (`http://localhost:4770`) + UDP Forwarding to `127.0.0.1:20778` (or let Elena auto-fallback on conflict).
- **Build Your Own `.exe` Zip:** Developers running from source can double-click `build_exe.bat` to produce a clean `F1_25_Engineer_ELENA_v0.2.4_Windows.zip` using an isolated `.build_venv`.
