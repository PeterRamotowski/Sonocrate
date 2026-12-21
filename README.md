# Sonocrate

**Autopilot, local-first music classifier, deduplicator, instrument/vocal detector, and album curator.**

Point it at a messy folder of AI-generated music (Suno, Udio, Riffusion, Mureka), DAW bounces, or personal archives—get deduplicated masters, instrument/vocal/language tags, and cohesively sequenced EPs & LPs in `_Albums/`.

- **Autopilot by default:** One command (`sonocrate run --auto`) does everything safely; the Web UI is strictly optional.
- **100% non-destructive & reversible:** Originals are never deleted or renamed. Runners-up move to `_Quarantine/`, lossy copies to `_MP3_Archive/`, and albums use **relative symlinks + relative `.m3u8` playlists** (working identically inside Docker and on your host). Revert anytime with `sonocrate undo`.
- **Privacy-first & CPU-friendly:** Runs locally via `onnxruntime` (~24 MB of Essentia ONNX models: 400 genres, 56 moods, **40 instruments**, vocal/instrumental) + `faster-whisper` (int8 CPU) for vocal language detection. Optional OpenAI-compatible LLM (Ollama, OpenRouter, Kilo, etc.) for album concepts and track naming.

---

## Supported Sources (Pluggable Metadata Adapters)

Audio analysis is always the primary source of truth; platform metadata is automatically detected and normalized as an enrichment signal:

| Source | Adapter | What It Reads |
| :--- | :--- | :--- |
| **Suno** | `adapters/suno.py` | `.txt` sidecars (`Raw API Response` JSON, including numbered `Track.wav (2).txt`) & `.json` |
| **Udio** | `adapters/udio.py` | `.json` / `.udio.json` / `.txt` sidecars & embedded tags |
| **DAW / Bandcamp / Other AI tools** | `adapters/embedded.py` | Standard ID3, Vorbis, FLAC, and MP4 tags via `ffprobe` (Riffusion, Mureka, Ableton, FL Studio, etc.) |

Adding a new platform only requires implementing a single `MetadataAdapter` subclass in `src/sonocrate/adapters/`.

---

## Quick Start with Docker Compose

1. Copy `.env.example` to `.env` and set `MUSIC_DIR` (and `PUID`/`PGID` on Linux):
   ```bash
   cp .env.example .env
   ```

2. **One-shot autopilot** (scan → analyze → dedup → classify → curate → export):
   ```bash
   docker compose run --rm sonocrate run --auto
   ```

3. **Optional Web UI** (browse catalog, audition clusters, or trigger runs at `http://localhost:8080`):
   ```bash
   docker compose up -d
   ```

4. **Optional 100% offline LLM naming** (with Ollama):
   ```bash
   docker compose --profile local-llm up -d
   ```

5. **Undo the last export anytime:**
   ```bash
   docker compose run --rm sonocrate undo
   ```

---

## Local Development (Without Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
sonocrate models          # Download ~24 MB Essentia ONNX models
sonocrate scan /path/to/music --data ./data
sonocrate run /path/to/music --data ./data --preset ai-music
```

---

## Project Layout

```text
sonocrate/
├── Dockerfile                # Slim CPU-first image (Python 3.12 + ffmpeg + onnxruntime)
├── Dockerfile.gpu            # Optional CUDA image (audiobox-aesthetics, CLAP)
├── docker-compose.yml        # Autopilot + optional Web UI + optional Ollama profile
├── pyproject.toml            # Package metadata & `sonocrate` CLI entrypoint
└── src/sonocrate/
    ├── config.py             # Settings & presets (ai-music | archive | conservative)
    ├── db.py                 # Source-agnostic SQLite catalog schema
    ├── models.py             # Auto-downloader for Essentia ONNX models (incl. instruments)
    ├── adapters/             # Pluggable Suno, Udio, and Embedded Tag adapters
    ├── pipeline/             # scan -> analyze -> cluster -> classify -> curate -> exporter
    ├── cli.py                # Typer CLI (`run`, `scan`, `models`, `export`, `undo`, `serve`)
    └── web/app.py            # Optional FastAPI Web UI & audio streaming API
```
