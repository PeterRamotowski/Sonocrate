"""Stage 4: Genre, instrument, vocal-status, energy, and sung-language classification.

Uses local Essentia ONNX predictions (genres, moods, instruments,
voice/instrumental) + local `faster-whisper` (int8 CPU) for sung-language detection.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from sonocrate.adapters.base import has_real_sung_lyrics
from sonocrate.config import Settings
from sonocrate.models import WHISPER_REVISION, ensure_whisper
from sonocrate.pipeline.cache import cache, lookup, save

TECH_SUFFIX_RE = re.compile(
    r"(\s*\((?:vocal|raw|remix|instrumental|master|v\d+(?:\.\d+)?|\d+)\)|\s*[-_]\s*[0-9a-f]{6,8})+$",
    re.IGNORECASE,
)


def _clean_release_title(raw_title: str | None, stem: str) -> str:
    base = (raw_title or stem).replace("_", " ").strip()
    base = TECH_SUFFIX_RE.sub("", base).strip()
    return base or stem


def _parse_discogs_genre(top_genres_json: str | None) -> tuple[str, str]:
    """Map Essentia 'Genre---Subgenre' top prediction to (primary_genre, subgenre)."""
    if not top_genres_json:
        return "Unclassified", "General"
    items = json.loads(top_genres_json)
    if not items:
        return "Unclassified", "General"
    label = str(items[0][0])
    if "---" in label:
        primary, sub = label.split("---", 1)
        return primary.strip(), sub.strip()
    return label.strip(), "General"


def _estimate_energy(bpm: float | None, rms_db: float | None, brightness_hz: float | None) -> int:
    """Estimate 1..10 musical energy level from BPM, loudness, and spectral brightness."""
    b_score = min(max(((bpm or 100.0) - 60.0) / 100.0, 0.0), 1.0)
    r_score = min(max(((rms_db if rms_db is not None else -18.0) + 28.0) / 20.0, 0.0), 1.0)
    s_score = min(max(((brightness_hz or 1800.0) - 700.0) / 2800.0, 0.0), 1.0)
    val = 1.0 + 9.0 * (0.45 * b_score + 0.35 * r_score + 0.20 * s_score)
    return max(1, min(10, round(val)))


def _detect_language_whisper(audio_path: Path, model: Any) -> tuple[str | None, str | None]:
    """Run local faster-whisper on a middle 60s excerpt to detect sung language & lyric hook."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        "15",
        "-i",
        str(audio_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-t",
        "60",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=30, check=True)
    y = np.frombuffer(proc.stdout, dtype=np.float32)
    if y.size < 16000 * 8:
        cmd2 = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-t",
            "60",
            "-f",
            "f32le",
            "pipe:1",
        ]
        y = np.frombuffer(
            subprocess.run(cmd2, capture_output=True, timeout=30, check=True).stdout,
            dtype=np.float32,
        )
    if y.size < 16000 * 2:
        return None, None
    segments, info = model.transcribe(y, beam_size=1, vad_filter=True)
    lang = info.language if info and getattr(info, "language_probability", 0.0) >= 0.45 else None
    hook = None
    for seg in segments:
        txt = seg.text.strip()
        if len(txt) >= 12:
            hook = txt[:120]
            break
    return lang, hook


def run_classify(conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
    """Classify all surviving winner tracks (genre, subgenre, instruments, vocals, language)."""
    conn.execute("DELETE FROM classifications")
    rows = conn.execute(
        """
        SELECT t.id,t.digest,o.changes, t.rel_path, t.stem, t.source_title, t.source_lyrics, t.source_instrumental,
               f.bpm, f.rms_db, f.brightness_hz, f.voice_prob_mean, f.voice_prob_p90,
               f.top_genres_json, f.top_moods_json, f.top_instruments_json
        FROM tracks t
        JOIN audio_features f ON f.track_id = t.id
        JOIN similarity_clusters s ON s.track_id = t.id
        LEFT JOIN corrections o ON o.track_id=t.id AND o.digest=t.digest
        WHERE s.status = 'winner'
        ORDER BY t.id
        """
    ).fetchall()

    thresh = settings.thresholds
    root = settings.library_dir.resolve()
    whisper_model = None
    vocal_count = 0
    inst_count = 0

    unknown = cached = 0
    try:
        backend = version("faster-whisper")
    except PackageNotFoundError:
        backend = "unavailable"
    failures = {}
    unavailable = None
    for r in rows:
        primary_genre, subgenre = _parse_discogs_genre(r["top_genres_json"])
        changes = json.loads(r["changes"] or "{}")
        primary_genre = changes.get("genre", primary_genre)
        v_mean = r["voice_prob_mean"] or 0.0
        v_p90 = r["voice_prob_p90"] or 0.0
        real_lyrics = has_real_sung_lyrics(r["source_lyrics"])

        if real_lyrics or v_mean >= thresh.vocal_mean_threshold:
            vocal_status = "vocal"

        elif v_p90 >= thresh.vocal_p90_threshold:
            vocal_status = "backing_chops"

        else:
            vocal_status = "instrumental"

        vocal_status = changes.get("voice", vocal_status)
        vocal_count += int(vocal_status == "vocal")
        inst_count += int(vocal_status != "vocal")
        vocal_lang = changes.get("language") if vocal_status == "vocal" else None
        lyric_hook = None
        if vocal_status == "vocal" and not vocal_lang:
            key = f"whisper-{WHISPER_REVISION}-{settings.device}-v2:{backend}:" + r["digest"]
            with cache(settings) as db:
                raw = lookup(db, key)
                if raw:
                    vocal_lang, lyric_hook = json.loads(raw)
                    cached += 1
                elif unavailable:
                    failures[r["rel_path"]] = unavailable
                else:
                    try:
                        if whisper_model is None:
                            from faster_whisper import WhisperModel

                            whisper_model = WhisperModel(
                                str(ensure_whisper(settings.models_dir, offline=settings.offline)),
                                device=settings.device,
                                compute_type="float16" if settings.device == "cuda" else "int8",
                                local_files_only=True,
                            )
                        vocal_lang, lyric_hook = _detect_language_whisper(
                            root / r["rel_path"], whisper_model
                        )
                        save(db, key, json.dumps([vocal_lang, lyric_hook]))
                    except Exception as exc:  # noqa: BLE001 - report backend failures separately from unknown language
                        failures[r["rel_path"]] = str(exc)
                        if whisper_model is None:
                            unavailable = str(exc)
                if not vocal_lang and r["rel_path"] not in failures:
                    unknown += 1

        moods = [m[0] for m in json.loads(r["top_moods_json"] or "[]")[:5]]
        instruments = [i[0] for i in json.loads(r["top_instruments_json"] or "[]") if i[1] >= 0.12][
            :6
        ]
        energy = _estimate_energy(r["bpm"], r["rms_db"], r["brightness_hz"])
        release_title = changes.get("title") or _clean_release_title(r["source_title"], r["stem"])
        instruments = changes.get("instruments", instruments)
        moods = changes.get("moods", moods)

        conn.execute(
            """
            INSERT OR REPLACE INTO classifications (
                track_id, primary_genre, subgenre, vocal_status, vocal_language,
                lyric_hook, energy_level, vibe_tags_json, instruments_summary_json, release_title
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                r["id"],
                primary_genre,
                subgenre,
                vocal_status,
                vocal_lang,
                lyric_hook,
                energy,
                json.dumps(moods),
                json.dumps(instruments),
                release_title,
            ),
        )

    conn.commit()
    return {
        "classified": len(rows),
        "vocal": vocal_count,
        "instrumental": inst_count,
        "unknown_language": unknown,
        "language_cached": cached,
        "failures": failures,
        "errors": len(failures),
        "unavailable": unavailable,
    }
