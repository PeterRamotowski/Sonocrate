"""Stage 1: Read-only audio inventory & source-agnostic metadata scan."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from sonocrate.adapters import extract_metadata
from sonocrate.config import Settings

AUDIO_EXTS = {".wav", ".flac", ".aiff", ".mp3", ".m4a", ".ogg", ".opus", ".mp4"}


def _ffprobe(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration,bit_rate:format_tags:stream=codec_name,sample_rate,channels",
        "-select_streams", "a:0",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ffprobe exit {proc.returncode}")
    return json.loads(proc.stdout)


def run_scan(conn: sqlite3.Connection, settings: Settings) -> dict[str, int]:
    """Scan settings.library_dir and upsert all audio tracks + normalized adapter metadata."""
    root = settings.library_dir.resolve()
    skip = set(settings.skip_dirs)
    scanned = 0
    errors = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTS:
            continue
        rel = path.relative_to(root)
        if any(part in skip for part in rel.parts):
            continue

        stat = path.stat()
        probe_error = None
        duration = sample_rate = channels = bit_rate = codec = None
        tags: dict[str, str] = {}

        try:
            info = _ffprobe(path)
            fmt = info.get("format") or {}
            streams = info.get("streams") or [{}]
            s0 = streams[0] if streams else {}
            duration = float(fmt["duration"]) if fmt.get("duration") else None
            bit_rate = int(fmt["bit_rate"]) if fmt.get("bit_rate") else None
            sample_rate = int(s0["sample_rate"]) if s0.get("sample_rate") else None
            channels = int(s0["channels"]) if s0.get("channels") else None
            codec = s0.get("codec_name")
            tags = fmt.get("tags") or {}
        except Exception as exc:
            probe_error = str(exc)
            errors += 1

        meta = extract_metadata(path, root, tags)
        folder = str(rel.parent) if str(rel.parent) != "." else ""

        conn.execute(
            """
            INSERT INTO tracks (
                rel_path, folder, filename, stem, ext, file_size, mtime,
                duration_sec, sample_rate, channels, bit_rate, codec_name,
                source_platform, source_id, source_title, source_artist, source_model,
                source_tags, source_lyrics, source_instrumental, source_is_remix,
                sidecar_rel_path, raw_metadata_json, probe_error
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?
            )
            ON CONFLICT(rel_path) DO UPDATE SET
                file_size=excluded.file_size,
                mtime=excluded.mtime,
                duration_sec=excluded.duration_sec,
                source_platform=excluded.source_platform,
                source_tags=excluded.source_tags,
                source_lyrics=excluded.source_lyrics,
                probe_error=excluded.probe_error
            """,
            (
                str(rel), folder, path.name, path.stem, path.suffix.lower(),
                stat.st_size, stat.st_mtime,
                duration, sample_rate, channels, bit_rate, codec,
                meta.platform, meta.source_id, meta.title, meta.artist, meta.model,
                meta.tags, meta.lyrics,
                int(meta.make_instrumental) if meta.make_instrumental is not None else None,
                int(meta.is_remix) if meta.is_remix is not None else None,
                meta.sidecar_rel_path,
                json.dumps(meta.raw, ensure_ascii=False) if meta.raw else None,
                probe_error,
            ),
        )
        scanned += 1

    conn.commit()
    return {"scanned": scanned, "errors": errors}
