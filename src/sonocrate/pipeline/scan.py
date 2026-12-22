"""Stage 1: Read-only audio inventory & source-agnostic metadata scan."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import uuid
from pathlib import Path
from typing import Any

from sonocrate.adapters import extract_metadata
from sonocrate.adapters.base import SourceMetadata
from sonocrate.adapters.embedded import EmbeddedTagAdapter
from sonocrate.adapters.suno import SunoAdapter
from sonocrate.adapters.udio import UdioAdapter
from sonocrate.catalog import Conflict, guarded, invalidate, verify
from sonocrate.config import Settings

AUDIO_EXTS = {".wav", ".flac", ".aiff", ".mp3", ".m4a", ".ogg", ".opus", ".mp4"}


def _ffprobe(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,bit_rate:format_tags:stream=codec_name,sample_rate,channels",
        "-select_streams",
        "a:0",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ffprobe exit {proc.returncode}")
    return json.loads(proc.stdout)


PROBE_VERSION = "ffprobe-1"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sidecar_candidates(path: Path) -> set[Path]:
    return set(SunoAdapter().candidates(path) + UdioAdapter().candidates(path))


def sidecars(path: Path) -> str:
    candidates = sidecar_candidates(path)
    return json.dumps(
        {p.name: digest(p) for p in sorted(candidates) if not p.is_symlink() and p.is_file()},
        sort_keys=True,
    )


def inventory(settings):
    root = settings.library_dir.resolve(strict=True)
    skip = set(settings.skip_dirs) | {"_Albums", "_Quarantine", "_MP3_Archive"}

    def fail(error):
        raise error

    for folder, dirs, names in os.walk(root, onerror=fail):
        dirs[:] = sorted(set(dirs) - skip)
        for name in sorted(names):
            path = Path(folder) / name
            if path.suffix.lower() in AUDIO_EXTS and not path.is_symlink() and path.is_file():
                yield path, str(path.relative_to(root))


def check_snapshot(conn, settings):
    expected = {
        r["rel_path"]: r
        for r in conn.execute("SELECT rel_path,digest,sidecar_digest FROM tracks WHERE available")
    }
    for path, rel in inventory(settings):
        row = expected.pop(rel, None)
        if not row or not matches(path, row["digest"], row["sidecar_digest"]):
            raise Conflict(f"Library changed at {rel}. Run again.")
    if expected:
        raise Conflict(f"Missing {next(iter(expected))}. Run again.")


def matches(path, audio, metadata):
    return (
        path.is_file()
        and path.resolve() == path
        and digest(path) == audio
        and sidecars(path) == metadata
    )


def run_scan(conn, settings):
    with guarded(conn, settings):
        return scan_locked(conn, settings)


def scan_locked(conn: sqlite3.Connection, settings: Settings) -> dict:
    verify(conn, settings)
    root = settings.library_dir.resolve()
    scan_id = uuid.uuid4().hex
    scanned = cached = 0
    failures = {}
    warnings = {}
    with conn:
        invalidate(conn)
        for path, rel in inventory(settings):
            stat = path.stat()
            audio = digest(path)
            metadata = sidecars(path)
            old = conn.execute("SELECT * FROM tracks WHERE rel_path=?", (rel,)).fetchone()
            if old and old["digest"] != audio:
                conn.execute("DELETE FROM audio_features WHERE track_id=?", (old["id"],))
                conn.execute("DELETE FROM decisions WHERE track_id=?", (old["id"],))
            info = None
            meta = SourceMetadata()
            duration = bit_rate = sample_rate = channels = codec = None
            try:
                if (
                    old
                    and old["digest"] == audio
                    and old["probe_version"] == PROBE_VERSION
                    and old["probe_json"]
                ):
                    info = json.loads(old["probe_json"])
                    cached += 1
                else:
                    info = _ffprobe(path)
                fmt = info.get("format") or {}
                stream = info["streams"][0]
                duration = float(fmt["duration"])
                bit_rate = int(fmt["bit_rate"]) if fmt.get("bit_rate") else None
                sample_rate = int(stream["sample_rate"])
                channels = int(stream["channels"])
                codec = stream["codec_name"]
                tags = fmt.get("tags") or {}
                try:
                    meta = extract_metadata(path, root, tags)
                except (ValueError, TypeError, LookupError, AttributeError) as exc:
                    warnings[rel] = f"Using embedded tags after sidecar error: {exc}"
                    meta = EmbeddedTagAdapter().extract(
                        path, root, {k.lower(): str(v) for k, v in tags.items()}
                    )
            except (
                ValueError,
                TypeError,
                LookupError,
                AttributeError,
                OSError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as exc:
                failures[rel] = f"{type(exc).__name__}: {exc}"
                info = None
            if path.stat().st_mtime_ns != stat.st_mtime_ns or sidecars(path) != metadata:
                raise Conflict(f"Changed during scan: {rel}")
            fields = {
                "rel_path": rel,
                "current_path": rel,
                "available": 1,
                "scan_id": scan_id,
                "folder": os.path.dirname(rel),
                "filename": path.name,
                "stem": path.stem,
                "ext": path.suffix.lower(),
                "file_size": stat.st_size,
                "mtime": stat.st_mtime,
                "mtime_ns": stat.st_mtime_ns,
                "digest": audio,
                "sidecar_digest": metadata,
                "probe_json": json.dumps(info) if info else None,
                "probe_version": PROBE_VERSION,
                "duration_sec": duration,
                "sample_rate": sample_rate,
                "channels": channels,
                "bit_rate": bit_rate,
                "codec_name": codec,
                "source_platform": meta.platform,
                "source_id": meta.source_id,
                "source_title": meta.title,
                "source_artist": meta.artist,
                "source_model": meta.model,
                "source_tags": meta.tags,
                "source_lyrics": meta.lyrics,
                "source_instrumental": meta.make_instrumental,
                "source_is_remix": meta.is_remix,
                "sidecar_rel_path": meta.sidecar_rel_path,
                "raw_metadata_json": json.dumps(meta.raw),
                "probe_error": failures.get(rel),
            }
            columns = ",".join(fields)
            values = ",".join(":" + k for k in fields)
            updates = ",".join(f"{k}=excluded.{k}" for k in fields)
            conn.execute(
                f"INSERT INTO tracks ({columns}) VALUES ({values}) ON CONFLICT(rel_path) DO UPDATE SET {updates}",
                fields,
            )
            scanned += 1
        conn.execute(
            "UPDATE tracks SET available=0,current_path=NULL WHERE scan_id IS NOT ? AND available",
            (scan_id,),
        )
        archived = 0
        missing = 0
        for row in conn.execute("SELECT current_path,digest FROM tracks WHERE NOT available"):
            path = root / row["current_path"] if row["current_path"] else None
            if (
                path
                and path.is_file()
                and path.resolve() == path
                and path.is_relative_to(root)
                and digest(path) == row["digest"]
            ):
                archived += 1
            else:
                missing += 1
    return {
        "scan_id": scan_id,
        "scanned": scanned,
        "cached": cached,
        "missing": missing,
        "archived": archived,
        "warnings": warnings,
        "errors": len(failures),
        "failures": failures,
    }
