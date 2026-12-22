"""Unit tests for Sonocrate adapters, scoring, sequencing, and Docker-safe export/undo."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sonocrate.adapters import extract_metadata
from sonocrate.adapters.base import has_real_sung_lyrics
from sonocrate.catalog import verify
from sonocrate.config import Settings
from sonocrate.db import connect
from sonocrate.models import analysis_version
from sonocrate.pipeline.cluster import compute_fusion_entropy, compute_quality_score
from sonocrate.pipeline.curate import bpm_score, camelot_score, sequence_album
from sonocrate.pipeline.exporter import run_export, run_undo
from sonocrate.pipeline.scan import digest, sidecars


def test_stage_direction_stripping() -> None:
    assert not has_real_sung_lyrics("[Instrumental]\n[Intro: Warm Rhodes]\n[Outro]")
    assert has_real_sung_lyrics("[Verse 1]\nWalking down the midnight avenue under neon rain")


def test_suno_and_udio_adapters(tmp_path: Path) -> None:
    # Suno numbered sidecar pattern: "Track (2).wav" <-> "Track.wav (2).txt"
    suno_wav = tmp_path / "Baroque (2).wav"
    suno_wav.write_bytes(b"RIFF")
    suno_txt = tmp_path / "Baroque.wav (2).txt"
    suno_txt.write_text(
        'Raw API Response:\n' + json.dumps({
            "id": "abc123",
            "title": "Baroque Pulse",
            "major_model_version": "v4.5",
            "metadata": {"tags": "baroque, electronic", "prompt": "[Instrumental]", "make_instrumental": True},
        }),
        encoding="utf-8",
    )
    meta = extract_metadata(suno_wav, tmp_path, {})
    assert meta.platform == "suno"
    assert meta.model == "suno-v4.5"
    assert meta.make_instrumental is True

    # Udio JSON sidecar
    udio_wav = tmp_path / "Velvet_Night.wav"
    udio_wav.write_bytes(b"RIFF")
    udio_json = tmp_path / "Velvet_Night.udio.json"
    udio_json.write_text(
        json.dumps({
            "generation_id": "ud-99",
            "title": "Velvet Night",
            "model_version": "1.5",
            "tags": ["jazz", "noir", "saxophone"],
            "lyrics": "Midnight shadows falling softly on the velvet floor tonight",
        }),
        encoding="utf-8",
    )
    umeta = extract_metadata(udio_wav, tmp_path, {})
    assert umeta.platform == "udio"
    assert umeta.model == "udio-1.5"
    assert umeta.make_instrumental is False


def test_quality_and_sequencing() -> None:
    good = {
        "ext": ".wav", "clipping_ratio": 0.0, "dynamic_range_db": 18.0,
        "ending_fade_score": 16.0, "duration_sec": 210.0, "rms_db": -14.0, "evolution_score": 72.0,
    }
    bad = {
        "ext": ".mp3", "clipping_ratio": 0.01, "dynamic_range_db": 5.0,
        "ending_fade_score": 0.5, "duration_sec": 40.0, "rms_db": -5.0, "evolution_score": 15.0,
    }
    assert compute_quality_score(good) > compute_quality_score(bad)
    assert compute_fusion_entropy(json.dumps([["Jazz---Swing", 0.5], ["Rock---Indie", 0.5]])) > 0.99
    assert camelot_score("8A", "9A") == 3.0
    assert bpm_score(120, 60) == 2.5

    tracks = [
        {"energy_level": 4, "ending_fade_score": 15.0, "duration_sec": 200, "camelot": "8A", "bpm": 100},
        {"energy_level": 7, "ending_fade_score": 5.0, "duration_sec": 210, "camelot": "9A", "bpm": 105},
        {"energy_level": 9, "ending_fade_score": 2.0, "duration_sec": 195, "camelot": "8A", "bpm": 110},
        {"energy_level": 5, "ending_fade_score": 8.0, "duration_sec": 180, "camelot": "8B", "bpm": 102},
    ]
    embs = np.eye(4, dtype=np.float32)
    order = sequence_album(tracks, embs)
    assert len(order) == 4 and set(order) == {0, 1, 2, 3}
    # Closer should be the track with clean ending fade and lower energy (index 0)
    assert order[-1] == 0


def test_relative_symlink_export_and_undo(tmp_path: Path) -> None:
    lib = tmp_path / "music"
    data = tmp_path / "data"
    (lib / "Jazz").mkdir(parents=True)
    master = lib / "Jazz" / "Song.wav"
    master.write_bytes(b"RIFF")

    settings = Settings(library_dir=lib, data_dir=data)
    conn = connect(settings.db_path)
    verify(conn, settings)
    conn.execute(
        "INSERT INTO runs (id,settings,state) VALUES ('fixture',?,'complete')",
        (json.dumps({"preset": settings.preset, "version": analysis_version(),
                     "thresholds": asdict(settings.thresholds), "skip_dirs": settings.skip_dirs}),),
    )
    conn.execute(
        """
        INSERT INTO tracks (rel_path, folder, filename, stem, ext, file_size, mtime, duration_sec)
        VALUES ('Jazz/Song.wav', 'Jazz', 'Song.wav', 'Song', '.wav', 4, 0, 180)
        """
    )
    conn.execute(
        "INSERT INTO classifications (track_id, primary_genre, release_title) VALUES (1, 'Jazz', 'Midnight Song')"
    )
    conn.execute(
        "INSERT INTO albums (slug, title, format, primary_genre, vocal_mode) VALUES ('Noir_Jazz', 'Noir Jazz', 'EP', 'Jazz', 'Instrumental')"
    )
    conn.execute(
        "INSERT INTO album_tracks (album_id, track_id, position, role) VALUES (1, 1, 1, 'Opener')"
    )
    conn.execute(
        "UPDATE tracks SET available=1, digest=?, sidecar_digest=? WHERE id=1",
        (digest(master), sidecars(master)),
    )
    conn.commit()

    exp = run_export(conn, settings, dry_run=False)
    assert exp["actions"] == 2
    link = lib / "_Albums" / "001_Noir_Jazz" / "01 - Midnight Song.wav"
    assert link.is_symlink()
    # Must be a RELATIVE symlink so it works identically inside Docker and on host
    assert not os.path.isabs(os.readlink(link))
    assert link.resolve() == master.resolve()

    undone = run_undo(conn, settings)
    assert undone["reverted"] == 2
    assert not link.exists() and not link.is_symlink()
    conn.close()
