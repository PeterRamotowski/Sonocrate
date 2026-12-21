"""Generalized SQLite catalog schema (source-agnostic, non-destructive)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    rel_path TEXT UNIQUE NOT NULL,
    folder TEXT NOT NULL,
    filename TEXT NOT NULL,
    stem TEXT NOT NULL,
    ext TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    duration_sec REAL,
    sample_rate INTEGER,
    channels INTEGER,
    bit_rate INTEGER,
    codec_name TEXT,

    -- Source-agnostic normalized metadata (from Suno, Udio, DAW, ID3/Vorbis, etc.)
    source_platform TEXT,          -- 'suno' | 'udio' | 'embedded' | 'unknown'
    source_id TEXT,
    source_title TEXT,
    source_artist TEXT,
    source_model TEXT,             -- e.g. 'suno-v4.5', 'udio-1.5'
    source_tags TEXT,
    source_lyrics TEXT,
    source_instrumental INTEGER,   -- 1=instrumental, 0=vocal, NULL=unknown
    source_is_remix INTEGER,
    sidecar_rel_path TEXT,
    raw_metadata_json TEXT,
    probe_error TEXT
);

CREATE TABLE IF NOT EXISTS format_pairs (
    lossy_track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    master_track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    acoustic_sim REAL NOT NULL,
    duration_diff REAL NOT NULL,
    same_folder INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS audio_features (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    bpm REAL,
    key_name TEXT,
    camelot TEXT,
    rms_db REAL,
    peak_db REAL,
    lufs REAL,
    clipping_ratio REAL,
    dynamic_range_db REAL,
    ending_fade_score REAL,
    brightness_hz REAL,
    evolution_score REAL,
    voice_prob_mean REAL,
    voice_prob_p90 REAL,
    top_genres_json TEXT,
    top_moods_json TEXT,
    top_instruments_json TEXT,     -- 40-class MTG-Jamendo instrument predictions
    embedding BLOB,                -- 1280-d float32 L2-normalized sonic DNA
    analyzed_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS similarity_clusters (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL,
    quality_score REAL NOT NULL,
    uniqueness_score REAL,
    fusion_entropy REAL,
    gem_score REAL,
    status TEXT NOT NULL,          -- 'winner' | 'quarantine' | 'rejected'
    user_override INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS classifications (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    primary_genre TEXT,
    subgenre TEXT,
    vocal_status TEXT,             -- 'vocal' | 'instrumental' | 'backing_chops'
    vocal_language TEXT,           -- ISO-639-1 code ('en', 'it', 'es', ...) or NULL
    lyric_hook TEXT,
    energy_level INTEGER,          -- 1..10
    vibe_tags_json TEXT,
    instruments_summary_json TEXT,
    release_title TEXT
);

CREATE TABLE IF NOT EXISTS albums (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    subtitle TEXT,
    format TEXT NOT NULL,          -- 'LP' | 'EP' | 'Singles'
    primary_genre TEXT,
    vocal_mode TEXT,               -- 'Vocal' | 'Instrumental'
    vocal_language TEXT,
    concept_blurb TEXT,
    cover_art_direction TEXT,
    total_duration_sec REAL
);

CREATE TABLE IF NOT EXISTS album_tracks (
    album_id INTEGER NOT NULL REFERENCES albums(id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    role TEXT,                     -- 'Opener' | 'Momentum' | 'Breather' | 'Climax' | 'Closer'
    transition_note TEXT,
    PRIMARY KEY (album_id, track_id)
);

CREATE TABLE IF NOT EXISTS export_manifests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    applied INTEGER DEFAULT 1,
    reverted_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_tracks_ext ON tracks(ext);
CREATE INDEX IF NOT EXISTS idx_pairs_master ON format_pairs(master_track_id);
CREATE INDEX IF NOT EXISTS idx_clusters_cid ON similarity_clusters(cluster_id);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open (and initialize if needed) the SQLite catalog."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn
