"""Generalized SQLite catalog schema (source-agnostic, non-destructive)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 4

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
    conn.execute("PRAGMA foreign_keys=ON")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        conn.close()
        raise RuntimeError("Newer catalog version. Upgrade Sonocrate.")
    if version < SCHEMA_VERSION:
        try:
            if version == 0:
                conn.executescript(SCHEMA_SQL + MIGRATION_1)
            if version < 2:
                conn.executescript(MIGRATION_2)
            if version < 3:
                conn.executescript(MIGRATION_3)
            if version < 4:
                conn.executescript(MIGRATION_4)
        except Exception:
            conn.close()
            raise
    return conn


MIGRATION_1 = """
BEGIN IMMEDIATE;
ALTER TABLE tracks ADD COLUMN scan_id TEXT;
ALTER TABLE tracks ADD COLUMN available INTEGER DEFAULT 0;
ALTER TABLE tracks ADD COLUMN current_path TEXT;
ALTER TABLE tracks ADD COLUMN mtime_ns INTEGER;
ALTER TABLE tracks ADD COLUMN digest TEXT;
ALTER TABLE tracks ADD COLUMN sidecar_digest TEXT;
ALTER TABLE tracks ADD COLUMN probe_json TEXT;
ALTER TABLE tracks ADD COLUMN probe_version TEXT;
ALTER TABLE audio_features ADD COLUMN version TEXT;
CREATE TABLE library (singleton INTEGER PRIMARY KEY CHECK(singleton=1), identity TEXT NOT NULL);
CREATE TABLE runs (
    id TEXT PRIMARY KEY, started TEXT DEFAULT CURRENT_TIMESTAMP,
    settings TEXT NOT NULL, state TEXT NOT NULL, stages TEXT DEFAULT '{}', error TEXT
);
CREATE TABLE exports (
    id TEXT PRIMARY KEY, identity TEXT NOT NULL, run_id TEXT REFERENCES runs(id),
    state TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE operations (
    export_id TEXT REFERENCES exports(id), seq INTEGER, action TEXT NOT NULL,
    dst TEXT NOT NULL, state TEXT NOT NULL, stamp TEXT, temp TEXT,
    PRIMARY KEY(export_id,seq)
);
CREATE INDEX operation_destination ON operations(dst,state);
CREATE TABLE decisions (track_id INTEGER PRIMARY KEY REFERENCES tracks(id),
                        digest TEXT NOT NULL, choice TEXT NOT NULL);
PRAGMA user_version=1;
COMMIT;
"""


MIGRATION_2 = """
BEGIN IMMEDIATE;
ALTER TABLE similarity_clusters ADD COLUMN related_id INTEGER REFERENCES tracks(id);
ALTER TABLE similarity_clusters ADD COLUMN similarity REAL;
ALTER TABLE similarity_clusters ADD COLUMN relationship TEXT;
UPDATE runs SET state='stale' WHERE state='complete' AND rowid=(SELECT max(rowid) FROM runs);
PRAGMA user_version=2;
COMMIT;
"""

MIGRATION_3 = """
BEGIN IMMEDIATE;
ALTER TABLE tracks ADD COLUMN review_reason TEXT;
CREATE TABLE comparisons (
    first_id INTEGER REFERENCES tracks(id), second_id INTEGER REFERENCES tracks(id),
    score REAL, lag INTEGER, reason TEXT NOT NULL, PRIMARY KEY(first_id,second_id)
);
CREATE INDEX comparison_second ON comparisons(second_id);
UPDATE runs SET state='stale' WHERE state='complete' AND rowid=(SELECT max(rowid) FROM runs);
PRAGMA user_version=3;
COMMIT;
"""

MIGRATION_4 = """
BEGIN IMMEDIATE;
CREATE TABLE families (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id), family_id INTEGER NOT NULL,
    recommended INTEGER NOT NULL REFERENCES tracks(id), reason TEXT NOT NULL
);
CREATE INDEX family_members ON families(family_id);
CREATE TABLE corrections (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id), digest TEXT NOT NULL,
    changes TEXT NOT NULL
);
CREATE TABLE collections (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL, mode TEXT NOT NULL,
    members TEXT NOT NULL, filters TEXT NOT NULL, ordering TEXT NOT NULL, cover TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1
);
ALTER TABLE albums ADD COLUMN collection_id TEXT;
CREATE INDEX album_membership ON album_tracks(track_id);
UPDATE runs SET state='stale' WHERE state='complete' AND rowid=(SELECT max(rowid) FROM runs);
PRAGMA user_version=4;
COMMIT;
"""
