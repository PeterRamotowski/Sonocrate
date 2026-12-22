# Sonocrate

Sonocrate scans a local music library, compares recordings, estimates genre, voice, instruments and language, and sequences suggested albums. It reads embedded tags and Suno and Udio sidecars. **Runs preview changes by default.** The CLI can create relative links and M3U8 playlists in `_Albums`. Only an explicit `archive --apply` moves a recording.

Sonocrate compares SHA-256 hashes for exact copies. It uses Chromaprint to find possible encodings and checks aligned audio across the recording. Musical similarity helps organize albums and suggests comparisons. It never disqualifies a track by itself.

## Local setup

Use Linux with a local filesystem supporting advisory directory locks, hard links and symlinks. Install Python 3.12, ffprobe and FFmpeg with the Chromaprint muxer. Check support with `ffmpeg -muxers | grep chromaprint`. The initial analysis downloads pinned Essentia models and may download the Whisper base model for vocal tracks. Keep a separate writable data directory outside each music library.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export SONOCRATE_LIBRARY_DIR=/path/to/music
export SONOCRATE_DATA_DIR=/path/to/sonocrate-data
export SONOCRATE_PRESET=archive
sonocrate run
sonocrate status
sonocrate serve
```

Open [the local UI](http://127.0.0.1:8080). Filter recordings, play a candidate and its comparison, and choose **Keep**, **Exclude** or **Automatic** for album selection. These choices survive rescans of the same path and audio content. **Analyze & preview** recomputes albums and shows the plan. The web UI cannot apply an export. Concurrent writers sharing a library or catalog are refused, including overlapping web requests (HTTP 409).

## CLI workflow

```bash
sonocrate scan                     # Refresh inventory and invalidate export decisions
sonocrate run --no-export          # Publish analysis and albums without planning
sonocrate export                   # Review individual actions and conflicts
sonocrate export --apply           # Explicitly create links and playlists
sonocrate undo                     # Reverse the latest journaled export
sonocrate recover                  # Continue an interrupted apply or undo
```

Pass a library path and `--data PATH` to override the environment. The preset precedence is explicit `--preset`, configuration, then `ai-music`. Use the same preset for run and standalone export. The other presets are `archive` and `conservative`. The shortcut `run --apply` (alias `--auto`) applies album outputs only. The `--dry-run` flag always prevents application. Preview updates the catalog and caches.

### Reviewing and archiving copies

All presets select one copy of byte-identical recordings by default. For matching encodings, `ai-music` and `archive` favor the lossless master in albums. The `conservative` preset keeps both encodings. Manual choices override automatic album selection.

Listen to both recordings before archiving. Use the library-relative path shown in the preview. The CLI accepts only a copy omitted from albums in favor of a current, directly matched recording.

```bash
sonocrate archive "Jazz/Example.mp3"
sonocrate archive "Jazz/Example.mp3" --apply
sonocrate undo
```

Exact copies go to `_Quarantine/exact` and matched encodings to `_MP3_Archive`. The command moves a recognized, exclusively owned sidecar with the recording. Shared and ambiguous sidecars stay in place. The archive must be on the same filesystem and support Linux `renameat2` with no replacement. Run the pipeline again after archiving or restoring a recording. Use `recover` after an interrupted operation.

### Catalog and recovery

- Back up older catalogs, manifests and music before upgrading. Inspect their association, then run `sonocrate scan --reconcile` once for a populated legacy catalog. Unverified legacy manifests require manual review. Their paths are never replayed. A bound catalog refuses a different root. Native Linux bind mounts must expose the same device and inode. Use a fresh data directory after copying a library to a different filesystem.
- The runner publishes a complete SQLite snapshot after all stages and input checks succeed. Allow room for a working copy of the database. A failed run preserves the previous publication for inspection and blocks export. Use `sonocrate status` to find errors, fix the inputs and rerun. Unknown language is distinct from a failed language backend.
- An export plan with conflicts applies nothing. Existing matching managed files are skipped. Changed playlists, occupied destinations and symlinked output directories are refused. To replace a previous album layout, undo the old export first. Repeating an identical apply records a separate no-op export.
- Keep `library.db` and its SQLite journal files together. After interruption, use `recover` to continue or `undo` to reverse verified outputs. Back up and inspect any conflicting files before resolving a collision and retrying. Undo leaves directories and unverifiable temporary files in place. Avoid editing the library during a run. Locks coordinate Sonocrate processes only.
- Changing audio invalidates analysis. Sidecar edits refresh titles without repeating audio inference. Unchanged runs still read files for content verification. Analysis samples the beginning, middle and end of recordings longer than five minutes. Encoding verification uses temporary disk space for two decoded audio streams, about 15 MB per minute of the pair. Exact neighbor search uses bounded batches and quadratic processing time.

## Docker Compose

Copy `.env.example` to `.env`. Set `MUSIC_DIR`, `PUID`, `PGID` and a strong ASCII `SONOCRATE_WEB_PASSWORD`. Compose publishes the web UI on 127.0.0.1 only. Its container listens on all interfaces and requires HTTP Basic authentication with username `sonocrate`. Native serving defaults to loopback. Non-loopback listeners require a password. Use a trusted TLS endpoint for remote access because Basic authentication does not encrypt credentials.

```bash
docker compose run --rm sonocrate run
docker compose up -d
docker compose run --rm sonocrate export --apply
docker compose run --rm sonocrate undo
```

The catalog and model cache live in the `sonocrate_data` volume. CPU inference is the supported path.
