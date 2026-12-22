# Sonocrate

Sonocrate scans a local music library, compares recordings, estimates genre, voice, instruments and language, and sequences suggested albums. It reads embedded tags and Suno and Udio sidecars. **Runs preview changes by default.** The CLI can create relative links and M3U8 playlists in `_Albums`. Use `publish` to prepare a portable copy of the active albums. Only an explicit `archive --apply` moves an original recording.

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

### Review recordings

The library opens on a searchable list of recordings. Select a title to load its waveform, audio and analysis. **Compare** collects encoding candidates, conflicting matches, identical files and recordings with extra streams. Choose a comparison and use the A/B buttons during playback. A controls the timeline. B follows it with the measured delay when available. Browser codec support and buffering affect playback and alignment.

- **Song families** suggests related takes from source links, related titles, matching audio, similar sound and overlap between four-word lyric phrases. A family can connect tracks indirectly. The recommendation favors the highest quality score among tracks you have not excluded. Use your ears before deciding.
- **Hidden gems** sorts album candidates by a combination of sound quality, originality, evolution and genre diversity. The inspector shows estimated genre and voice scores, tempo, key and integrated loudness in LUFS. Model scores are uncalibrated. Genre, mood, instrument and language filters use published classifications for album winners.
- Use the checkboxes to select multiple tracks across pages. **Keep**, **Exclude**, **Automatic** and **Correct tags** update catalog decisions only. Run a fresh preview to see the result. Changes expire if the recording at that path is replaced.
- **History** shows journaled operations and links to the archived and missing views. A standalone scan clears the previous album and comparison results. Saved definitions remain available.

### Edit albums

Select recordings and choose **Create album**, or open **Albums** and choose **Edit & lock**. Save a manual order or use tempo, energy, gem ranking or key and energy sequencing in blocks of up to twelve tracks. Choose a generated cover palette or upload a PNG or JPEG up to 8 MB and 16 megapixels. The artwork lives in the data directory.

A locked album reserves its selected recordings from automatic grouping. A changed, missing or excluded member prevents that album from being generated until you resolve the selection. Check the album and run details for affected tracks. Use **Unlock** to remove a saved definition. Under **Filters**, choose **Save smart playlist** to save a rule that selects matching winners on every run. Playlists can overlap albums.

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

### Portable releases

```bash
sonocrate publish                 # Preview albums and portable file names
sonocrate publish --apply         # Copy the recordings without changing their tags
sonocrate publish --apply --tags  # Write title, album and track number to new copies
sonocrate undo                    # Reverse the latest journaled operation
```

Each apply builds a complete new folder under `_Releases/<id>` with numbered copies, covers and relative M3U8 playlists. Transfer that folder to another player. The `_Releases/current` link selects the active version. Publish again after changing the album layout. Undo switches back to the previous version and leaves the copies intact. Keep space for each full release. Tagging uses Mutagen and can fail on unsupported formats. Retry without `--tags` for byte-identical copies.

The catalog journals the link switch after the copies are complete. Run `recover` or `undo` after an interrupted switch. An interruption before the journal entry can leave an inactive partial directory. Inspect it manually. Keep previous versions if you need rollback. Avoid editing release folders while publishing. Portable publication uses Linux no-replace renames.

### Reviewing and archiving copies

All presets select one copy of byte-identical recordings by default. For matching encodings, `ai-music` and `archive` favor the lossless master in albums. The `conservative` preset keeps both encodings. Manual choices override automatic album selection.

Files with extra streams, including embedded pictures, and lossy recordings matching multiple distinct masters require review. Same-format and same-quality comparisons are suggestions. Listen to both recordings before archiving. Use the library-relative path shown in the preview. The CLI accepts only a copy omitted from albums in favor of a current, directly matched recording.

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

### Backups

```bash
sonocrate backup /backups/sonocrate-01
sonocrate restore /backups/sonocrate-01 --data /path/to/new-data
```

Use new folders outside the library. Restore a trusted backup with the same schema and original library mounted. The backup includes the SQLite catalog, decisions, operations and custom covers. Back up recordings, sidecars and output folders separately. Restoring leaves the old catalog intact. Point `SONOCRATE_DATA_DIR` at the new directory, prepare the models and run a preview. Avoid alternating between different catalog copies for the same library.

## Optional services and development

- **Offline** — Run `sonocrate models --whisper` online, then `sonocrate models --whisper --verify-only`. Set `SONOCRATE_OFFLINE=true` to prevent downloads and naming requests. The pinned Whisper files require a new download when upgrading from the old cache layout.
- **Naming** — Set `SONOCRATE_LLM_BASE_URL` to an OpenAI-compatible API root such as `http://localhost:11434/v1`, set `SONOCRATE_LLM_MODEL` and configure `SONOCRATE_LLM_API_KEY` if needed. Only an explicit request in the album editor sends genre, voice, language, energy and mood labels for up to 24 tracks. Review the title and description before saving. For the optional Compose profile, use `http://ollama:11434/v1` with an installed model.
- **Search** — Exact ranking uses distinct file identities. For approximate ranking install `pip install -e ".[search]"` and set `SONOCRATE_SEARCH=hnsw`. This can change recommendations and originality scores. Pair verification stays independent. Use the same search mode and inference device for preview and export.
- **CUDA** — The experimental `Dockerfile.gpu` selects `SONOCRATE_DEVICE=cuda` with one worker. Native use requires the GPU build of ONNX Runtime in place of its CPU package, CUDA and cuDNN compatible with that build and CTranslate2. CPU is the validated default.
- **Development** — Install Python 3.12 and FFmpeg with Chromaprint and libmp3lame. Run `uv sync --locked --extra dev --extra search`, `uv run --no-sync pytest -q`, `uv run --no-sync ruff check src tests tools` and `uv build`.

## Docker Compose

Copy `.env.example` to `.env`. Set `MUSIC_DIR`, `PUID`, `PGID` and a strong ASCII `SONOCRATE_WEB_PASSWORD`. Compose publishes the web UI on 127.0.0.1 only. Its container listens on all interfaces and requires HTTP Basic authentication with username `sonocrate`. Native serving defaults to loopback. Non-loopback listeners require a password. Use a trusted TLS endpoint for remote access because Basic authentication does not encrypt credentials.

```bash
docker compose run --rm sonocrate run
docker compose up -d
docker compose run --rm sonocrate export --apply
docker compose run --rm sonocrate undo
```

The catalog and model cache live in the `sonocrate_data` volume. CPU inference is the supported path.
