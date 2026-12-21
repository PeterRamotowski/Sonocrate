"""Typer CLI entrypoint for Sonocrate."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich import print_json
from rich.console import Console

from sonocrate import __version__
from sonocrate.config import PresetName, Settings
from sonocrate.db import connect
from sonocrate.models import ensure_models
from sonocrate.pipeline.exporter import run_export, run_undo
from sonocrate.pipeline.runner import run_autopilot
from sonocrate.pipeline.scan import run_scan

app = typer.Typer(
    name="sonocrate",
    help="Autopilot, local-first music classifier, deduplicator, instrument/vocal detector & album curator.",
    no_args_is_help=True,
)
console = Console()


def _load_settings(
    library: Optional[Path] = None,
    data: Optional[Path] = None,
    preset: Optional[PresetName] = None,
) -> Settings:
    overrides = {}
    if library is not None:
        overrides["library_dir"] = library
    if data is not None:
        overrides["data_dir"] = data
    if preset is not None:
        overrides["preset"] = preset
    return Settings(**overrides)


@app.command()
def run(
    library: Optional[Path] = typer.Argument(None, help="Path to music folder (default: SONOCRATE_LIBRARY_DIR)."),
    preset: PresetName = typer.Option("ai-music", help="Scoring & dedup preset: ai-music | archive | conservative."),
    auto: bool = typer.Option(True, "--auto/--no-export", help="Automatically export _Albums/ & _Quarantine/ with undo manifest."),
    dry_run: bool = typer.Option(False, help="Preview export actions without touching files."),
    data: Optional[Path] = typer.Option(None, help="Directory for SQLite DB, models & undo manifests."),
) -> None:
    """Run the full end-to-end autopilot curation pipeline."""
    settings = _load_settings(library=library, data=data, preset=preset)
    console.print(f"[bold cyan]Sonocrate v{__version__}[/] — autopilot run on [green]{settings.library_dir}[/] (preset={settings.preset})")
    result = run_autopilot(settings, auto_export=auto, dry_run=dry_run)
    print_json(data=result)


@app.command()
def scan(
    library: Optional[Path] = typer.Argument(None, help="Path to music folder."),
    data: Optional[Path] = typer.Option(None, help="Directory for SQLite DB."),
) -> None:
    """Stage 1 only: read-only scan of audio files + Suno/Udio/ID3 metadata."""
    settings = _load_settings(library=library, data=data)
    conn = connect(settings.db_path)
    try:
        res = run_scan(conn, settings)
    finally:
        conn.close()
    print_json(data=res)


@app.command()
def models(
    data: Optional[Path] = typer.Option(None, help="Directory for model cache."),
    force: bool = typer.Option(False, help="Re-download ONNX models even if cached."),
) -> None:
    """Download and verify local Essentia ONNX models (~24 MB total)."""
    settings = _load_settings(data=data)
    paths = ensure_models(settings.models_dir, force=force)
    print_json(data={k: str(v[0]) for k, v in paths.items()})


@app.command("export")
def export_cmd(
    library: Optional[Path] = typer.Argument(None, help="Path to music folder."),
    dry_run: bool = typer.Option(False, help="Preview export actions without touching files."),
    data: Optional[Path] = typer.Option(None, help="Directory for SQLite DB."),
) -> None:
    """Export curated albums (relative symlinks + .m3u8) with a reversible undo manifest."""
    settings = _load_settings(library=library, data=data)
    conn = connect(settings.db_path)
    try:
        res = run_export(conn, settings, dry_run=dry_run)
    finally:
        conn.close()
    print_json(data=res)


@app.command()
def undo(
    library: Optional[Path] = typer.Argument(None, help="Path to music folder."),
    data: Optional[Path] = typer.Option(None, help="Directory for SQLite DB."),
) -> None:
    """Revert the most recent export manifest cleanly."""
    settings = _load_settings(library=library, data=data)
    conn = connect(settings.db_path)
    try:
        res = run_undo(conn, settings)
    finally:
        conn.close()
    print_json(data=res)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host."),
    port: int = typer.Option(8080, help="Bind port."),
) -> None:
    """Start the optional local Web UI & REST API."""
    uvicorn.run("sonocrate.web.app:app", host=host, port=port, reload=False)
