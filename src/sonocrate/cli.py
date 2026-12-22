"""Command line interface for preview, publication and journal recovery."""

from ipaddress import ip_address
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich import print_json

from sonocrate.catalog import Conflict, lock, pending, reader, run_status, writer
from sonocrate.config import PresetName, Settings
from sonocrate.models import ensure_models, ensure_whisper
from sonocrate.pipeline.archive import archive
from sonocrate.pipeline.exporter import export_locked, resume
from sonocrate.pipeline.runner import run_autopilot
from sonocrate.pipeline.scan import scan_locked

app = typer.Typer(name="sonocrate", no_args_is_help=True)
Library = Annotated[Path | None, typer.Argument(help="Music directory")]
Data = Annotated[Path | None, typer.Option(help="Dedicated catalog directory")]


def main():
    try:
        app()
    except (Conflict, OSError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise SystemExit(1) from None


def settings(library, data, preset=None):
    return Settings(
        **{
            k: v
            for k, v in {"library_dir": library, "data_dir": data, "preset": preset}.items()
            if v is not None
        }
    )


@app.command()
def run(
    library: Library = None,
    data: Data = None,
    preset: PresetName | None = None,
    auto: bool = typer.Option(
        False, "--auto", "--apply", help="Create album outputs after analysis."
    ),
    no_export: bool = typer.Option(False, "--no-export"),
    dry_run: bool = typer.Option(False, "--dry-run"),
):
    """Analyze the library and preview album export by default."""
    s = settings(library, data, preset)
    typer.echo(f"Preset: {s.preset}")
    result = run_autopilot(s, not no_export, dry_run or not auto)
    print_json(data=result)
    if auto and not dry_run and result.get("export", {}).get("conflicts"):
        raise typer.Exit(1)


@app.command()
def scan(library: Library = None, data: Data = None, reconcile: bool = False):
    """Refresh inventory. Use --reconcile to bind an unbound legacy catalog."""
    s = settings(library, data)
    with writer(s, reconcile=reconcile) as conn:
        result = scan_locked(conn, s)
        result["legacy_manual_review"] = conn.execute(
            "SELECT COUNT(*) FROM export_manifests WHERE applied"
        ).fetchone()[0]
        print_json(data=result)


@app.command()
def models(
    data: Data = None, force: bool = False, whisper: bool = False, verify_only: bool = False
):
    """Prepare ONNX models and optional Whisper. --verify-only never downloads."""
    s = settings(None, data)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    with lock(s.data_dir):
        offline = s.offline or verify_only
        if offline and force:
            raise Conflict("Cannot force downloads offline")
        paths = {k: str(v[0]) for k, v in ensure_models(s.models_dir, force, offline).items()}
        if whisper:
            paths["whisper"] = str(ensure_whisper(s.models_dir, force, offline))
        print_json(data=paths)


@app.command("export")
def export_cmd(
    library: Library = None,
    data: Data = None,
    preset: PresetName | None = None,
    apply: bool = False,
    dry_run: bool = typer.Option(False, "--dry-run"),
):
    """Preview a completed run. --apply creates links and playlists only."""
    s = settings(library, data, preset)
    with writer(s) as conn:
        result = export_locked(conn, s, dry_run or not apply)
        print_json(data=result | {"preset": s.preset})
        if result["conflicts"] and apply:
            raise typer.Exit(1)


@app.command()
def status(library: Library = None, data: Data = None):
    """Show the last run including errors and effective settings."""
    s = settings(library, data)
    with reader(s) as conn:
        result = run_status(conn, s) or {}
        job = pending(conn)
        if job:
            result["recovery"] = {
                "export_id": job["id"],
                "state": job["state"],
                "command": "recover",
            }
        print_json(data=result)


@app.command("archive")
def archive_cmd(
    source: str,
    library: Library = None,
    data: Data = None,
    preset: PresetName | None = None,
    apply: bool = False,
):
    """Preview archiving one reviewed copy by library-relative path. Use --apply to move it."""
    s = settings(library, data, preset)
    with writer(s) as conn:
        result = archive(conn, s, source, apply)
        print_json(data=result)
        if apply and result["conflicts"]:
            raise typer.Exit(1)


@app.command()
def undo(library: Library = None, data: Data = None):
    """Reverse the latest journaled export or continue an interrupted undo."""
    s = settings(library, data)
    with writer(s, recovery=True) as conn:
        print_json(data=resume(conn, s, True))


@app.command()
def recover(library: Library = None, data: Data = None):
    """Continue an interrupted export or undo."""
    s = settings(library, data)
    with writer(s, recovery=True) as conn:
        print_json(data=resume(conn, s))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8080):
    """Serve the web UI locally. Non-loopback listeners require a password."""
    if host != "localhost" and not Settings().web_password and not ip_address(host).is_loopback:
        raise Conflict("Set SONOCRATE_WEB_PASSWORD for a non-loopback listener")
    uvicorn.run("sonocrate.web.app:app", host=host, port=port, proxy_headers=False)


@app.command("publish")
def publish_cmd(
    library: Library = None,
    data: Data = None,
    preset: PresetName | None = None,
    apply: bool = False,
    tags: bool = False,
):
    """Preview a portable release. --apply switches _Releases/current to a new copy."""
    from sonocrate.pipeline.publish import publish

    s = settings(library, data, preset)
    with writer(s) as conn:
        print_json(data=publish(conn, s, apply, tags))


@app.command("backup")
def backup_cmd(destination: Path, library: Library = None, data: Data = None):
    """Back up the catalog and selected covers into a new directory."""
    from sonocrate.backups import backup

    print_json(data=backup(settings(library, data), destination))


@app.command("restore")
def restore_cmd(
    source: Path, data: Annotated[Path, typer.Option("--data")], library: Library = None
):
    """Restore a trusted backup to a new data directory for the original library."""
    from sonocrate.backups import restore

    print_json(data=restore(settings(library, data), source))
