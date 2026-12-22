"""One writer per catalog and per physical library, including bind mounts."""

import fcntl
import json
import os
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from sonocrate.config import Settings
from sonocrate.db import SCHEMA_VERSION, connect


class Conflict(RuntimeError):
    pass


def identity(root: Path) -> str:
    stat = root.stat()
    if not root.is_dir():
        raise Conflict("Expected a library directory")
    return f"{stat.st_dev}:{stat.st_ino}"


@contextmanager
def lock(*directories: Path):
    with ExitStack() as stack:
        for directory in directories:
            fd = os.open(directory, os.O_DIRECTORY)
            stack.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Conflict("Library or catalog busy") from None
        yield


def verify(conn, settings: Settings, reconcile=False):
    key = identity(settings.library_dir)
    bound = conn.execute("SELECT identity FROM library").fetchone()
    if bound:
        if bound[0] != key:
            raise Conflict("Different library. Use a separate data directory.")
        return key
    legacy = conn.execute(
        "SELECT EXISTS(SELECT 1 FROM tracks) OR EXISTS(SELECT 1 FROM export_manifests)"
    ).fetchone()[0]
    if legacy and not reconcile:
        raise Conflict("Unbound legacy catalog. Verify backups and use scan --reconcile.")
    with conn:
        conn.execute("INSERT INTO library VALUES (1,?)", (key,))
    return key


@contextmanager
def reserve(settings: Settings):
    root = settings.library_dir.resolve(strict=True)
    data = settings.data_dir.resolve()
    if data.is_relative_to(root):
        raise Conflict("Keep the data directory outside the music library")
    data.mkdir(parents=True, exist_ok=True)
    with lock(root, data):
        yield


@contextmanager
def writer(settings: Settings, reconcile=False, recovery=False):
    with reserve(settings), session(settings, reconcile, recovery) as conn:
        yield conn


@contextmanager
def session(settings, reconcile=False, recovery=False):
    with closing(connect(settings.db_path)) as conn:
        check_session(conn, settings, reconcile, recovery)
        yield conn


def check_session(conn, settings, reconcile, recovery):
    verify(conn, settings, reconcile)
    if not recovery and pending(conn):
        raise Conflict("Interrupted file operation. Use recover or undo first.")


@contextmanager
def guarded(conn, settings, recovery=False):
    """Apply the same exclusion to callers supplying their own connection."""
    with reserve(settings):
        if (
            conn.in_transaction
            or Path(conn.execute("PRAGMA database_list").fetchone()[2]).resolve()
            != settings.db_path.resolve()
        ):
            raise Conflict("Expected an idle connection to the configured catalog")
        check_session(conn, settings, False, recovery)
        yield conn


def pending(conn):
    return conn.execute("SELECT * FROM exports WHERE state IN ('applying','undoing')").fetchone()


@contextmanager
def reader(settings):
    if not settings.db_path.exists():
        with writer(settings, recovery=True):
            pass
    uri = settings.db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise Conflict("Run scan to migrate this catalog")
        conn.execute("BEGIN")
        if not conn.execute("SELECT 1 FROM library").fetchone():
            raise Conflict("Run scan to bind this catalog")
        verify(conn, settings)
        yield conn


def latest(conn):
    row = conn.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
    if row:
        return dict(row) | {
            "settings": json.loads(row["settings"]),
            "stages": json.loads(row["stages"]),
        }


def compatible(saved):
    from dataclasses import asdict

    from sonocrate.config import PRESETS
    from sonocrate.models import analysis_version

    preset = PRESETS.get(saved.get("preset"))
    return (
        preset is not None
        and saved.get("version") == analysis_version()
        and saved.get("thresholds") == asdict(preset)
    )


def run_status(conn, settings):
    run = latest(conn)
    if run and run["state"] == "running":
        # A terminated process releases its directory lock without recording a failure.
        try:
            with lock(settings.data_dir):
                run.update(
                    state="interrupted",
                    error="The previous run stopped before publication. Run again.",
                )
        except Conflict:
            pass
    if run and run["state"] == "complete" and not compatible(run["settings"]):
        run.update(state="stale", error="Analysis or matching versions changed. Run again.")
    return run


def invalidate(conn):
    conn.execute(
        "UPDATE runs SET state='stale' WHERE state='complete' AND rowid=(SELECT max(rowid) FROM runs)"
    )
