"""Portable SQLite snapshots with referenced artwork, for the same physical library."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from sonocrate.artwork import cover
from sonocrate.catalog import Conflict, identity, invalidate, lock, pending, writer
from sonocrate.db import SCHEMA_VERSION
from sonocrate.pipeline.archive import rename_exclusive
from sonocrate.pipeline.scan import digest


def destination(target, root):
    target = target.resolve()
    if target.is_relative_to(root.resolve()) or target.exists():
        raise Conflict("Choose a new backup or catalog folder outside the library.")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def snapshot(conn, source, target, restoring=False):
    if (
        conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        or conn.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise Conflict("Catalog integrity check failed")
    if pending(conn):
        raise Conflict("Complete recovery before backing up")
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "snapshot"
        folder.mkdir()
        catalog = folder / "library.db"
        with closing(sqlite3.connect(catalog)) as dest:
            conn.backup(dest)
            if restoring:
                with dest:
                    invalidate(dest)
        for (key,) in conn.execute("SELECT DISTINCT cover FROM collections WHERE length(cover)=64"):
            payload = cover(source, "", key)
            (folder / "covers").mkdir(exist_ok=True)
            (folder / "covers" / key).write_bytes(payload)
        if not restoring:
            (folder / "checksum.json").write_text(json.dumps({"sha256": digest(catalog)}))
        import os

        fd = os.open(str(target.parent), os.O_DIRECTORY)
        try:
            rename_exclusive(fd, str(folder.relative_to(target.parent)), fd, target.name)
        finally:
            os.close(fd)
    return {"catalog": str(target / "library.db")}


def backup(settings, target):
    if not settings.db_path.is_file():
        raise Conflict("No catalog to back up")
    with writer(settings) as conn:
        return snapshot(conn, settings.data_dir, destination(target, settings.library_dir))


def restore(settings, source):
    root = settings.library_dir.resolve(strict=True)
    with lock(root):
        target = destination(settings.data_dir, root)
        db = source.resolve() / "library.db"
        if db.is_symlink() or digest(db) != json.loads((source / "checksum.json").read_text()).get(
            "sha256"
        ):
            raise Conflict("Backup checksum mismatch")
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                raise Conflict("Restore with the Sonocrate version that created the backup first.")
            if conn.execute("SELECT identity FROM library").fetchone() != (identity(root),):
                raise Conflict("Different library. Refusing to restore.")
            return snapshot(conn, source, target, True)
