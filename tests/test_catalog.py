"""Catalog publication, invalidation and web access with an isolated library."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from sonocrate.catalog import Conflict, latest, reader, reserve, writer
from sonocrate.db import SCHEMA_SQL
from sonocrate.pipeline import exporter, runner
from sonocrate.web import app as web


def test_replacement_same_size_and_mtime_requires_new_analysis(library):
    runner.run_autopilot(library)
    path = library.library_dir / "A.wav"
    before = path.stat()
    path.write_bytes(b"other")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    with writer(library) as db, pytest.raises(Conflict, match="changed"):
        exporter.export_locked(db, library, dry_run=False)
    result = runner.run_autopilot(library)
    assert result["scan"]["cached"] == 0
    assert result["analyze"]["analyzed"] == 1


def test_sidecar_edits_refresh_title_without_decoding(library):
    side = library.library_dir / "A.udio.json"
    side.write_text('{"title":"First title"}')
    runner.run_autopilot(library)
    side.write_text('{"title":"New title"}')
    with writer(library) as db, pytest.raises(Conflict):
        exporter.export_locked(db, library, dry_run=False)
    result = runner.run_autopilot(library)
    assert result["scan"]["cached"] == result["analyze"]["cached"] == 1
    assert any(a["dst"].endswith("New title.wav") for a in result["export"]["plan"])
    side.unlink()
    runner.run_autopilot(library)
    with reader(library) as db:
        row = db.execute(
            "SELECT source_title,sidecar_rel_path,source_platform FROM tracks"
        ).fetchone()
        assert tuple(row) == (None, None, "embedded")
        assert db.execute("SELECT release_title FROM classifications").fetchone()[0] == "A"


def test_malformed_sidecar_falls_back_to_embedded_tags(library):
    (library.library_dir / "A.udio.json").write_text("[]")
    result = runner.run_autopilot(library)
    assert "A.wav" in result["scan"]["warnings"]
    with reader(library) as db:
        row = db.execute("SELECT source_platform,source_artist FROM tracks").fetchone()
        assert tuple(row) == ("embedded", "Studio Audio")


def test_failed_run_keeps_old_albums_but_blocks_export(library, monkeypatch):
    runner.run_autopilot(library)

    def fail_after_delete(conn, settings):
        with conn:
            conn.execute("DELETE FROM albums")
        raise RuntimeError("curation interrupted")

    monkeypatch.setattr(runner, "run_curate", fail_after_delete)
    with pytest.raises(RuntimeError, match="curation interrupted"):
        runner.run_autopilot(library)
    with writer(library) as db:
        assert db.execute("SELECT count(*) FROM album_tracks").fetchone()[0] == 1
        assert latest(db)["state"] == "failed"
        assert "curate" in latest(db)["error"]
        with pytest.raises(Conflict):
            exporter.export_locked(db, library, dry_run=False)
    assert not (library.library_dir / "_Albums").exists()


def test_empty_run_publishes_empty_decisions(library):
    (library.library_dir / "B.wav").write_bytes(b"first")
    assert runner.run_autopilot(library)["export"]["actions"] == 2
    for path in library.library_dir.glob("*.wav"):
        path.unlink()
    result = runner.run_autopilot(library)
    assert result["scan"]["missing"] == 2
    assert result["export"]["plan"] == []
    with reader(library) as db:
        for table in (
            "format_pairs",
            "similarity_clusters",
            "classifications",
            "album_tracks",
            "albums",
        ):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_library_alias_allowed_but_identical_tree_refused(library, tmp_path):
    runner.run_autopilot(library)
    alias = tmp_path / "alias"
    alias.symlink_to(library.library_dir, target_is_directory=True)
    other = library.model_copy(update={"library_dir": alias})
    assert runner.run_autopilot(other)["scan"]["cached"] == 1
    alias.unlink()
    alias.mkdir()
    (alias / "A.wav").write_bytes(b"first")
    with pytest.raises(Conflict, match="Different library"):
        runner.run_autopilot(other)
    with pytest.raises(Conflict, match="Different library"), reader(other):
        pytest.fail("unrelated catalog became readable")


@pytest.fixture
def client(library, monkeypatch):
    monkeypatch.setattr(web, "_settings", lambda: library)
    with TestClient(web.app) as http:
        http.auth = ("sonocrate", library.web_password)
        yield http


def test_web_auth_and_cross_origin_rejection(client, library):
    assert client.get("/api/status", auth=None).status_code == 401
    assert (
        client.post("/api/run", headers={"Origin": "https://unrelated.example"}).status_code == 403
    )
    assert not library.db_path.exists()


@pytest.mark.parametrize("shared", ["library_dir", "data_dir"])
def test_web_rejects_overlap_on_either_resource(client, library, tmp_path, shared):
    other = tmp_path / "different"
    other.mkdir()
    distinct = "data_dir" if shared == "library_dir" else "library_dir"
    with reserve(library.model_copy(update={distinct: other})):
        assert client.post("/api/run").status_code == 409
    assert client.post("/api/run").json()["dry_run"] is True
    assert client.get("/api/status").json()["run"]["state"] == "complete"
    assert not (library.library_dir / "_Albums").exists()


def test_manual_choice_expires_when_recording_changes(client, library):
    runner.run_autopilot(library)
    track = client.get("/api/tracks").json()[0]
    endpoint = f"/api/tracks/{track['id']}"
    params = {"choice": "rejected", "version": track["digest"]}
    assert client.post(endpoint, params=params).status_code == 200
    assert client.get("/api/status").json()["run"]["state"] == "stale"
    assert runner.run_autopilot(library)["cluster"]["excluded"] == 1
    (library.library_dir / "A.wav").write_bytes(b"other")
    assert client.post(endpoint, params=params).status_code == 409
    assert runner.run_autopilot(library)["cluster"]["winners"] == 1
    assert client.post(endpoint, params=params).status_code == 409


def test_cli_cannot_scan_while_web_reserves_library(library):
    with reserve(library):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from sonocrate.cli import main; main()",
                "scan",
                str(library.library_dir),
                "--data",
                str(library.data_dir),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    assert result.returncode == 1
    assert "Library or catalog busy" in result.stderr
    assert not library.db_path.exists()


def test_legacy_manifests_require_reconciliation_and_are_never_replayed(library, tmp_path):
    library.data_dir.mkdir()
    manifest = tmp_path / "old.json"
    manifest.write_text('{"actions":[{"op":"write","dst":"A.wav"}]}')
    with closing(sqlite3.connect(library.db_path)) as db, db:
        db.executescript(SCHEMA_SQL)
        db.execute(
            "INSERT INTO export_manifests(created_at,manifest_path) VALUES('legacy',?)",
            (str(manifest),),
        )
    with pytest.raises(Conflict, match="reconcile"):
        runner.run_autopilot(library)
    with writer(library, reconcile=True) as db:
        result = exporter.resume(db, library, undo=True)
        assert result == {"reverted": 0, "legacy_manual_review": 1}
    assert (library.library_dir / "A.wav").read_bytes() == b"first"
    assert manifest.exists()
