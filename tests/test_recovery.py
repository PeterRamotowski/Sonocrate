"""Reopen the real SQLite journal after failures at filesystem boundaries."""

import pytest

from sonocrate.catalog import Conflict, pending, writer
from sonocrate.pipeline import archive, exporter
from sonocrate.pipeline.runner import run_autopilot


def recover(settings, *, undo=False):
    with writer(settings, recovery=True) as db:
        return exporter.resume(db, settings, undo=undo)


def apply_album(settings):
    with writer(settings) as db:
        return exporter.export_locked(db, settings, dry_run=False)


@pytest.fixture
def outputs(library):
    result = run_autopilot(library)["export"]
    assert result["dry_run"]
    assert not (library.library_dir / "_Albums").exists()
    paths = {a["op"]: library.library_dir / a["dst"] for a in result["plan"]}
    return paths["symlink"], paths["write"]


@pytest.mark.parametrize("collision", ["file", "playlist_link", "parent_link"])
def test_conflict_blocks_entire_album(library, outputs, collision, tmp_path):
    link, playlist = outputs
    outside = tmp_path / "outside"
    outside.mkdir()
    unrelated = outside / "owned"
    unrelated.write_bytes(b"original")
    if collision == "parent_link":
        (library.library_dir / "_Albums").symlink_to(outside, target_is_directory=True)
    else:
        playlist.parent.mkdir(parents=True)
        if collision == "file":
            link.write_bytes(b"keep")
        else:
            playlist.symlink_to(unrelated)

    result = apply_album(library)
    assert result["conflicts"] and result["applied"] == 0
    assert list(outside.iterdir()) == [unrelated]
    assert unrelated.read_bytes() == b"original"
    if collision == "file":
        assert link.read_bytes() == b"keep" and not playlist.exists()
    elif collision == "playlist_link":
        assert playlist.is_symlink() and not link.is_symlink()


def test_repeat_apply_undo_preserves_first_export(library, outputs):
    link, playlist = outputs
    first = apply_album(library)
    second = apply_album(library)
    assert first["export_id"] != second["export_id"]
    assert second["applied"] == recover(library, undo=True)["reverted"] == 0
    assert link.is_symlink() and playlist.is_file()
    (library.library_dir / "A.wav").unlink()
    assert recover(library, undo=True)["reverted"] == 2
    assert not link.is_symlink() and not playlist.exists()


def test_undo_checks_entire_album_before_unlinking(library, outputs, tmp_path):
    link, playlist = outputs
    apply_album(library)
    original = link.rename(tmp_path / "original")
    link.write_bytes(b"unrelated")
    with pytest.raises(Conflict):
        recover(library, undo=True)
    assert playlist.is_file() and link.read_bytes() == b"unrelated"
    link.rename(tmp_path / "replacement")
    original.rename(link)
    assert recover(library)["reverted"] == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_interrupt_after_filesystem_change_before_journal_commit(
    library, outputs, monkeypatch, reverse
):
    link, playlist = outputs
    if reverse:
        apply_album(library)
    record = exporter.record

    def interrupt(db, row, state, token):
        if state == ("reversed" if reverse else "verified"):
            raise InterruptedError
        record(db, row, state, token)

    with monkeypatch.context() as patch:
        patch.setattr(exporter, "record", interrupt)
        with pytest.raises(InterruptedError):
            if reverse:
                recover(library, undo=True)
            else:
                apply_album(library)
    assert link.is_symlink() and not playlist.exists()
    with pytest.raises(Conflict, match="recover"):
        run_autopilot(library)
    recover(library)
    with writer(library) as db:
        assert pending(db) is None
    assert link.is_symlink() == playlist.exists() == (not reverse)
    assert not list(link.parent.glob(".sonocrate-*"))
    assert (library.library_dir / "A.wav").read_bytes() == b"first"


@pytest.fixture
def duplicate(library):
    root = library.library_dir
    (root / "B.wav").write_bytes(b"first")
    (root / "B.udio.json").write_text('{"generation_id":"track"}')
    assert run_autopilot(library)["cluster"]["review_only"] == 1
    return root / "_Quarantine" / "exact"


def archive_copy(library, apply=True):
    with writer(library) as db:
        return archive.archive(db, library, "B.wav", apply)


def test_missing_winner_blocks_archive(library, duplicate):
    (library.library_dir / "A.wav").unlink()
    with pytest.raises(Conflict, match="Missing"):
        archive_copy(library)
    assert (library.library_dir / "B.wav").read_bytes() == b"first"
    assert not duplicate.exists()


def test_shared_sidecar_stays_in_library(library, duplicate):
    root = library.library_dir
    (root / "B.flac").write_bytes(b"other")
    run_autopilot(library)
    result = archive_copy(library)
    assert result["skipped"] == [{"src": "B.udio.json", "reason": "Shared sidecar"}]
    assert (root / "B.udio.json").is_file() and (duplicate / "B.wav").is_file()
    assert recover(library, undo=True)["reverted"] == 1


def interrupt_rename(library, monkeypatch, *, reverse=False):
    original = archive.rename_exclusive

    def interrupt(*args):
        original(*args)
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(archive, "rename_exclusive", interrupt)
        with pytest.raises(InterruptedError):
            if reverse:
                recover(library, undo=True)
            else:
                archive_copy(library)


@pytest.mark.parametrize("reverse", [False, True])
def test_archive_reconciles_rename_before_journal_update(library, duplicate, monkeypatch, reverse):
    root = library.library_dir
    assert len(archive_copy(library, apply=False)["plan"]) == 2
    assert not duplicate.exists()
    if reverse:
        archive_copy(library)
    interrupt_rename(library, monkeypatch, reverse=reverse)
    assert (duplicate / "B.wav").is_file() and (root / "B.udio.json").is_file()
    recover(library)
    destination, source = (root, duplicate) if reverse else (duplicate, root)
    assert (destination / "B.wav").read_bytes() == b"first"
    assert (destination / "B.udio.json").read_text() == '{"generation_id":"track"}'
    assert not (source / "B.wav").exists() and not (source / "B.udio.json").exists()


def test_occupied_restore_preserves_both_files(library, duplicate):
    archive_copy(library)
    scan = run_autopilot(library)["scan"]
    assert scan["archived"] == 1 and scan["missing"] == 0
    occupied = library.library_dir / "B.wav"
    occupied.write_bytes(b"someone else's recording")
    with pytest.raises(Conflict):
        recover(library, undo=True)
    assert occupied.read_bytes() == b"someone else's recording"
    assert (duplicate / "B.udio.json").is_file()
    occupied.rename(library.library_dir / "C.wav")
    assert recover(library)["reverted"] == 2
    assert occupied.read_bytes() == b"first"


@pytest.mark.parametrize("change", ["new_owner", "missing_master"])
def test_resume_rechecks_ownership_before_moving_sidecar(library, duplicate, monkeypatch, change):
    root = library.library_dir
    interrupt_rename(library, monkeypatch)
    if change == "new_owner":
        (root / "B.flac").write_bytes(b"other")
        message = "Sidecar now shared"
    else:
        (root / "A.wav").unlink()
        message = "Retained recording changed"
    with pytest.raises(Conflict, match=message):
        recover(library)
    assert (duplicate / "B.wav").exists()
    assert (root / "B.udio.json").is_file()
    recover(library, undo=True)
    assert (root / "B.wav").read_bytes() == b"first"
    assert (root / "B.udio.json").is_file()
