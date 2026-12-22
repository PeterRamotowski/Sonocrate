"""Public review workflow, recording protection and release recovery."""

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from sonocrate import backups
from sonocrate.catalog import Conflict, reader, run_status, writer
from sonocrate.config import PRESETS
from sonocrate.pipeline import archive, exporter, pairing, publish, scan
from sonocrate.pipeline.runner import run_autopilot
from sonocrate.web import app as web


@pytest.fixture
def client(library, monkeypatch):
    monkeypatch.setattr(web, "_settings", lambda: library)
    with TestClient(web.app) as http:
        http.auth = ("sonocrate", library.web_password)
        yield http


def references(client):
    return [{"id": t["id"], "digest": t["digest"]} for t in client.get("/api/tracks").json()]


@pytest.mark.parametrize("streams", ["video", "audio", None])
def test_review_only_matches(library, monkeypatch, streams):
    root = library.library_dir
    (root / "B.wav").write_bytes(b"second")
    (root / "C.mp4").write_bytes(b"third")
    original = scan._ffprobe

    def probe(path):
        result = original(path)
        if path.suffix == ".mp4":
            result["streams"][0].update(codec_name="aac", codec_type="audio")
            if streams:
                result["streams"].append({"codec_type": streams})
        return result

    monkeypatch.setattr(scan, "_ffprobe", probe)
    monkeypatch.setattr(pairing, "fingerprint", lambda *a: bytes(128))
    monkeypatch.setattr(pairing, "verify_pair", lambda *a: pairing.Evidence(0.99, 0, 20))
    result = run_autopilot(library)
    assert result["cluster"]["winners"] == 3
    with writer(library) as db:
        reason = db.execute("SELECT review_reason FROM tracks WHERE rel_path='C.mp4'").fetchone()[0]
        assert ("Multiple" if not streams else "Additional") in reason
        assert db.execute("SELECT count(*) FROM comparisons").fetchone()[0] == (1 if streams else 3)
        assert not db.execute("SELECT * FROM format_pairs").fetchall()
        with pytest.raises(Conflict):
            archive.archive(db, library, "C.mp4", True)


def test_preset_revision_blocks_apply(library, monkeypatch):
    run_autopilot(library)
    monkeypatch.setitem(
        PRESETS, library.preset, replace(library.thresholds, wav_mp3_sim_threshold=0.999)
    )
    with writer(library) as db:
        assert run_status(db, library)["state"] == "stale"
        with pytest.raises(Conflict):
            exporter.export_locked(db, library, False)


def test_scan_clears_outdated_results(client, library):
    run_autopilot(library)
    with writer(library) as db:
        scan.scan_locked(db, library)
    assert client.get("/api/albums").json() == []
    assert client.get("/api/tracks").json()[0]["status"] is None


def test_family_lyrics_and_bulk_rollback(client, library):
    root = library.library_dir
    (root / "B.wav").write_bytes(b"other")
    lyrics = "one two three four five six seven eight nine ten eleven twelve"
    for filename in ["A", "B"]:
        (root / f"{filename}.udio.json").write_text(json.dumps({"lyrics": lyrics}))
    with writer(library) as db:
        scan.scan_locked(db, library)
    refs = references(client)
    for t in refs:
        assert client.post(
            "/api/corrections", json=t | {"voice": "vocal", "language": "en", "genre": "Jazz"}
        ).is_success
    assert run_autopilot(library)["cluster"]["winners"] == 2
    result = client.get(
        "/api/tracks?view=families&genre=jazz&language=en&paged=true&limit=1"
    ).json()
    assert result["total"] == 2 and len(result["items"]) == 1
    assert "Lyrics overlap" in result["items"][0]["family_reason"]
    payload = {"tracks": [refs[0], refs[1] | {"digest": "expired"}], "choice": "rejected"}
    assert client.post("/api/choices", json=payload).status_code == 409
    assert not client.get("/api/tracks").json()[0]["choice"]
    assert client.post("/api/choices", json=payload | {"tracks": refs}).is_success
    assert run_autopilot(library)["cluster"]["excluded"] == 2


def test_album_order_smart_filter_and_replacement(client, library):
    (library.library_dir / "B.wav").write_bytes(b"other")
    run_autopilot(library)
    refs = references(client)
    payload = {"title": "Takes", "members": refs[::-1]}
    key = client.post("/api/albums", json=payload).json()["id"]
    assert client.post("/api/albums", json=payload | {"id": key, "revision": 0}).status_code == 409
    assert client.post(
        "/api/albums", json={"mode": "smart", "filters": {"q": "A.wav"}, "title": "Mix"}
    ).is_success
    for _ in range(2):
        run_autopilot(library)
        albums = client.get("/api/albums").json()
        assert [a["title"] for a in albums] == ["Takes", "Mix"]
        assert [t["rel_path"] for t in albums[0]["tracks"]] == ["B.wav", "A.wav"]
        assert len(albums[1]["tracks"]) == 1
        assert len(client.get("/api/tracks").json()) == 2
    (library.library_dir / "B.wav").write_bytes(b"replacement")
    assert run_autopilot(library)["curate"]["collection_issues"][key] == ["B.wav"]


def test_release_recovery_and_undo(library, monkeypatch):
    run_autopilot(library)
    current = library.library_dir / "_Releases/current"
    with writer(library) as db:
        assert publish.publish(db, library)["dry_run"]
        assert not current.parent.exists()
        publish.publish(db, library, True)
        first = current.resolve()
        assert next(first.rglob("*.wav")).read_bytes() == b"first"
        original = publish.rename_exclusive

        def crash(*args):
            original(*args)
            raise InterruptedError

        with monkeypatch.context() as patch:
            patch.setattr(publish, "rename_exclusive", crash)
            with pytest.raises(InterruptedError):
                publish.publish(db, library, True)
    with writer(library, recovery=True) as db:
        exporter.resume(db, library)
        assert current.resolve() != first
        exporter.resume(db, library, True)
        assert current.resolve() == first
        exporter.resume(db, library, True)
        assert not current.is_symlink()
        current.write_bytes(b"unrelated")
        with pytest.raises(Conflict):
            publish.publish(db, library, True)
        assert current.read_bytes() == b"unrelated"
    assert run_autopilot(library)["scan"]["scanned"] == 1


def test_backup_checks_identity_and_covers(client, library, tmp_path):
    run_autopilot(library)
    image = client.get("/api/cover?title=Blue").content
    key = client.post("/api/cover", content=image).json()["cover"]
    assert client.post(
        "/api/albums", json={"title": "Blue", "cover": key, "members": references(client)}
    ).is_success
    path = tmp_path / "backup"
    backups.backup(library, path)
    other = library.model_copy(update={"data_dir": tmp_path / "restored"})
    wrong = tmp_path / "other"
    wrong.mkdir()
    with pytest.raises(Conflict):
        backups.restore(other.model_copy(update={"library_dir": wrong}), path)
    backups.restore(other, path)
    with reader(other) as conn:
        assert conn.execute("SELECT cover FROM collections").fetchone()[0] == key
    assert (other.data_dir / "covers" / key).is_file()
    with pytest.raises(Conflict):
        backups.restore(other, path)


def test_naming_requires_explicit_provider(client, library):
    run_autopilot(library)
    album = client.get("/api/albums").json()[0]
    assert client.post(f"/api/albums/{album['id']}/suggest").status_code == 409


def test_suggest_sends_only_musical_labels(client, library, monkeypatch):
    from sonocrate import naming

    run_autopilot(library)
    album = client.get("/api/albums").json()[0]
    endpoint = f"/api/albums/{album['id']}/suggest"
    library.llm_base_url = "http://localhost:11434/v1"
    library.llm_model = "test"

    def suggest(url, **kwargs):
        assert url == "http://localhost:11434/v1/chat/completions"
        summary = json.loads(kwargs["json"]["messages"][1]["content"])
        assert set(summary[0]) == {
            "primary_genre",
            "vocal_status",
            "vocal_language",
            "energy_level",
            "vibe_tags_json",
        }
        return naming.httpx.Response(
            200,
            request=naming.httpx.Request("POST", url),
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"title": "After Hours", "description": "Instrumentals."}
                            )
                        }
                    }
                ]
            },
        )

    with monkeypatch.context() as patch:
        patch.setattr(naming.httpx, "post", suggest)
        assert client.post(endpoint).json()["title"] == "After Hours"
        library.offline = True
        assert client.post(endpoint).status_code == 409
    assert client.get("/api/albums").json()[0]["title"] == album["title"]


def test_tagged_copies_leave_original_bytes(library):
    import wave

    from mutagen.wave import WAVE

    path = library.library_dir / "A.wav"
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(bytes(32000))
    before = path.read_bytes()
    run_autopilot(library)
    with writer(library) as db:
        publish.publish(db, library, True, True)
    exported = next((library.library_dir / "_Releases/current").glob("*/*.wav"))
    assert str(WAVE(exported).tags["TRCK"]) == "1"
    assert str(WAVE(exported).tags["TIT2"]) == "A"
    assert path.read_bytes() == before
