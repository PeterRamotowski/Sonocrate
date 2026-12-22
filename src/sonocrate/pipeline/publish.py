"""Portable, versioned releases. Journal only the switch between complete releases."""

import json
import os
import shutil
from uuid import uuid4

from sonocrate.artwork import cover
from sonocrate.catalog import Conflict, verify
from sonocrate.pipeline.archive import rename_exclusive
from sonocrate.pipeline.exporter import clean, require_current, resume
from sonocrate.pipeline.paths import parent, stamp
from sonocrate.pipeline.scan import digest, matches

CURRENT = "_Releases/current"


def tag(path, album, track):
    from mutagen import File
    from mutagen.id3 import ID3, TALB, TIT2, TRCK
    from mutagen.mp4 import MP4

    audio = File(path)
    if audio is None:
        raise Conflict(f"Unsupported tag format for {path.name}. Publish without --tags.")
    if audio.tags is None:
        audio.add_tags()
    title, number = track["release_title"], track["position"]
    if isinstance(audio, MP4):
        audio["©nam"] = [title]
        audio["©alb"] = [album]
        audio["trkn"] = [(number, 0)]
    elif isinstance(audio.tags, ID3):
        for frame, value in ((TIT2, title), (TALB, album), (TRCK, str(number))):
            audio.tags.add(frame(encoding=3, text=[value]))
    else:
        audio["title"] = [title]
        audio["album"] = [album]
        audio["tracknumber"] = [str(number)]
    audio.save()


def layout(conn):
    for i, album in enumerate(
        conn.execute("""SELECT a.*,c.cover FROM albums a
        LEFT JOIN collections c ON a.collection_id=c.id ORDER BY a.id"""),
        1,
    ):
        title = clean(album["title"])
        folder = f"{i:03d} - " + title.encode()[:190].decode(errors="ignore")
        rows = conn.execute(
            """SELECT t.*,c.release_title,x.position FROM album_tracks x
            JOIN tracks t ON t.id=x.track_id JOIN classifications c ON c.track_id=x.track_id
            WHERE x.album_id=? ORDER BY x.position""",
            (album["id"],),
        )
        tracks = []
        for t in rows:
            name = clean(t["release_title"]).encode()[:220].decode(errors="ignore")
            tracks.append((f"{t['position']:02d} - {name}{t['ext']}", t))
        yield folder, album, tracks


def previous(conn):
    row = conn.execute(
        """SELECT action FROM operations o JOIN exports e ON o.export_id=e.id
        WHERE e.state='applied' AND o.dst=? AND o.state='verified' ORDER BY e.rowid DESC LIMIT 1""",
        (CURRENT,),
    ).fetchone()
    if row:
        action = json.loads(row[0])
        return {"id": action["id"], "token": action["token"]}


def pointer(fd, name, expected):
    token = stamp(fd, name)
    if token is None:
        return False
    if not expected or token != expected["token"] or os.readlink(name, dir_fd=fd) != expected["id"]:
        raise Conflict(f"Unmanaged or changed release link {name}")
    return True


def check_current(root, old):
    try:
        with parent(root, CURRENT) as (fd, name):
            if pointer(fd, name, old):
                return
    except FileNotFoundError:
        pass
    if old:
        raise Conflict("The current release link is missing.")


def write_release(root, directory, albums, data, tags):
    files = {}
    for folder, album, tracks in albums:
        target = directory / folder
        target.mkdir()
        (target / "cover.jpg").write_bytes(cover(data, album["title"], album["cover"] or "auto"))
        playlist = ["#EXTM3U"]
        for name, track in tracks:
            src = root / track["rel_path"]
            if not matches(src, track["digest"], track["sidecar_digest"]):
                raise Conflict(f"Recording changed: {src}")
            dest = target / name
            with src.open("rb") as source, dest.open("xb") as out:
                shutil.copyfileobj(source, out)
            if digest(dest) != track["digest"]:
                raise Conflict("Copy failed verification")
            if tags:
                tag(dest, album["title"], track)
            playlist.append(name)
        (target / "album.m3u8").write_text("\n".join(playlist) + "\n", encoding="utf-8")
        for path in target.iterdir():
            files[str(path.relative_to(directory))] = digest(path)
            with path.open("rb") as f:
                os.fsync(f.fileno())
        with parent(directory, folder + "/cover.jpg") as (fd, _):
            os.fsync(fd)
    with parent(directory, "manifest") as (fd, _):
        os.fsync(fd)
    return files


def publish(conn, settings, apply=False, tags=False):
    key = verify(conn, settings)
    run = require_current(conn, settings)
    root = settings.library_dir.resolve()
    old = previous(conn)
    check_current(root, old)
    albums = list(layout(conn))
    result = {
        "dry_run": not apply,
        "tags": tags,
        "current": old and old["id"],
        "plan": [
            {
                "album": folder,
                "tracks": [{"src": t["rel_path"], "copy": name} for name, t in tracks],
            }
            for folder, _, tracks in albums
        ],
    }
    if not albums or not apply:
        return result
    eid = uuid4().hex
    with parent(root, CURRENT, create=True) as (fd, _):
        # A partial release is never selected. It can be inspected after a crash.
        os.mkdir(eid, dir_fd=fd)
        files = write_release(root, root / "_Releases" / eid, albums, settings.data_dir, tags)
        stage = ".next-" + eid
        os.symlink(eid, stage, dir_fd=fd)
        os.fsync(fd)
        action = {
            "op": "publish",
            "id": eid,
            "token": stamp(fd, stage),
            "previous": old,
            "files": files,
        }
    with conn:
        conn.execute(
            "INSERT INTO exports(id,identity,run_id,state) VALUES(?,?,?,'applying')",
            (eid, key, run),
        )
        conn.execute(
            "INSERT INTO operations(export_id,seq,action,dst,state) VALUES(?,0,?,?,'planned')",
            (eid, json.dumps(action), CURRENT),
        )
    return result | resume(conn, settings)


def verify_release(root, action):
    folder = root / "_Releases" / action["id"]
    for rel, expected in action["files"].items():
        path = folder / rel
        if (
            not path.is_relative_to(folder)
            or ".." in path.parts
            or path.resolve() != path
            or not path.is_file()
            or digest(path) != expected
        ):
            raise Conflict(f"Release file changed: {rel}")


def resume_publish(conn, settings, row, reverse):
    action = json.loads(row["action"])
    root = settings.library_dir.resolve()
    eid = row["export_id"]
    old = action["previous"]
    target = old if reverse else action
    if target:
        saved = conn.execute(
            "SELECT action FROM operations WHERE export_id=? AND seq=0", (target["id"],)
        ).fetchone()
        if not saved:
            raise Conflict("Missing release record")
        verify_release(root, json.loads(saved[0]))
    with parent(root, CURRENT) as (fd, name):
        stage = ".next-" + eid
        prior = ".prior-" + eid
        src, dst = (action, old) if reverse else (old, action)
        out, incoming = (stage, prior) if reverse else (prior, stage)
        current = stamp(fd, name)
        if current and src and current == src["token"]:
            pointer(fd, name, src)
            if dst and not pointer(fd, incoming, dst):
                raise Conflict("Missing staged release link")
            rename_exclusive(fd, name, fd, out)
            current = None
        if src and not pointer(fd, out, src):
            raise Conflict("Missing previous release link")
        if dst and not current:
            if not pointer(fd, incoming, dst):
                raise Conflict("Missing release link")
            rename_exclusive(fd, incoming, fd, name)
        if bool(dst) != pointer(fd, name, dst):
            raise Conflict("Release switch failed")
    with conn:
        conn.execute(
            "UPDATE operations SET state=? WHERE export_id=?",
            ("reversed" if reverse else "verified", eid),
        )
        conn.execute(
            "UPDATE exports SET state=? WHERE id=?", ("reverted" if reverse else "applied", eid)
        )
    return {"export_id": eid, "reverted" if reverse else "applied": 1}
