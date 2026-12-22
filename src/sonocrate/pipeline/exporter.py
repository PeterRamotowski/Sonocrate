"""Create-only album exports. Recording and sidecar moves remain review-only."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from sonocrate.catalog import Conflict, compatible, guarded, latest, pending, verify
from sonocrate.config import Settings
from sonocrate.pipeline.paths import parent, stamp
from sonocrate.pipeline.scan import check_snapshot, matches


@dataclass
class Action:
    op: str
    dst: str
    reason: str
    src: str = ""
    content: str = ""
    digest: str = ""
    metadata: str = ""
    status: str = "create"

    def preview(self):
        return {
            "op": self.op,
            "src": self.src,
            "dst": self.dst,
            "status": self.status,
            "reason": self.reason,
        }


def directory(root, dst, create=False):
    path = Path(dst)
    if path.parts[:1] != ("_Albums",) or len(path.parts) != 3:
        raise Conflict(f"Unsafe album destination {dst}")
    return parent(root, dst, create)


def correct(fd, name, a):
    mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
    if a.op == "symlink":
        return stat.S_ISLNK(mode) and os.readlink(name, dir_fd=fd) == a.content
    if not stat.S_ISREG(mode):
        return False
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as f:
        return f.read(len(a.content.encode()) + 1) == a.content.encode()


def inspect_destination(conn, root, a):
    try:
        with directory(root, a.dst) as (fd, name):
            current = stamp(fd, name)
            if not current:
                return
            owned = conn.execute(
                "SELECT 1 FROM operations WHERE dst=? AND stamp=? AND state='verified'",
                (a.dst, current),
            ).fetchone()
            if owned and correct(fd, name, a):
                a.status, a.reason = "skip", "Already exported"
            else:
                a.status, a.reason = "conflict", "Occupied or modified destination"
    except FileNotFoundError:
        return
    except (OSError, Conflict) as exc:
        a.status, a.reason = "conflict", str(exc)


def review(conn):
    for row in conn.execute(
        "SELECT rel_path, review_reason FROM tracks WHERE available AND review_reason IS NOT NULL"
    ):
        yield Action("review", "", row["review_reason"], row["rel_path"], status="review")
    rows = conn.execute("""
        SELECT t.rel_path,t.sidecar_rel_path,s.relationship,s.similarity,s.status,
            m.rel_path retained,p.acoustic_sim,p.master_track_id,master.rel_path encoding_master
        FROM similarity_clusters s JOIN tracks t ON t.id=s.track_id
        LEFT JOIN tracks m ON m.id=s.related_id
        LEFT JOIN format_pairs p ON p.lossy_track_id=t.id
        LEFT JOIN tracks master ON master.id=p.master_track_id
        WHERE s.relationship IS NOT NULL OR p.master_track_id IS NOT NULL ORDER BY t.id
    """)
    for row in rows:
        src = row["rel_path"]
        if row["status"] == "rejected":
            yield Action("exclude", "", "Manual exclusion", src, status="skip")
            continue
        if row["master_track_id"]:
            yield Action(
                "compare",
                "",
                "Alternate encoding candidate. Compare with "
                f"{row['encoding_master']} (minimum waveform correlation {row['acoustic_sim']:.4f})",
                src,
                status="review",
            )
        elif row["retained"]:
            yield Action(
                "compare",
                "",
                f"{row['relationship']}. Compare with {row['retained']}",
                src,
                status="review",
            )
        side = row["sidecar_rel_path"]
        if side and row["status"] == "review":
            count = conn.execute(
                "SELECT count(*) FROM tracks WHERE sidecar_rel_path=? AND available", (side,)
            ).fetchone()[0]
            yield Action(
                "sidecar",
                "",
                "Shared sidecar" if count > 1 else "Recording stays in place",
                side,
                status="skip",
            )


def clean(value):
    return "".join("-" if c in "/\\" or ord(c) < 32 else c for c in value)


def plan(conn, root):
    yield from review(conn)
    for i, album in enumerate(conn.execute("SELECT * FROM albums ORDER BY id"), 1):
        slug = clean(album["slug"])
        folder = Path("_Albums") / f"{i:03d}_{slug}"
        lines = ["#EXTM3U", f"#PLAYLIST:{clean(album['title'])}"]
        for t in conn.execute(
            """SELECT t.*,c.release_title,a.position FROM album_tracks a
            JOIN tracks t ON a.track_id=t.id JOIN classifications c ON c.track_id=t.id
            WHERE album_id=? ORDER BY position""",
            (album["id"],),
        ):
            title = clean(t["release_title"] or t["stem"])
            short_title = title.encode()[:230].decode(errors="ignore")
            name = f"{t['position']:02d} - {short_title}{t['ext']}"
            lines.extend([f"#EXTINF:{round(t['duration_sec'] or 0)},{title}", name])
            a = Action(
                "symlink",
                str(folder / name),
                "Selected album track",
                t["rel_path"],
                os.path.relpath(root / t["rel_path"], root / folder),
                t["digest"],
                t["sidecar_digest"],
            )
            inspect_destination(conn, root, a)
            yield a
        a = Action(
            "write", str(folder / f"{slug}.m3u8"), "Album playlist", content="\n".join(lines) + "\n"
        )
        inspect_destination(conn, root, a)
        yield a


def require_current(conn, settings, *, recovering=False):
    run = latest(conn)
    if (
        not run
        or run["state"] != "complete"
        or (not recovering and run["settings"]["preset"] != settings.preset)
        or run["settings"].get("search", "exact") != settings.search
        or run["settings"].get("device", "cpu") != settings.device
        or not compatible(run["settings"])
        or run["settings"]["skip_dirs"] != list(settings.skip_dirs)
    ):
        raise Conflict("No current complete run for these settings. Run the pipeline first.")
    check_snapshot(conn, settings)
    return run["id"]


def run_export(conn: sqlite3.Connection, settings: Settings, dry_run=True):
    with guarded(conn, settings) as locked:
        return export_locked(locked, settings, dry_run)


def export_locked(conn, settings, dry_run=True):
    key = verify(conn, settings)
    run_id = require_current(conn, settings)
    actions = list(plan(conn, settings.library_dir.resolve()))
    todo = [a for a in actions if a.status == "create"]
    result = {
        "dry_run": dry_run,
        "actions": len(todo),
        "plan": [a.preview() for a in actions],
        "conflicts": sum(a.status == "conflict" for a in actions),
    }
    if dry_run or result["conflicts"] or not any(a.op in ("symlink", "write") for a in actions):
        return result | {"applied": 0}
    eid = uuid4().hex
    with conn:
        conn.execute(
            "INSERT INTO exports(id,identity,run_id,state) VALUES(?,?,?,'applying')",
            (eid, key, run_id),
        )
        conn.executemany(
            "INSERT INTO operations(export_id,seq,action,dst,state) VALUES(?,?,?,?,?)",
            [
                (
                    eid,
                    i,
                    json.dumps(asdict(a)),
                    a.dst,
                    "planned" if a.status == "create" else a.status,
                )
                for i, a in enumerate(actions)
            ],
        )
    return result | resume(conn, settings)


def resume(conn, settings, undo=False):
    key = verify(conn, settings)
    job = pending(conn)
    if not job and undo:
        job = conn.execute(
            "SELECT * FROM exports WHERE state='applied' ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    if not job:
        legacy = conn.execute("SELECT count(*) FROM export_manifests WHERE applied").fetchone()[0]
        return {"reverted": 0, "legacy_manual_review": legacy}
    if job["identity"] != key:
        raise Conflict("Export belongs to another library")
    eid = job["id"]
    reverse = undo or job["state"] == "undoing"
    if reverse:
        with conn:
            conn.execute("UPDATE exports SET state='undoing' WHERE id=?", (eid,))

    root = settings.library_dir.resolve()
    rows = conn.execute(
        "SELECT * FROM operations WHERE export_id=? ORDER BY seq", (eid,)
    ).fetchall()
    if rows and json.loads(rows[0]["action"])["op"] == "publish":
        from sonocrate.pipeline.publish import resume_publish

        return resume_publish(conn, settings, rows[0], reverse)
    if rows and json.loads(rows[0]["action"])["op"] == "archive":
        from sonocrate.pipeline.archive import resume_archive

        return resume_archive(conn, settings, rows, reverse)
    if reverse:
        preflight_album_undo(root, rows)
    elif require_current(conn, settings, recovering=True) != job["run_id"]:
        raise Conflict("Run changed. Undo interrupted export.")
    changed = 0
    for row in reversed(rows) if reverse else rows:
        a = Action(**json.loads(row["action"]))
        if row["state"] in ("reversed", "review"):
            continue
        if row["state"] == "skip":
            if not reverse and a.op in ("symlink", "write"):
                a.status = "create"
                inspect_destination(conn, root, a)
                if a.status != "skip":
                    raise Conflict(f"Earlier output changed: {a.dst}")
            continue
        if a.op not in ("symlink", "write"):
            raise Conflict("Unsupported journal operation. Manual review required.")
        if verify(conn, settings) != key:
            raise Conflict("Library changed")
        if not reverse and a.src and not matches(root / a.src, a.digest, a.metadata):
            raise Conflict(f"Changed source {a.src}")
        if reverse and row["state"] == "planned":
            record(conn, row, "reversed", None)
            continue
        try:
            with directory(root, a.dst, create=not reverse) as (fd, name):
                changed += reconcile_file(conn, row, a, fd, name, reverse)
        except FileNotFoundError:
            if not reverse:
                raise
            record(conn, row, "reversed", None)
    with conn:
        conn.execute(
            "UPDATE exports SET state=? WHERE id=?", ("reverted" if reverse else "applied", eid)
        )
    return {"export_id": eid, "reverted" if reverse else "applied": changed}


def record(conn, row, state, token):
    with conn:
        conn.execute(
            "UPDATE operations SET state=?,stamp=? WHERE export_id=? AND seq=?",
            (state, token, row["export_id"], row["seq"]),
        )


def verified_entries(row, a, fd, name):
    """Check published and staged entries without changing either one."""
    temp = row["temp"] or f".sonocrate-{row['export_id']}-{row['seq']}"
    if not temp.startswith(".sonocrate-") or "/" in temp:
        raise Conflict("Invalid staging path")
    token = row["stamp"]
    current = stamp(fd, name)
    staged = stamp(fd, temp)
    if current and (current != token or not correct(fd, name, a)):
        raise Conflict(f"Unverified destination {a.dst}")
    if staged and token and (staged != token or not correct(fd, temp, a)):
        raise Conflict(f"Inspect unverified temporary file {temp}")
    return temp, current, staged


def preflight_album_undo(root, rows):
    """Reject modified outputs before removing the first file in an album set."""
    for row in rows:
        if row["state"] not in ("verified", "staged"):
            continue
        action = Action(**json.loads(row["action"]))
        try:
            with directory(root, action.dst) as (fd, name):
                verified_entries(row, action, fd, name)
        except FileNotFoundError:
            continue


def reconcile_file(conn, row, a, fd, name, reverse):
    # Recheck at the point of mutation, even after a successful preflight.
    token = row["stamp"]
    temp, current, staged = verified_entries(row, a, fd, name)
    if staged and not token:
        # A crash before recording the inode leaves no proof of ownership.
        # Preserve the orphan and select another journaled staging name.
        temp = f".sonocrate-{uuid4().hex}"
        with conn:
            conn.execute(
                "UPDATE operations SET temp=? WHERE export_id=? AND seq=?",
                (temp, row["export_id"], row["seq"]),
            )
        staged = None
    if reverse:
        if (staged and stamp(fd, temp) != token) or (current and stamp(fd, name) != token):
            raise Conflict(f"Destination changed: {a.dst}")
        if current:
            os.unlink(name, dir_fd=fd)
        if staged:
            os.unlink(temp, dir_fd=fd)
        os.fsync(fd)
        record(conn, row, "reversed", token)
        return int(bool(current))
    if not current:
        if not staged:
            if a.op == "symlink":
                os.symlink(a.content, temp, dir_fd=fd)
            else:
                with os.fdopen(
                    os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644, dir_fd=fd), "wb"
                ) as f:
                    f.write(a.content.encode())
                    f.flush()
                    os.fsync(f.fileno())
            token = stamp(fd, temp)
            os.fsync(fd)
            record(conn, row, "staged", token)
        os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    if stamp(fd, name) != token or not correct(fd, name, a):
        raise Conflict(f"Verification failed {a.dst}")
    if stamp(fd, temp) == token:
        os.unlink(temp, dir_fd=fd)
    os.fsync(fd)
    record(conn, row, "verified", token)
    return int(not current)


def run_undo(conn, settings):
    with guarded(conn, settings, recovery=True) as locked:
        return resume(locked, settings, undo=True)
