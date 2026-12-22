"""Explicit, single-recording archive. The normal pipeline never calls this planner."""

import ctypes
import errno
import hashlib
import json
import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from sonocrate.catalog import Conflict, invalidate, verify
from sonocrate.pipeline.paths import parent, stamp
from sonocrate.pipeline.scan import AUDIO_EXTS, matches, sidecar_candidates, sidecars


@dataclass(frozen=True)
class Move:
    src: str
    dst: str
    digest: str
    token: str
    reason: str
    retained: str
    retained_digest: str
    retained_metadata: str
    op: str = "archive"


def inspect(fd, name, expected):
    token = stamp(fd, name)
    if token is None:
        return None
    if not stat.S_ISREG(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
        raise Conflict(f"Expected regular file: {name}")
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise Conflict(f"Content changed: {name}")
    if stamp(fd, name) != token:
        raise Conflict(f"File changed: {name}")
    return token


def rename_exclusive(src_fd, src, dst_fd, dst):
    # Linux RENAME_NOREPLACE prevents a concurrent destination from being overwritten.
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise Conflict("Archiving requires renameat2 support")
    if libc.renameat2(src_fd, os.fsencode(src), dst_fd, os.fsencode(dst), 1):
        err = ctypes.get_errno()
        if err == errno.EXDEV:
            raise Conflict("Archiving requires the same filesystem. Use undo to cancel.") from None
        raise OSError(err, os.strerror(err), dst)
    os.fsync(dst_fd)
    os.fsync(src_fd)


def shared_sidecar(root: Path, audio: str, sidecar: str) -> bool:
    """Check current siblings, including arrivals since a crash or the last scan."""
    src = root / audio
    side = root / sidecar
    if (
        src.parent.resolve() != src.parent
        or side.parent != src.parent
        or side not in sidecar_candidates(src)
    ):
        raise Conflict(f"Unsafe sidecar path: {sidecar}")
    return any(
        sibling != src
        and sibling.suffix.lower() in AUDIO_EXTS
        and side in sidecar_candidates(sibling)
        for sibling in src.parent.iterdir()
    )


def archive(conn, settings, source: str, apply: bool):
    from sonocrate.pipeline.exporter import require_current

    identity = verify(conn, settings)
    run = require_current(conn, settings)
    root = settings.library_dir.resolve()
    row = conn.execute(
        """SELECT t.*,m.rel_path retained,m.digest retained_digest,
        m.sidecar_digest retained_metadata,p.master_track_id FROM tracks t
        JOIN similarity_clusters s ON s.track_id=t.id
        JOIN tracks m ON m.id=s.related_id
        JOIN similarity_clusters w ON w.track_id=m.id AND w.status='winner'
        LEFT JOIN format_pairs p ON p.lossy_track_id=t.id AND p.master_track_id=m.id
        WHERE t.rel_path=? AND t.available AND m.available AND s.status='review'""",
        (source,),
    ).fetchone()
    if not row or (row["digest"] != row["retained_digest"] and not row["master_track_id"]):
        raise Conflict(
            "Only reviewed exact copies and matched alternate encodings with a retained winner are eligible."
        )
    for previous in conn.execute("SELECT action FROM operations WHERE state='verified'"):
        action = json.loads(previous[0])
        if action["op"] == "symlink" and action["src"] == source:
            raise Conflict("Undo the album export linking this file before archiving it.")
    exact = row["digest"] == row["retained_digest"]
    folder = "_Quarantine/exact" if exact else "_MP3_Archive"
    inputs = [(source, row["digest"], "Byte-identical copy" if exact else "Alternate encoding")]
    skipped = []
    candidates = json.loads(row["sidecar_digest"])
    for filename, digest in candidates.items():
        side = Path(source).with_name(filename)
        if str(side) != row["sidecar_rel_path"]:
            skipped.append({"src": str(side), "reason": "Ambiguous sidecar"})
            continue
        if shared_sidecar(root, source, str(side)):
            skipped.append({"src": str(side), "reason": "Shared sidecar"})
        else:
            inputs.append((str(side), digest, "Exclusively owned sidecar"))
    moves = []
    conflicts = []
    for src, digest, reason in inputs:
        dst = f"{folder}/{src}"
        with parent(root, src) as (fd, name):
            token = inspect(fd, name, digest)
            if not token:
                raise Conflict(f"Missing source {src}")
        try:
            with parent(root, dst) as (fd, name):
                if stamp(fd, name):
                    conflicts.append(f"Occupied destination {dst}")
        except FileNotFoundError:
            pass
        except OSError as exc:
            conflicts.append(f"Unsafe destination {dst}: {exc}")
        moves.append(
            Move(
                src,
                dst,
                digest,
                token,
                reason,
                row["retained"],
                row["retained_digest"],
                row["retained_metadata"],
            )
        )
    result = {
        "dry_run": not apply,
        "retained": row["retained"],
        "skipped": skipped,
        "conflicts": conflicts,
        "plan": [{"src": m.src, "dst": m.dst, "reason": m.reason} for m in moves],
    }
    if not apply or conflicts:
        return result
    eid = uuid4().hex
    with conn:
        conn.execute(
            "INSERT INTO exports(id,identity,run_id,state) VALUES(?,?,?,'applying')",
            (eid, identity, run),
        )
        conn.executemany(
            "INSERT INTO operations(export_id,seq,action,dst,state) VALUES(?,?,?,?,'planned')",
            [(eid, i, json.dumps(asdict(m)), m.dst) for i, m in enumerate(moves)],
        )
    from sonocrate.pipeline.exporter import resume

    return result | resume(conn, settings)


def reconcile(root, move, reverse):
    src, dst = move.src, move.dst
    if dst not in (f"_Quarantine/exact/{src}", f"_MP3_Archive/{src}") or move.op != "archive":
        raise Conflict("Invalid archive destination")
    if reverse:
        src, dst = dst, src
    with parent(root, dst, create=True) as (out_fd, out_name):
        existing = inspect(out_fd, out_name, move.digest)
        if existing:
            if existing != move.token or os.path.lexists(root / src):
                raise Conflict(f"Occupied destination {dst}")
            return
        with parent(root, src) as (in_fd, in_name):
            if inspect(in_fd, in_name, move.digest) != move.token:
                raise Conflict(f"Missing or replaced source {src}")
            rename_exclusive(in_fd, in_name, out_fd, out_name)
        if inspect(out_fd, out_name, move.digest) != move.token:
            raise Conflict(f"Archive verification failed: {dst}")


def preflight_undo(root: Path, rows) -> set[int]:
    """Check all restore paths before separating a recording from its sidecar."""
    untouched = set()
    for row in rows:
        if row["state"] in ("planned", "reversed"):
            untouched.add(row["seq"])
            continue
        move = Move(**json.loads(row["action"]))
        try:
            with parent(root, move.src) as (fd, name):
                source = inspect(fd, name, move.digest)
        except FileNotFoundError:
            source = None
        if source:
            if source != move.token:
                raise Conflict(f"Occupied restore path {move.src}")
            if row["state"] == "moving":
                # Atomic rename never removed this source. Leave any collision alone.
                untouched.add(row["seq"])
            elif os.path.lexists(root / move.dst):
                raise Conflict(f"Both paths occupied for {move.src}")
        else:
            with parent(root, move.dst) as (fd, name):
                if inspect(fd, name, move.digest) != move.token:
                    raise Conflict(f"Missing or replaced archive file {move.dst}")
    return untouched


def resume_archive(conn, settings, rows, reverse):
    root = settings.library_dir.resolve()
    eid = rows[0]["export_id"]
    audio = Move(**json.loads(rows[0]["action"]))
    untouched = preflight_undo(root, rows) if reverse else set()
    changed = 0
    if not reverse:
        from sonocrate.models import analysis_version

        run = conn.execute(
            "SELECT settings FROM runs JOIN exports ON exports.run_id=runs.id WHERE exports.id=?",
            (eid,),
        ).fetchone()
        if not run or json.loads(run[0])["version"] != analysis_version():
            raise Conflict("Matching rules changed. Undo the interrupted archive and run again.")
    for row in reversed(rows) if reverse else rows:
        verify(conn, settings)
        move = Move(**json.loads(row["action"]))
        if row["state"] == "reversed":
            continue
        if not reverse:
            if not matches(root / move.retained, move.retained_digest, move.retained_metadata):
                raise Conflict(f"Retained recording changed: {move.retained}. Use undo.")
            if row["seq"] > 0 and shared_sidecar(root, audio.src, move.src):
                raise Conflict(f"Sidecar now shared: {move.src}. Use undo.")
            if row["seq"] == 0 and row["state"] in ("planned", "moving"):
                expected = conn.execute(
                    "SELECT sidecar_digest FROM tracks WHERE rel_path=?", (audio.src,)
                ).fetchone()[0]
                if sidecars(root / audio.src) != expected:
                    raise Conflict("Sidecar changed. Use undo.")
        # Persist intent before rename. Planned rows have never touched the filesystem.
        if row["seq"] not in untouched:
            if row["state"] == "planned":
                with conn:
                    conn.execute(
                        "UPDATE operations SET state='moving' WHERE export_id=? AND seq=?",
                        (eid, row["seq"]),
                    )
            reconcile(root, move, reverse)
            changed += 1
        with conn:
            conn.execute(
                "UPDATE operations SET state=? WHERE export_id=? AND seq=?",
                ("reversed" if reverse else "verified", eid, row["seq"]),
            )
    with conn:
        invalidate(conn)
        conn.execute(
            "UPDATE tracks SET available=?,current_path=? WHERE rel_path=? AND digest=?",
            (int(reverse), audio.src if reverse else audio.dst, audio.src, audio.digest),
        )
        conn.execute(
            "UPDATE exports SET state=? WHERE id=?", ("reverted" if reverse else "applied", eid)
        )
    return {"export_id": eid, "reverted" if reverse else "applied": changed}
