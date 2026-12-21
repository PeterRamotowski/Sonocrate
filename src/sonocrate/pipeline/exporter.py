"""Stage 6: Non-destructive export & instant undo (Docker-safe relative symlinks & .m3u8)."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from sonocrate.config import Settings


def _make_relative_symlink(target: Path, link_path: Path) -> None:
    """Create a relative symlink so it works identically inside Docker and on the host."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(target, start=link_path.parent)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(rel_target)


def run_export(conn: sqlite3.Connection, settings: Settings, dry_run: bool = False) -> dict[str, Any]:
    """Export _Albums/ (relative symlinks + relative .m3u8), _Quarantine/, and _MP3_Archive/.

    Writes a reversible JSON manifest to settings.manifests_dir so `sonocrate undo`
    can restore the exact pre-export state.
    """
    root = settings.library_dir.resolve()
    albums_dir = root / "_Albums"
    mp3_archive_dir = root / "_MP3_Archive"
    quarantine_dir = root / "_Quarantine" / "similar_takes"
    actions: list[dict[str, str]] = []

    # 1. Move verified lossy copies (MP3s with a lossless master) to _MP3_Archive/
    paired_lossy = conn.execute(
        """
        SELECT t.rel_path FROM format_pairs fp
        JOIN tracks t ON t.id = fp.lossy_track_id
        """
    ).fetchall()
    for row in paired_lossy:
        src = root / row["rel_path"]
        dst = mp3_archive_dir / row["rel_path"]
        if src.exists():
            actions.append({"op": "move", "src": row["rel_path"], "dst": str(dst.relative_to(root))})
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))

    # 2. Move quarantined similar takes to _Quarantine/similar_takes/
    quarantined = conn.execute(
        """
        SELECT t.rel_path FROM similarity_clusters s
        JOIN tracks t ON t.id = s.track_id
        WHERE s.status = 'quarantine'
        """
    ).fetchall()
    for row in quarantined:
        src = root / row["rel_path"]
        dst = quarantine_dir / row["rel_path"]
        if src.exists():
            actions.append({"op": "move", "src": row["rel_path"], "dst": str(dst.relative_to(root))})
            if not dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))

    # 3. Export curated albums as relative symlinks + relative .m3u8 playlists
    albums = conn.execute("SELECT * FROM albums ORDER BY id").fetchall()
    for idx, album in enumerate(albums, start=1):
        album_folder = albums_dir / f"{idx:03d}_{album['slug']}"
        tracks = conn.execute(
            """
            SELECT t.rel_path, t.ext, t.duration_sec, c.release_title, t.stem, at.position
            FROM album_tracks at
            JOIN tracks t ON t.id = at.track_id
            LEFT JOIN classifications c ON c.track_id = t.id
            WHERE at.album_id = ?
            ORDER BY at.position
            """,
            (album["id"],),
        ).fetchall()

        m3u_lines = ["#EXTM3U", f"#PLAYLIST:{album['title']}"]
        for tr in tracks:
            src = root / tr["rel_path"]
            title = (tr["release_title"] or tr["stem"]).replace("/", "-")
            link_name = f"{tr['position']:02d} - {title}{tr['ext']}"
            link_path = album_folder / link_name
            dur = int(round(tr["duration_sec"] or 0))
            m3u_lines.append(f"#EXTINF:{dur},{title}")
            m3u_lines.append(link_name)

            actions.append({"op": "symlink", "src": tr["rel_path"], "dst": str(link_path.relative_to(root))})
            if not dry_run and src.exists():
                _make_relative_symlink(src, link_path)

        playlist_path = album_folder / f"{album['slug']}.m3u8"
        actions.append({"op": "write", "dst": str(playlist_path.relative_to(root))})
        if not dry_run:
            album_folder.mkdir(parents=True, exist_ok=True)
            playlist_path.write_text("\n".join(m3u_lines) + "\n", encoding="utf-8")

    manifest_path = None
    if not dry_run and actions:
        ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        settings.manifests_dir.mkdir(parents=True, exist_ok=True)
        mpath = settings.manifests_dir / f"export_{ts}.json"
        mpath.write_text(json.dumps({"created_at": ts, "actions": actions}, indent=2), encoding="utf-8")
        conn.execute(
            "INSERT INTO export_manifests (created_at, manifest_path, applied) VALUES (?, ?, 1)",
            (ts, str(mpath)),
        )
        conn.commit()
        manifest_path = str(mpath)

    return {"dry_run": dry_run, "actions": len(actions), "manifest": manifest_path}


def run_undo(conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
    """Revert the most recent applied export manifest safely."""
    row = conn.execute(
        "SELECT * FROM export_manifests WHERE applied = 1 ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return {"reverted": 0, "message": "No applied export manifest found."}

    root = settings.library_dir.resolve()
    data = json.loads(Path(row["manifest_path"]).read_text(encoding="utf-8"))
    reverted = 0

    for act in reversed(data.get("actions", [])):
        op = act["op"]
        dst = root / act["dst"]
        if op in ("symlink", "write") and (dst.exists() or dst.is_symlink()):
            dst.unlink()
            reverted += 1
        elif op == "move" and dst.exists():
            src = root / act["src"]
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
            reverted += 1

    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn.execute("UPDATE export_manifests SET applied = 0, reverted_at = ? WHERE id = ?", (now, row["id"]))
    conn.commit()
    return {"reverted": reverted, "manifest": row["manifest_path"]}
