"""Saved album definitions remain independent of regenerated album rows."""

import json
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from sonocrate.catalog import Conflict, invalidate


class TrackRef(BaseModel):
    id: int
    digest: str


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_max_length=160)
    q: str = ""
    genre: str = ""
    language: str = ""
    mood: str = ""
    instrument: str = ""
    voice: str = ""

    def where(self):
        clauses = []
        params = []
        for column, value in [
            (
                "t.rel_path || ' ' || coalesce(c.release_title,t.source_title,'') || ' ' || coalesce(t.source_artist,'')",
                self.q,
            ),
            ("c.primary_genre", self.genre),
            ("c.vocal_language", self.language),
            ("c.vibe_tags_json", self.mood),
            ("c.instruments_summary_json", self.instrument),
            ("c.vocal_status", self.voice),
        ]:
            if value:
                clauses.append(f"instr(lower({column}),lower(?))>0")
                params.append(value)
        return " AND ".join(clauses) or "1", params


class AlbumEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str | None = None
    revision: int = 0
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=600)
    mode: Literal["locked", "smart"] = "locked"
    ordering: Literal["manual", "sequence", "energy", "tempo", "gems"] = "manual"
    members: list[TrackRef] = Field(default_factory=list, max_length=500)
    filters: Filters = Field(default_factory=Filters)
    cover: str = Field(default="auto", pattern=r"^(auto|jade|amber|indigo|[a-f0-9]{64})$")


def save_album(conn, edit):
    key = edit.id or uuid4().hex
    if edit.mode == "locked":
        if not edit.members or len({t.id for t in edit.members}) != len(edit.members):
            raise Conflict("Choose one or more distinct tracks.")
        for t in edit.members:
            if not conn.execute(
                "SELECT id FROM tracks WHERE id=? AND digest=? AND available", (t.id, t.digest)
            ).fetchone():
                raise Conflict("Recording changed. Refresh first.")
    elif edit.members:
        raise Conflict("Smart playlists use filters instead of a fixed track list.")
    values = (
        edit.title,
        edit.description,
        edit.mode,
        json.dumps([t.model_dump() for t in edit.members]),
        edit.filters.model_dump_json(),
        edit.ordering,
        edit.cover,
    )
    if edit.id:
        changed = conn.execute(
            """UPDATE collections SET title=?,description=?,mode=?,members=?,filters=?,ordering=?,cover=?,
                          revision=revision+1 WHERE id=? AND revision=?""",
            (*values, key, edit.revision),
        )
        if not changed.rowcount:
            raise Conflict("Album changed. Refresh first.")
    else:
        conn.execute(
            """INSERT INTO collections(title,description,mode,members,filters,ordering,cover,id)
            VALUES(?,?,?,?,?,?,?,?)""",
            (*values, key),
        )
    invalidate(conn)
    return key


def resolve(conn, album):
    if album["mode"] == "smart":
        where, params = Filters.model_validate_json(album["filters"]).where()
        return [
            r[0]
            for r in conn.execute(
                f"""SELECT t.id FROM tracks t JOIN classifications c ON c.track_id=t.id
            JOIN similarity_clusters s ON s.track_id=t.id WHERE t.available AND s.status='winner' AND {where}
            ORDER BY t.rel_path""",
                params,
            )
        ], []
    ids = []
    issues = []
    for ref in json.loads(album["members"]):
        row = conn.execute(
            """SELECT t.rel_path,t.available,t.digest,s.status FROM tracks t
            LEFT JOIN similarity_clusters s ON s.track_id=t.id WHERE t.id=?""",
            (ref["id"],),
        ).fetchone()
        if (
            not row
            or not row["available"]
            or row["digest"] != ref["digest"]
            or row["status"] != "winner"
        ):
            issues.append(row["rel_path"] if row else str(ref["id"]))
        else:
            ids.append(ref["id"])
    return ids, issues


def publish_collections(conn, rows):
    import numpy as np

    from sonocrate.pipeline.curate import sequence_album, write_tracks

    by_id = {r["id"]: r for r in rows}
    reserved = set()
    issues = {}
    count = 0
    for album in conn.execute("SELECT * FROM collections ORDER BY rowid"):
        ids, missing = resolve(conn, album)
        if missing or not ids:
            issues[album["id"]] = missing or ["No matching tracks"]
            continue
        tracks = [by_id[i] for i in ids]
        order = album["ordering"]
        if order == "sequence":
            # Bound the swap optimizer on large playlists.
            ordered = []
            for pos in range(0, len(tracks), 12):
                chunk = tracks[pos : pos + 12]
                vectors = np.stack([np.frombuffer(t["embedding"], dtype=np.float32) for t in chunk])
                ordered.extend(chunk[i] for i in sequence_album(chunk, vectors))
            tracks = ordered
        elif order != "manual":
            key = {"energy": "energy_level", "tempo": "bpm", "gems": "gem_score"}[order]
            tracks.sort(key=lambda t: t[key] or 0, reverse=order == "gems")
        if album["mode"] == "locked":
            reserved.update(ids)
        duration = sum(t["duration_sec"] or 0 for t in tracks)
        cur = conn.execute(
            """INSERT INTO albums(slug,title,format,concept_blurb,total_duration_sec,collection_id)
            VALUES(?,?,?,?,?,?)""",
            (
                "Saved_" + album["id"],
                album["title"],
                album["mode"].title(),
                album["description"],
                duration,
                album["id"],
            ),
        )
        write_tracks(conn, cur.lastrowid, tracks)
        count += 1
    return reserved, issues, count
