"""Local catalog, audio review and preview jobs."""

import json
import logging
from contextlib import ExitStack
from ipaddress import ip_address
from pathlib import Path
from secrets import compare_digest
from typing import Annotated, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, ConfigDict, Field

from sonocrate import __version__
from sonocrate.artwork import cover, import_art
from sonocrate.catalog import (
    Conflict,
    invalidate,
    pending,
    reader,
    reserve,
    run_status,
    session,
    writer,
)
from sonocrate.collections import AlbumEdit, Filters, TrackRef, save_album
from sonocrate.config import Settings
from sonocrate.naming import suggest
from sonocrate.pipeline.runner import run_autopilot
from sonocrate.pipeline.scan import digest
from sonocrate.web.library import SORTS, VIEWS, album_list, comparison_options, page


def _settings():
    return Settings()


auth = Depends(HTTPBasic(auto_error=False))


def authorize(
    request: Request,
    credentials: HTTPBasicCredentials | None = auth,
):
    password = _settings().web_password
    if password:
        if (
            not credentials
            or credentials.username != "sonocrate"
            or not compare_digest(credentials.password.encode(), password.encode())
        ):
            raise HTTPException(
                401, "Authentication required", headers={"WWW-Authenticate": "Basic"}
            )
    else:
        host = request.client.host if request.client else ""
        try:
            local = ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local or request.url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise HTTPException(403, "Remote access requires authentication")
    if (
        request.method == "POST"
        and request.headers.get("origin")
        and request.headers["origin"] != str(request.base_url).rstrip("/")
    ):
        raise HTTPException(403, "Cross-origin request denied")


app = FastAPI(
    title="Sonocrate",
    version=__version__,
    dependencies=[Depends(authorize)],
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.exception_handler(Conflict)
async def conflict(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.get("/", response_class=HTMLResponse)
def index():
    return Path(__file__).with_name("index.html").read_text()


@app.get("/api/status")
def status():
    s = _settings()
    with reader(s) as conn:
        counts = {
            "tracks": conn.execute("SELECT COUNT(*) FROM tracks WHERE available").fetchone()[0],
            "analyzed": conn.execute(
                "SELECT COUNT(*) FROM audio_features JOIN tracks ON track_id=id WHERE available AND error IS NULL AND probe_error IS NULL"
            ).fetchone()[0],
            "albums": conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0],
            "legacy_manual_review": conn.execute(
                "SELECT count(*) FROM export_manifests WHERE applied"
            ).fetchone()[0],
            "platforms": dict(
                conn.execute(
                    "SELECT source_platform,count(*) FROM tracks WHERE available GROUP BY source_platform"
                )
            ),
        }
        return {
            "version": __version__,
            "library_dir": str(s.library_dir),
            "preset": s.preset,
            "counts": counts,
            "run": run_status(conn, s),
            "recovery_required": bool(pending(conn)),
            "naming": s.llm_enabled and not s.offline,
        }


def preview(s, stack):
    with stack, session(s) as conn:
        try:
            run_autopilot(s, locked=conn)
        except Exception:
            # The runner has persisted the stage and error for the status endpoint.
            logging.getLogger(__name__).exception("Preview failed")


@app.post("/api/run")
def trigger_autopilot(background_tasks: BackgroundTasks):
    s = _settings()
    with ExitStack() as stack:
        stack.enter_context(reserve(s))
        with session(s):
            pass
        background_tasks.add_task(preview, s, stack.pop_all())
    return {"status": "started", "preset": s.preset, "dry_run": True}


@app.get("/api/albums")
def albums():
    with reader(_settings()) as conn:
        return album_list(conn)


@app.get("/api/tracks")
def tracks(
    filters: Annotated[Filters, Depends()],
    view: str = "library",
    sort: str = "path",
    limit: int = Query(40, ge=1, le=100),
    offset: int = Query(0, ge=0),
    family: int | None = None,
    paged: bool = False,
):
    if view not in VIEWS or sort not in SORTS:
        raise HTTPException(422, "Unknown view or sort order")
    with reader(_settings()) as conn:
        result = page(conn, filters, view, sort, limit, offset, family)
        return result if paged else result["items"]


@app.get("/api/compare/{track_id}")
def compare(track_id: int):
    with reader(_settings()) as conn:
        return comparison_options(conn, track_id)


@app.get("/api/history")
def history(offset: int = Query(0, ge=0)):
    with reader(_settings()) as conn:
        return [
            dict(r)
            for r in conn.execute(
                """SELECT e.id,e.created,e.state,e.run_id,
            (SELECT json_extract(action,'$.op') FROM operations WHERE export_id=e.id AND seq=0) kind,
            (SELECT count(*) FROM operations WHERE export_id=e.id AND state IN ('verified','reversed')) files,
            (SELECT json_extract(action,'$.src') FROM operations WHERE export_id=e.id AND seq=0) source
            FROM exports e ORDER BY e.rowid DESC LIMIT 40 OFFSET ?""",
                (offset,),
            )
        ]


def recording(conn, s, track_id):
    r = conn.execute(
        "SELECT current_path,digest FROM tracks WHERE id=? AND available", (track_id,)
    ).fetchone()
    if not r:
        raise HTTPException(404, "Track unavailable")
    root = s.library_dir.resolve()
    path = root / r["current_path"]
    if (
        path.resolve() != path
        or not path.is_relative_to(root)
        or not path.is_file()
        or digest(path) != r["digest"]
    ):
        raise Conflict("Recording changed. Rescan first.")
    return path, r["digest"]


@app.post("/api/tracks/{track_id}")
def decide(track_id: int, choice: Literal["winner", "rejected", "auto"], version: str):
    s = _settings()
    with writer(s) as conn, conn:
        _, current = recording(conn, s, track_id)
        if current != version:
            raise Conflict("Recording changed. Refresh first.")
        conn.execute("DELETE FROM decisions WHERE track_id=?", (track_id,))
        if choice != "auto":
            conn.execute("INSERT INTO decisions VALUES(?,?,?)", (track_id, current, choice))
        invalidate(conn)
    return {"choice": choice}


@app.get("/api/audio/{track_id}")
def stream_audio(track_id: int):
    s = _settings()
    with reader(s) as conn:
        path, _ = recording(conn, s, track_id)
        return FileResponse(path)


class BulkChoice(BaseModel):
    choice: Literal["winner", "rejected", "auto"]
    tracks: list[TrackRef] = Field(min_length=1, max_length=500)


@app.post("/api/choices")
def choices(request: BulkChoice):
    s = _settings()
    with writer(s) as conn, conn:
        for t in request.tracks:
            _, current = recording(conn, s, t.id)
            if current != t.digest:
                raise Conflict("Recording changed. Refresh first.")
            conn.execute("DELETE FROM decisions WHERE track_id=?", (t.id,))
            if request.choice != "auto":
                conn.execute("INSERT INTO decisions VALUES(?,?,?)", (t.id, current, request.choice))
        invalidate(conn)
    return {"updated": len(request.tracks)}


class Correction(TrackRef):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, str_max_length=180)
    genre: str = ""
    title: str = ""
    language: str = Field(default="", pattern=r"^([a-z]{2,3})?$")
    voice: Literal["", "vocal", "instrumental", "backing_chops"] = ""
    moods: list[str] = Field(default_factory=list, max_length=20)
    instruments: list[str] = Field(default_factory=list, max_length=20)


@app.post("/api/corrections")
def correct(edit: Correction):
    s = _settings()
    values = {k: v for k, v in edit.model_dump(exclude={"id", "digest"}).items() if v}
    with writer(s) as conn, conn:
        if recording(conn, s, edit.id)[1] != edit.digest:
            raise Conflict("Recording changed. Refresh first.")
        conn.execute("DELETE FROM corrections WHERE track_id=?", (edit.id,))
        if values:
            conn.execute(
                "INSERT INTO corrections VALUES(?,?,?)", (edit.id, edit.digest, json.dumps(values))
            )
        invalidate(conn)
    return values


@app.post("/api/albums")
def edit_album(edit: AlbumEdit):
    s = _settings()
    with writer(s) as conn, conn:
        cover(s.data_dir, edit.title, edit.cover)
        return {"id": save_album(conn, edit)}


@app.post("/api/albums/{key}/remove")
def remove(key: str, revision: int):
    with writer(_settings()) as conn, conn:
        if not conn.execute(
            "DELETE FROM collections WHERE id=? AND revision=?", (key, revision)
        ).rowcount:
            raise Conflict("Album changed. Refresh first.")
        invalidate(conn)
    return {"removed": key}


@app.get("/api/cover")
def artwork(title: str = Query(max_length=250), style: str = "auto"):
    return Response(cover(_settings().data_dir, title, style), media_type="image/jpeg")


@app.post("/api/cover")
async def upload(request: Request):
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > 8_000_000:
            raise HTTPException(413, "Choose a cover under 8 MB.")
    s = _settings()
    with writer(s):
        return {"cover": import_art(s.data_dir, bytes(payload))}


@app.post("/api/albums/{album_id}/suggest")
def suggestion(album_id: int):
    s = _settings()
    with reader(s) as conn:
        summary = [
            dict(r)
            for r in conn.execute(
                """SELECT c.primary_genre,c.vocal_status,c.vocal_language,
               c.energy_level,c.vibe_tags_json FROM classifications c JOIN album_tracks x ON x.track_id=c.track_id
               WHERE x.album_id=? ORDER BY x.position LIMIT 24""",
                (album_id,),
            )
        ]
    if not summary:
        raise Conflict("Run a preview before requesting a suggestion.")
    return suggest(s, json.dumps(summary))


@app.get("/assets/{name}")
def assets(name: Literal["library.css", "library.js", "player.js"]):
    return FileResponse(Path(__file__).with_name(name))


@app.get("/api/waveform/{track_id}")
def waveform(track_id: int):
    """Downsample to a bounded, seekable peak envelope for the review pane."""
    import subprocess

    import numpy as np

    s = _settings()
    with reader(s) as conn:
        path, _ = recording(conn, s, track_id)
        duration = conn.execute(
            "SELECT duration_sec FROM tracks WHERE id=?", (track_id,)
        ).fetchone()[0]
    # Stream PCM in fixed blocks to bound memory even for very long files.
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    peaks = np.zeros(256)
    samples = max(1, int(duration * 8000))
    pos = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        while chunk := proc.stdout.read(65536):
            pcm = np.frombuffer(chunk, dtype="<i2").astype(np.int32)
            bins = np.minimum(255, np.arange(pos, pos + len(pcm)) * 256 // samples)
            np.maximum.at(peaks, bins, abs(pcm))
            pos += len(pcm)
    if proc.returncode:
        raise Conflict("Waveform unavailable")
    return (1 + 60 * peaks / max(1, peaks.max())).astype(int).tolist()
