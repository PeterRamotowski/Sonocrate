"""Local catalog, audio review and preview jobs."""

import logging
from contextlib import ExitStack
from ipaddress import ip_address
from pathlib import Path
from secrets import compare_digest
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from sonocrate import __version__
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
from sonocrate.config import Settings
from sonocrate.pipeline.runner import run_autopilot
from sonocrate.pipeline.scan import digest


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
        return [dict(r) for r in conn.execute("SELECT * FROM albums ORDER BY id")]


@app.get("/api/tracks")
def tracks():
    with reader(_settings()) as conn:
        return [
            dict(r)
            for r in conn.execute("""
        SELECT t.id,t.rel_path,t.current_path,t.digest,t.available,t.review_reason,s.status,s.cluster_id,d.choice,c.release_title,
            a.title album,p.master_track_id, p.acoustic_sim,
            s.related_id,s.relationship,s.similarity
        FROM tracks t LEFT JOIN decisions d ON d.track_id=t.id AND d.digest=t.digest
        LEFT JOIN similarity_clusters s ON s.track_id=t.id
        LEFT JOIN classifications c ON c.track_id=t.id LEFT JOIN format_pairs p ON p.lossy_track_id=t.id
        LEFT JOIN album_tracks x ON x.track_id=t.id LEFT JOIN albums a ON a.id=x.album_id
        ORDER BY s.cluster_id,t.id""")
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
