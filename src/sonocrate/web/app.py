"""Optional FastAPI local Web UI & REST API (for users who want to audition or override autopilot)."""

from __future__ import annotations

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from sonocrate import __version__
from sonocrate.config import Settings
from sonocrate.db import connect
from sonocrate.pipeline.runner import run_autopilot

app = FastAPI(title="Sonocrate", version=__version__)


def _settings() -> Settings:
    return Settings()


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Sonocrate v{__version__}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 820px; margin: 2rem auto; padding: 0 1rem; background: #0f1115; color: #e6e8ec; }}
    .card {{ background: #181c24; border: 1px solid #262c38; border-radius: 10px; padding: 1.25rem; margin: 1rem 0; }}
    button {{ background: #4f7cff; color: #fff; border: 0; padding: 0.6rem 1.1rem; border-radius: 6px; cursor: pointer; font-weight: 600; }}
    code {{ background: #232936; padding: 0.15rem 0.35rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Sonocrate <small>v{__version__}</small></h1>
  <p>Autopilot, local-first music classifier, deduplicator, instrument/vocal detector &amp; album curator.</p>
  <div class="card">
    <button onclick="triggerRun()">Run Autopilot Now</button>
    <pre id="out">Loading catalog status...</pre>
  </div>
  <script>
    async function refresh() {{
      const r = await fetch('/api/status');
      document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
    }}
    async function triggerRun() {{
      const r = await fetch('/api/run', {{ method: 'POST' }});
      document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
    }}
    refresh();
  </script>
</body>
</html>"""


@app.get("/api/status")
def status() -> dict:
    s = _settings()
    conn = connect(s.db_path)
    try:
        counts = {
            "tracks": conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0],
            "analyzed": conn.execute("SELECT COUNT(*) FROM audio_features").fetchone()[0],
            "albums": conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0],
            "platforms": dict(
                conn.execute(
                    "SELECT COALESCE(source_platform, 'unknown'), COUNT(*) FROM tracks GROUP BY source_platform"
                ).fetchall()
            ),
        }
    finally:
        conn.close()
    return {
        "version": __version__,
        "library_dir": str(s.library_dir),
        "preset": s.preset,
        "llm_enabled": s.llm_enabled,
        "counts": counts,
    }


@app.post("/api/run")
def trigger_autopilot(background_tasks: BackgroundTasks) -> dict:
    s = _settings()
    background_tasks.add_task(run_autopilot, s, True, False)
    return {"status": "started", "library_dir": str(s.library_dir), "preset": s.preset}


@app.get("/api/albums")
def list_albums() -> list[dict]:
    s = _settings()
    conn = connect(s.db_path)
    try:
        rows = conn.execute("SELECT * FROM albums ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/api/audio/{track_id}")
def stream_audio(track_id: int) -> FileResponse:
    s = _settings()
    conn = connect(s.db_path)
    try:
        row = conn.execute("SELECT rel_path FROM tracks WHERE id = ?", (track_id,)).fetchone()
    finally:
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Track not found")
    path = (s.library_dir / row["rel_path"]).resolve()
    if not path.is_file() or not path.is_relative_to(s.library_dir.resolve()):
        raise HTTPException(status_code=404, detail="Audio file not accessible")
    return FileResponse(path)
