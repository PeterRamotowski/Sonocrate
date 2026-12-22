"""Publish a single consistent SQLite snapshot, including empty results."""

import json
import time
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from sonocrate.catalog import Conflict, verify, writer
from sonocrate.config import Settings
from sonocrate.db import connect
from sonocrate.models import analysis_version
from sonocrate.pipeline.analyze import run_analyze
from sonocrate.pipeline.classify import run_classify
from sonocrate.pipeline.cluster import run_cluster_and_rank
from sonocrate.pipeline.curate import run_curate
from sonocrate.pipeline.exporter import export_locked
from sonocrate.pipeline.scan import check_snapshot, scan_locked


def update(conn, rid, state, summary, error=None):
    with conn:
        conn.execute(
            "UPDATE runs SET state=?,stages=?,error=? WHERE id=?",
            (state, json.dumps(summary), error, rid),
        )


def run_autopilot(settings: Settings, auto_export=True, dry_run=True, *, locked=None):
    with nullcontext(locked) if locked is not None else writer(settings) as conn:
        rid = uuid4().hex
        effective = {
            "preset": settings.preset,
            "workers": settings.workers,
            "device": settings.device,
            "search": settings.search,
            "thresholds": asdict(settings.thresholds),
            "skip_dirs": settings.skip_dirs,
            "version": analysis_version(),
            "preview": dry_run,
            "export": auto_export,
        }
        with conn:
            conn.execute("UPDATE runs SET state='interrupted' WHERE state='running'")
            conn.execute(
                "INSERT INTO runs(id,settings,state) VALUES(?,?,'running')",
                (rid, json.dumps(effective)),
            )
        summary = {"run_id": rid, "preset": settings.preset}
        stage = "staging"
        incomplete = []
        try:
            with (
                TemporaryDirectory(dir=settings.data_dir) as folder,
                closing(connect(Path(folder) / "work.db")) as work,
            ):
                conn.backup(work)
                for stage, func in (
                    ("scan", scan_locked),
                    ("analyze", run_analyze),
                    ("cluster", run_cluster_and_rank),
                    ("classify", run_classify),
                    ("curate", run_curate),
                ):
                    start = time.monotonic()
                    last = 0.0

                    def progress(done, total, path):
                        nonlocal last
                        now = time.monotonic()
                        if done == total or now - last >= 0.25:
                            summary["progress"] = {
                                "stage": "analyze",
                                "done": done,
                                "total": total,
                                "path": path,
                            }
                            update(conn, rid, "running", summary)
                            last = now

                    summary["progress"] = {"stage": stage}
                    update(conn, rid, "running", summary)
                    result = (
                        func(work, settings, progress=progress)
                        if stage == "analyze"
                        else func(work, settings)
                    )
                    summary.pop("progress", None)
                    summary[stage] = result | {"seconds": round(time.monotonic() - start, 3)}
                    update(conn, rid, "running", summary)
                    if result.get("errors") or result.get("pairing", {}).get("unavailable"):
                        incomplete.append(stage)
                if incomplete:
                    raise Conflict(
                        f"Incomplete stages {', '.join(incomplete)}. See status for failures."
                    )
                stage = "publication"
                verify(work, settings)
                check_snapshot(work, settings)
                update(work, rid, "complete", summary)
                work.backup(conn)
        except Exception as exc:
            update(conn, rid, "failed", summary, f"{stage}: {exc}")
            raise
        if auto_export:
            try:
                summary["export"] = export_locked(conn, settings, dry_run)
            except Exception as exc:
                update(conn, rid, "complete", summary, f"export: {exc}")
                raise
            update(conn, rid, "complete", summary)
        return summary
