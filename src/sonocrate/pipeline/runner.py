"""End-to-end autopilot orchestrator (`sonocrate run --auto`)."""

from __future__ import annotations

from typing import Any

from sonocrate.config import Settings
from sonocrate.db import connect
from sonocrate.pipeline.analyze import run_analyze
from sonocrate.pipeline.classify import run_classify
from sonocrate.pipeline.cluster import run_cluster_and_rank
from sonocrate.pipeline.curate import run_curate
from sonocrate.pipeline.exporter import run_export
from sonocrate.pipeline.scan import run_scan


def run_autopilot(settings: Settings, auto_export: bool = True, dry_run: bool = False) -> dict[str, Any]:
    """Execute the complete curation pipeline with zero required manual intervention."""
    conn = connect(settings.db_path)
    try:
        summary: dict[str, Any] = {}
        summary["scan"] = run_scan(conn, settings)
        summary["analyze"] = run_analyze(conn, settings)
        summary["cluster"] = run_cluster_and_rank(conn, settings)
        summary["classify"] = run_classify(conn, settings)
        summary["curate"] = run_curate(conn, settings)
        if auto_export:
            summary["export"] = run_export(conn, settings, dry_run=dry_run)
        return summary
    finally:
        conn.close()
