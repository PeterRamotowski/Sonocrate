"""Stage 3: Acoustic similarity clustering, quality ranking, and gem/originality scoring.

Combines:
  - Average-linkage cosine clustering over 1280-d EffNet embeddings
  - Objective DSP quality score (lossless format, zero clipping, dynamic range,
    clean ending fade, full song length, loudness, structural evolution)
  - Catalog uniqueness (1 - mean top-5 nearest-neighbor similarity) & genre-fusion entropy
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from sonocrate.config import Settings

LOSSLESS_EXTS = {".wav", ".flac", ".aiff"}


def compute_quality_score(row: dict[str, Any]) -> float:
    """Objective quality score for picking the best take in a duplicate cluster."""
    score = 0.0

    # 1. Lossless format priority
    if (row.get("ext") or "").lower() in LOSSLESS_EXTS:
        score += 30.0

    # 2. Clipping penalty (0 to -40)
    clip = row.get("clipping_ratio") or 0.0
    score -= 40.0 * min(clip * 200.0, 1.0)

    # 3. Dynamic range sweet spot (12-28 dB)
    dr = row.get("dynamic_range_db") or 0.0
    if 12.0 <= dr <= 28.0:
        score += 15.0
    elif 8.0 <= dr < 12.0 or 28.0 < dr <= 34.0:
        score += 10.0
    elif dr < 8.0:
        score += max(0.0, dr)
    else:
        score += 6.0

    # 4. Clean ending fade vs abrupt AI cutoff
    ef = row["ending_fade_score"] if row.get("ending_fade_score") is not None else 0.0
    if ef >= 12.0:
        score += 15.0
    elif ef >= 6.0:
        score += 8.0
    elif ef >= 2.0:
        score += 2.0
    else:
        score -= 10.0

    # 5. Full song duration (2:00-6:00 optimal)
    dur = row.get("duration_sec") or 0.0
    if 120.0 <= dur <= 360.0:
        score += 10.0
    elif 75.0 <= dur < 120.0 or 360.0 < dur <= 480.0:
        score += 5.0
    elif dur < 60.0:
        score -= 10.0
    else:
        score += 2.0

    # 6. Loudness sanity & within-song structural evolution
    rms = row["rms_db"] if row.get("rms_db") is not None else -30.0
    if -24.0 <= rms <= -8.0:
        score += 5.0
    evo = row.get("evolution_score") or 50.0
    score += 0.08 * evo  # up to +8 pts for evolving arrangements over static loops

    return round(score, 2)


def compute_fusion_entropy(top_genres_json: str | None) -> float:
    """Normalized Shannon entropy (0..1) of top-8 Discogs genre probabilities."""
    if not top_genres_json:
        return 0.0
    items = json.loads(top_genres_json)[:8]
    if len(items) < 2:
        return 0.0
    probs = np.array([max(float(v), 1e-9) for _, v in items], dtype=np.float64)
    probs /= probs.sum()
    ent = -float(np.sum(probs * np.log(probs)))
    return round(ent / math.log(len(probs)), 4)


def run_cluster_and_rank(conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
    """Cluster near-duplicate takes, pick the highest-scoring winner, and compute gem scores."""
    rows = conn.execute(
        """
        SELECT t.id, t.ext, t.duration_sec,
               f.rms_db, f.clipping_ratio, f.dynamic_range_db,
               f.ending_fade_score, f.evolution_score, f.top_genres_json, f.embedding
        FROM tracks t
        JOIN audio_features f ON f.track_id = t.id
        WHERE f.embedding IS NOT NULL AND f.error IS NULL
          AND t.id NOT IN (SELECT lossy_track_id FROM format_pairs)
        ORDER BY t.id
        """
    ).fetchall()

    if not rows:
        return {"preset": settings.preset, "clusters": 0, "winners": 0, "quarantined": 0}

    tracks = [dict(r) for r in rows]
    embs = np.stack([np.frombuffer(t["embedding"], dtype=np.float32) for t in tracks])
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.maximum(norms, 1e-8)

    sim_mat = embs @ embs.T
    np.fill_diagonal(sim_mat, 0.0)

    if len(tracks) == 1:
        labels = np.array([0])
    else:
        dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)
        np.fill_diagonal(dist_mat, 0.0)
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=1.0 - settings.thresholds.duplicate_sim_threshold,
        )
        labels = clustering.fit_predict(dist_mat)

    # Preserve any explicit user overrides from optional Web UI
    overrides = {
        r["track_id"]: r["status"]
        for r in conn.execute("SELECT track_id, status FROM similarity_clusters WHERE user_override = 1")
    }

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(labels):
        clusters[int(cid)].append(idx)

    k_nn = min(5, max(1, len(tracks) - 1))
    db_rows: list[tuple[Any, ...]] = []
    winners = 0
    quarantined = 0

    for cid, indices in clusters.items():
        scored = []
        for idx in indices:
            t = tracks[idx]
            qscore = compute_quality_score(t)
            if len(tracks) > 1:
                top_k = np.sort(sim_mat[idx])[-k_nn:]
                uniq = round(float(1.0 - np.mean(top_k)), 4)
            else:
                uniq = 1.0
            entropy = compute_fusion_entropy(t.get("top_genres_json"))
            evo = t.get("evolution_score") or 50.0
            gem = round(0.45 * min(max(qscore, 0.0), 100.0) + 0.30 * (uniq * 100.0) + 0.15 * evo + 0.10 * (entropy * 100.0), 2)
            scored.append((qscore, t["duration_sec"] or 0.0, t["id"], uniq, entropy, gem))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        for rank, (qscore, _, tid, uniq, entropy, gem) in enumerate(scored):
            if tid in overrides:
                status = overrides[tid]
                is_override = 1
            else:
                status = "winner" if rank == 0 else "quarantine"
                is_override = 0
            if status == "winner":
                winners += 1
            else:
                quarantined += 1
            db_rows.append((tid, cid, qscore, uniq, entropy, gem, status, is_override))

    with conn:
        conn.execute("DELETE FROM similarity_clusters")
        conn.executemany(
            """
            INSERT INTO similarity_clusters (
                track_id, cluster_id, quality_score, uniqueness_score,
                fusion_entropy, gem_score, status, user_override
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            db_rows,
        )

    return {
        "preset": settings.preset,
        "dup_threshold": settings.thresholds.duplicate_sim_threshold,
        "clusters": len(clusters),
        "winners": winners,
        "quarantined": quarantined,
    }
