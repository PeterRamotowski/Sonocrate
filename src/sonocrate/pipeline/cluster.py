"""Stage 3: Acoustic similarity clustering, quality ranking, and gem/originality scoring.

Combines:
  - Bounded batches of direct cosine comparisons over 1280-d EffNet embeddings
  - Objective DSP quality score (lossless format, zero clipping, dynamic range,
    clean ending fade, full song length, loudness, structural evolution)
  - Catalog uniqueness (1 - mean top-5 nearest-neighbor similarity) & genre-fusion entropy
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from typing import Any

import numpy as np

from sonocrate.config import PresetThresholds, Settings
from sonocrate.pipeline.families import build_families

LOSSLESS_EXTS = {".wav", ".flac", ".aiff"}


def compute_quality_score(row: dict[str, Any], min_duration: float = 60) -> float:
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
    elif dur < min_duration:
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


@dataclass(frozen=True, slots=True)
class Selection:
    status: str
    retained: int
    relationship: str | None = None


def select_recordings(rows, pairs, choices, preset):
    """Only direct content evidence can remove a recording from an album automatically."""
    selected = {}
    by_digest = {}
    # Resolve masters first, with explicit keeps ahead of other identical files.
    for row in sorted(
        rows, key=lambda t: (t["id"] in pairs, choices.get(t["id"]) != "winner", t["id"])
    ):
        tid = row["id"]
        choice = choices.get(tid)
        master = pairs.get(tid)
        if choice == "rejected":
            selected[tid] = Selection("rejected", tid, "Manual exclusion")
            continue
        identical = by_digest.get(row["digest"])
        if not choice and identical and not row.get("review_reason"):
            selected[tid] = Selection("review", identical, "Byte-identical copy")
            continue
        if (
            not choice
            and master
            and master in selected
            and selected[master].status == "winner"
            and not row["source_is_remix"]
            and preset != "conservative"
        ):
            selected[tid] = Selection("review", master, "Alternate encoding")
            continue
        selected[tid] = Selection("winner", tid)
        by_digest.setdefault(row["digest"], tid)
    return selected


def neighbors(embs: np.ndarray):
    """Exact top five, excluding self. Limit the score matrix to about 32 MiB."""
    count = len(embs)
    if count == 1:
        yield None, 1.0
        return
    batch = max(1, min(512, 8_388_608 // count))
    k = min(5, count - 1)
    for start in range(0, count, batch):
        scores = embs[start : start + batch] @ embs.T
        for offset, row in enumerate(scores):
            row[start + offset] = -np.inf
            nearest = int(row.argmax())
            row.partition(count - k)
            yield nearest, round(1 - float(row[-k:].mean()), 4)


def indexed_neighbors(embs):
    """Optional approximate neighbors for discovery only. Never used to pair recordings."""
    import faiss

    index = faiss.IndexHNSWFlat(embs.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = 128
    index.add(embs)
    scores, ids = index.search(embs, min(6, len(embs)))
    for i, (row, matches) in enumerate(zip(scores, ids, strict=True)):
        valid = (matches >= 0) & (matches != i)
        if not valid.any():
            yield None, 1.0
        else:
            yield int(matches[valid][0]), round(1 - float(row[valid][:5].mean()), 4)


def distinct_neighbors(tracks, embs, method):
    # Repeated copies must not swamp the originality score of a recording.
    first = {}
    representatives = [first.setdefault(t["digest"], i) for i, t in enumerate(tracks)]
    indices = list(first.values())
    search = indexed_neighbors if method == "hnsw" else neighbors
    results = [(indices[j] if j is not None else None, score) for j, score in search(embs[indices])]
    by_first = dict(zip(indices, results, strict=True))
    for i in representatives:
        yield by_first[i]


def relationship(track, similarity: float, thresholds: PresetThresholds):
    if track["source_is_remix"]:
        return "Remix metadata"
    if similarity >= thresholds.duplicate_sim_threshold:
        return "Possible alternate take or stylistic match"
    if similarity >= thresholds.cousin_sim_threshold:
        return "Stylistic neighbor"
    return None


def run_cluster_and_rank(conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
    rows = conn.execute("""
        SELECT t.id,t.digest,t.review_reason,t.ext,t.duration_sec,t.source_is_remix,
            f.rms_db,f.clipping_ratio,f.dynamic_range_db,f.ending_fade_score,
            f.evolution_score,f.top_genres_json,f.embedding
        FROM tracks t JOIN audio_features f ON f.track_id=t.id
        WHERE t.available AND t.probe_error IS NULL AND f.embedding IS NOT NULL AND f.error IS NULL
        ORDER BY t.id""").fetchall()
    tracks = [dict(row) for row in rows]
    choices = dict(
        conn.execute(
            "SELECT track_id,choice FROM decisions d JOIN tracks t ON d.track_id=t.id AND d.digest=t.digest"
        )
    )
    pairs = dict(conn.execute("SELECT lossy_track_id,master_track_id FROM format_pairs"))
    selected = select_recordings(tracks, pairs, choices, settings.preset)
    ids = {t["id"]: i for i, t in enumerate(tracks)}
    records = []
    if tracks:
        embs = np.stack([np.frombuffer(t["embedding"], dtype=np.float32) for t in tracks])
        embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
        for i, (nearest, uniq) in enumerate(distinct_neighbors(tracks, embs, settings.search)):
            t = tracks[i]
            tid = t["id"]
            selection = selected[tid]
            related = (
                selection.retained
                if selection.retained != tid
                else tracks[nearest]["id"]
                if nearest is not None
                else None
            )
            sim = float(embs[i] @ embs[ids[related]]) if related else None
            reason = selection.relationship
            if reason is None and sim is not None:
                reason = relationship(t, sim, settings.thresholds)
            quality = compute_quality_score(t, settings.thresholds.min_song_duration_sec)
            entropy = compute_fusion_entropy(t["top_genres_json"])
            evo = t["evolution_score"] or 50.0
            gem = round(0.45 * min(max(quality, 0), 100) + 30 * uniq + 0.15 * evo + 10 * entropy, 2)
            records.append(
                (
                    tid,
                    selection.retained,
                    quality,
                    uniq,
                    entropy,
                    gem,
                    selection.status,
                    int(tid in choices),
                    related if reason else None,
                    sim if reason else None,
                    reason,
                )
            )
    with conn:
        conn.execute("DELETE FROM similarity_clusters")
        conn.executemany(
            """INSERT INTO similarity_clusters
            (track_id,cluster_id,quality_score,uniqueness_score,fusion_entropy,gem_score,status,user_override,
            related_id,similarity,relationship) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            records,
        )
    return {
        "preset": settings.preset,
        "families": build_families(conn),
        "clusters": len({s.retained for s in selected.values()}),
        "winners": sum(s.status == "winner" for s in selected.values()),
        "review_only": sum(s.status == "review" for s in selected.values()),
        "excluded": sum(s.status == "rejected" for s in selected.values()),
    }
