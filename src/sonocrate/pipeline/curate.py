"""Stage 5: Cohesive album curation, Camelot/BPM/energy-arc sequencing, and naming.

Implements the album-curator methodology:
  - Strict Vocal vs. Instrumental separation (configurable via preset)
  - Strict vocal language cohesion (no accidental language mixing)
  - Recursive Ward clustering on 1280-d EffNet embeddings into 4-12 track EPs/LPs
  - Greedy + 2-opt swap sequencing optimizer (Energy Arc + Camelot + BPM + anti-repetition + clean closer)
  - Works 100% offline with clean descriptive album names, or optionally enriches titles/blurbs via LLM
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from sonocrate.collections import publish_collections
from sonocrate.config import Settings


def _parse_camelot(code: str | None) -> tuple[int, str] | None:
    if not code or code == "Unknown":
        return None
    m = re.match(r"^(\d+)([AB])$", code.strip())
    return (int(m.group(1)), m.group(2)) if m else None


def camelot_score(c1: str | None, c2: str | None) -> float:
    p1, p2 = _parse_camelot(c1), _parse_camelot(c2)
    if not p1 or not p2:
        return 0.0
    n1, l1 = p1
    n2, l2 = p2
    diff = min((n1 - n2) % 12, (n2 - n1) % 12)
    if l1 == l2:
        if diff == 0:
            return 2.5
        if diff == 1:
            return 3.0
        if diff == 2:
            return 1.0
        if diff in (5, 7):
            return 0.5
        return -1.5
    if diff == 0:
        return 3.0
    if diff == 1:
        return 1.0
    return -1.5


def bpm_score(b1: float | None, b2: float | None) -> float:
    if not b1 or not b2 or b1 <= 0 or b2 <= 0:
        return 0.0
    d = min(abs(b1 - b2), abs(b1 - 2 * b2), abs(2 * b1 - b2))
    if d <= 10:
        return 2.5
    if d <= 18:
        return 1.5
    if d <= 28:
        return 0.0
    return -2.0


def target_energy_arc(n: int) -> list[float]:
    if n <= 1:
        return [6.0]
    arc = []
    for i in range(n):
        pos = i / (n - 1)
        if i == 0:
            arc.append(7.0)
        elif i == n - 1:
            arc.append(4.5)
        elif pos < 0.35:
            arc.append(7.5)
        elif pos < 0.62:
            arc.append(4.5)
        elif pos < 0.88:
            arc.append(8.5)
        else:
            arc.append(6.0)
    return arc


def role_for_position(i: int, n: int) -> str:
    if i == 0:
        return "Opener"
    if i == n - 1:
        return "Closer"
    pos = i / (n - 1)
    if pos < 0.35:
        return "Momentum"
    if pos < 0.62:
        return "Breather"
    if pos < 0.88:
        return "Climax"
    return "Resolution"


def sequence_album(tracks: list[dict[str, Any]], embs: np.ndarray) -> list[int]:
    """Optimize track order using greedy init + 2-opt swaps on Energy Arc + Camelot + BPM."""
    n = len(tracks)
    if n <= 2:
        return list(range(n))

    arc = target_energy_arc(n)
    sim = embs @ embs.T

    def eval_order(order: list[int]) -> float:
        score = 0.0
        for pos, idx in enumerate(order):
            t = tracks[idx]
            score -= 0.7 * abs((t["energy_level"] or 5) - arc[pos])
            if pos == n - 1:
                ef = t["ending_fade_score"] or 0.0
                score += 3.0 if ef >= 10.0 else (-2.0 if ef < 2.0 else 0.0)
            if pos > 0:
                prev = tracks[order[pos - 1]]
                score += camelot_score(prev["camelot"], t["camelot"])
                score += bpm_score(prev["bpm"], t["bpm"])
                s = float(sim[order[pos - 1], idx])
                if s > 0.90:
                    score -= 40.0 * (s - 0.90)
        return score

    opener = max(
        range(n),
        key=lambda i: (
            -abs((tracks[i]["energy_level"] or 5) - 7.0)
            + (0.5 if (tracks[i]["duration_sec"] or 0) >= 150 else 0.0)
        ),
    )
    rem = [i for i in range(n) if i != opener]
    closer = max(
        rem,
        key=lambda i: (
            -abs((tracks[i]["energy_level"] or 5) - 4.5)
            + (2.5 if (tracks[i]["ending_fade_score"] or 0) >= 10.0 else 0.0)
        ),
    )
    middle = [i for i in rem if i != closer]

    order = [opener]
    while middle:
        pos = len(order)
        prev_idx = order[-1]
        nxt = max(
            middle,
            key=lambda i: (
                -0.7 * abs((tracks[i]["energy_level"] or 5) - arc[pos])
                + camelot_score(tracks[prev_idx]["camelot"], tracks[i]["camelot"])
                + bpm_score(tracks[prev_idx]["bpm"], tracks[i]["bpm"])
                - (4.0 if sim[prev_idx, i] > 0.90 else 0.0)
            ),
        )
        order.append(nxt)
        middle.remove(nxt)
    order.append(closer)

    best = eval_order(order)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                cand = list(order)
                cand[i], cand[j] = cand[j], cand[i]
                sc = eval_order(cand)
                if sc > best + 1e-6:
                    order, best, improved = cand, sc, True
    return order


def _partition_pool(
    embs: np.ndarray, min_tracks: int, max_tracks: int, target_size: int = 10
) -> tuple[list[list[int]], list[int]]:
    n = len(embs)
    if n < min_tracks:
        return [], list(range(n))
    if n <= max_tracks:
        return [list(range(n))], []

    if n > 1024:
        # Keep Ward linkage local to bounded groups. Split on the most variable axis.
        order = np.argsort(embs[:, np.var(embs, axis=0).argmax()], kind="stable")
        albums, singles = [], []
        for section in np.array_split(order, 2):
            groups, rest = _partition_pool(embs[section], min_tracks, max_tracks, target_size)
            albums.extend(section[group].tolist() for group in groups)
            singles.extend(section[rest].tolist())
        return albums, singles

    k = max(2, round(n / target_size))
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(embs)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        groups[int(lbl)].append(idx)

    albums: list[list[int]] = []
    singles: list[int] = []
    queue = list(groups.values())
    while queue:
        grp = queue.pop(0)
        if len(grp) < min_tracks:
            singles.extend(grp)
        elif len(grp) <= max_tracks:
            albums.append(grp)
        else:
            sub_lbls = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(embs[grp])
            g0 = [grp[i] for i, lbl in enumerate(sub_lbls) if lbl == 0]
            g1 = [grp[i] for i, lbl in enumerate(sub_lbls) if lbl == 1]
            if not g0 or not g1:
                mid = len(grp) // 2
                queue.extend([grp[:mid], grp[mid:]])
            else:
                queue.extend([g0, g1])
    return albums, singles


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_")[:48] or "Album"


def run_curate(conn: sqlite3.Connection, settings: Settings) -> dict[str, Any]:
    """Group surviving classified tracks into cohesive EPs/LPs and sequence them."""
    rows = conn.execute(
        """
        SELECT t.id, t.duration_sec,s.gem_score,
               f.bpm, f.camelot, f.ending_fade_score, f.embedding,
               c.primary_genre, c.subgenre, c.vocal_status, c.vocal_language,
               c.energy_level, c.vibe_tags_json, c.instruments_summary_json, c.release_title
        FROM tracks t
        JOIN audio_features f ON f.track_id = t.id
        JOIN classifications c ON c.track_id = t.id
        JOIN similarity_clusters s ON s.track_id = t.id
        WHERE s.status = 'winner' AND f.embedding IS NOT NULL
        ORDER BY t.id
        """
    ).fetchall()

    conn.execute("DELETE FROM albums")
    reserved, issues, albums_created = publish_collections(conn, rows)

    thresh = settings.thresholds
    pools: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["id"] in reserved:
            continue
        d = dict(r)
        vmode = (
            "Vocal"
            if (thresh.separate_vocal_instrumental and d["vocal_status"] == "vocal")
            else "Instrumental"
        )
        vlang = (
            (d["vocal_language"] or "und")
            if (vmode == "Vocal" and thresh.strict_language_cohesion)
            else ""
        )
        pools[(vmode, vlang, d["primary_genre"] or "Unclassified")].append(d)

    singles_count = 0
    used_slugs: set[str] = set()

    for (vmode, vlang, genre), pool_tracks in sorted(pools.items()):
        embs = np.stack([np.frombuffer(t["embedding"], dtype=np.float32) for t in pool_tracks])
        embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)

        groups, singles = _partition_pool(
            embs, min_tracks=thresh.min_album_tracks, max_tracks=thresh.max_album_tracks
        )
        singles_count += len(singles)

        # If a pool has < min_album_tracks, still package them as a Singles vault
        album_count = len(groups)
        limit = thresh.max_album_tracks
        groups.extend(singles[i : i + limit] for i in range(0, len(singles), limit))

        for g_idx, member_indices in enumerate(groups, start=1):
            is_singles = g_idx > album_count
            sub_tracks = [pool_tracks[i] for i in member_indices]
            sub_embs = embs[member_indices]
            order = sequence_album(sub_tracks, sub_embs)
            ordered = [sub_tracks[i] for i in order]

            n_tr = len(ordered)
            fmt = "Singles" if is_singles else ("LP" if n_tr >= 7 else "EP")
            mood_ctr = Counter(
                m for t in ordered for m in json.loads(t["vibe_tags_json"] or "[]")[:3]
            )
            sub_ctr = Counter(t["subgenre"] for t in ordered if t["subgenre"])
            top_mood = mood_ctr.most_common(1)[0][0].title() if mood_ctr else "Curated"
            top_sub = sub_ctr.most_common(1)[0][0] if sub_ctr else genre

            lang_tag = f" ({vlang.upper()})" if vlang and vlang != "und" else ""
            if is_singles:
                title = f"{genre} Singles Vault{lang_tag}"
            else:
                suffix = f" Vol. {g_idx}" if len(groups) > 1 else ""
                title = f"{top_mood} {top_sub}{lang_tag}{suffix}"

            base_slug = _slugify(f"{title}_{genre}_{vmode}")
            slug = base_slug
            k = 2
            while slug in used_slugs:
                slug = f"{base_slug}_{k}"
                k += 1
            used_slugs.add(slug)

            total_dur = round(sum(t["duration_sec"] or 0.0 for t in ordered), 2)
            blurb = f"A {n_tr}-track {vmode.lower()} {genre} {fmt} centered on {top_sub} with {top_mood.lower()} textures."

            cur = conn.execute(
                """
                INSERT INTO albums (
                    slug, title, subtitle, format, primary_genre, vocal_mode,
                    vocal_language, concept_blurb, total_duration_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    slug,
                    title,
                    f"{top_sub} · {vmode}",
                    fmt,
                    genre,
                    vmode,
                    vlang or None,
                    blurb,
                    total_dur,
                ),
            )
            album_id = cur.lastrowid
            write_tracks(conn, album_id, ordered)
            albums_created += 1

    conn.commit()
    return {"albums_created": albums_created, "singles": singles_count, "collection_issues": issues}


def write_tracks(conn, album_id, ordered):
    for pos, tr in enumerate(ordered, start=1):
        role = role_for_position(pos - 1, len(ordered))
        note = f"{round(tr['bpm'] or 0)} BPM · {tr['camelot'] or '-'} · E{tr['energy_level'] or 5}"
        conn.execute(
            """
            INSERT INTO album_tracks (album_id, track_id, position, role, transition_note)
            VALUES (?, ?, ?, ?, ?)
            """,
            (album_id, tr["id"], pos, role, note),
        )
