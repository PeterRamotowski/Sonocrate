"""Paginated read models for recording review and album editing."""

import json

from sonocrate.collections import resolve

FIELDS = """
 t.id,t.rel_path,t.current_path,t.digest,t.available,t.review_reason,t.source_title,t.source_artist,
 t.source_platform,t.duration_sec,t.codec_name,s.status,s.cluster_id,d.choice,c.release_title,
 p.master_track_id,p.acoustic_sim,s.related_id,s.relationship,s.similarity,
 c.primary_genre,c.vocal_language,c.vocal_status,c.energy_level,c.vibe_tags_json,c.instruments_summary_json,
 f.bpm,f.camelot,f.lufs,f.voice_prob_mean,f.top_genres_json,
 s.quality_score,s.uniqueness_score,s.gem_score,g.family_id,g.recommended,g.reason family_reason,
 o.changes,(SELECT group_concat(a.title, ' · ') FROM album_tracks x JOIN albums a ON a.id=x.album_id WHERE x.track_id=t.id) album
"""
JOINS = """
 FROM tracks t LEFT JOIN decisions d ON d.track_id=t.id AND d.digest=t.digest
 LEFT JOIN similarity_clusters s ON s.track_id=t.id
 LEFT JOIN classifications c ON c.track_id=t.id LEFT JOIN format_pairs p ON p.lossy_track_id=t.id
 LEFT JOIN audio_features f ON f.track_id=t.id
 LEFT JOIN families g ON g.track_id=t.id LEFT JOIN corrections o ON o.track_id=t.id AND o.digest=t.digest
"""
VIEWS = {
    "library": "1",
    "review": """t.available AND (t.review_reason IS NOT NULL OR s.status='review' OR p.master_track_id IS NOT NULL
       OR EXISTS(SELECT 1 FROM comparisons v WHERE t.id=v.first_id OR t.id=v.second_id))""",
    "families": "t.available AND g.family_id IS NOT NULL",
    "gems": "t.available AND s.status='winner'",
    "archived": "NOT t.available AND t.current_path IS NOT NULL",
    "missing": "NOT t.available AND t.current_path IS NULL",
}
SORTS = {
    "title": "coalesce(c.release_title,t.source_title,t.rel_path) COLLATE NOCASE",
    "family": "g.family_id,s.quality_score DESC",
    "gems": "s.gem_score DESC",
    "quality": "s.quality_score DESC",
    "originality": "s.uniqueness_score DESC",
    "path": "t.rel_path",
    "tempo": "f.bpm DESC",
    "energy": "c.energy_level DESC",
}


def page(conn, filters, view, sort, limit, offset, family):
    where, args = filters.where()
    if family:
        where += " AND g.family_id=?"
        args.append(family)
    query = JOINS + f" WHERE ({VIEWS[view]}) AND {where}"
    total = conn.execute("SELECT COUNT(*)" + query, args).fetchone()[0]
    rows = conn.execute(
        "SELECT " + FIELDS + query + f" ORDER BY {SORTS[sort]},t.id LIMIT ? OFFSET ?",
        [*args, limit, offset],
    )
    items = []
    for row in rows:
        t = dict(row)
        t["moods"] = json.loads(t.pop("vibe_tags_json") or "[]")
        t["instruments"] = json.loads(t.pop("instruments_summary_json") or "[]")
        t["changes"] = json.loads(t["changes"] or "{}")
        t["genres"] = json.loads(t.pop("top_genres_json") or "[]")
        items.append(t)
    return {"items": items, "total": total}


def comparison_options(conn, track_id):
    options = {}
    for row in conn.execute(
        """
        SELECT t.id,t.rel_path,v.score,v.reason,
        (CASE WHEN first_id=? THEN lag ELSE -lag END)/16000.0 delay
        FROM comparisons v JOIN tracks t ON t.id=CASE WHEN first_id=? THEN second_id ELSE first_id END
        WHERE (first_id=? OR second_id=?) AND t.available ORDER BY v.score DESC""",
        [track_id] * 4,
    ):
        options[row["id"]] = dict(row)
    for row in conn.execute(
        """SELECT t.id,t.rel_path,s.relationship reason,s.similarity score
        FROM similarity_clusters s JOIN tracks t ON s.related_id=t.id
        WHERE s.track_id=? AND t.available""",
        (track_id,),
    ):
        options.setdefault(row["id"], dict(row))
    for row in conn.execute(
        """SELECT t.id,t.rel_path,b.reason FROM families a JOIN families b ON a.family_id=b.family_id
       JOIN tracks t ON t.id=b.track_id JOIN similarity_clusters s ON s.track_id=t.id
       WHERE a.track_id=? AND b.track_id!=? AND t.available ORDER BY s.quality_score DESC LIMIT 50""",
        (track_id, track_id),
    ):
        options.setdefault(row["id"], dict(row))
    return list(options.values())


def album_list(conn):
    saved = {}
    for r in conn.execute("SELECT * FROM collections ORDER BY rowid"):
        data = dict(r)
        _, data["issues"] = resolve(conn, r)
        data["filters"] = json.loads(data["filters"])
        data["members"] = [
            dict(item)
            for ref in json.loads(data["members"])
            if (
                item := conn.execute(
                    """SELECT t.id,t.rel_path,t.digest,c.release_title
                FROM tracks t LEFT JOIN classifications c ON c.track_id=t.id
                WHERE t.id=? AND t.digest=? AND t.available""",
                    (ref["id"], ref["digest"]),
                ).fetchone()
            )
        ]
        saved[r["id"]] = data
    result = []
    for r in conn.execute("SELECT * FROM albums ORDER BY id"):
        album = dict(r)
        album["saved"] = saved.pop(r["collection_id"], None)
        album["tracks"] = [
            dict(t)
            for t in conn.execute(
                """
            SELECT t.id,t.rel_path,t.digest,t.available,c.release_title,t.duration_sec,
            x.position,x.role,x.transition_note FROM album_tracks x
            JOIN tracks t ON t.id=x.track_id JOIN classifications c ON c.track_id=t.id
            WHERE album_id=? ORDER BY x.position""",
                (r["id"],),
            )
        ]
        result.append(album)
    for item in saved.values():
        result.append(
            {
                "id": None,
                "title": item["title"],
                "format": item["mode"],
                "saved": item,
                "tracks": [],
            }
        )
    return result
