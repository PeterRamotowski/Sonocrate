"""Review-only song families. No family edge affects selection or archive eligibility."""

import json
import re
from collections import defaultdict

from sonocrate.adapters.base import BRACKET_STAGE_RE


def words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def title_key(text):
    title = re.sub(
        r"(?i)(?:\s*[-_(\[]\s*(?:remix|cover|extension|extended|take|version|v|mix|instrumental)?\s*\d*[)\]]?)+$",
        "",
        text.strip(),
    )
    return " ".join(words(title))


def lyric_phrases(lyrics):
    tokens = words(BRACKET_STAGE_RE.sub(" ", lyrics or ""))[:2000]
    return (
        {tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)} if len(tokens) >= 10 else set()
    )


def build_families(conn):
    tracks = {
        r["id"]: r
        for r in conn.execute("""
        SELECT t.id,t.digest,t.source_title,t.stem,t.source_lyrics,t.source_id,t.source_platform,
        t.source_is_remix,t.raw_metadata_json,s.quality_score,s.related_id,s.similarity,s.status
        FROM tracks t JOIN similarity_clusters s ON t.id=s.track_id ORDER BY t.id""")
    }
    parent = {i: i for i in tracks}
    reasons = defaultdict(set)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i, j, reason):
        if i == j or j not in tracks:
            return
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)
        reasons[i].add(reason)
        reasons[j].add(reason)

    origins = {
        (t["source_platform"], t["source_id"]): i for i, t in tracks.items() if t["source_id"]
    }
    index = {}
    phrases = {}
    inverted = defaultdict(list)
    for i, t in tracks.items():
        platform = t["source_platform"]
        if t["source_id"]:
            link(i, origins[platform, t["source_id"]], "Same source ID")
        raw = json.loads(t["raw_metadata_json"] or "{}")
        for data in (raw, raw.get("metadata")):
            if isinstance(data, dict):
                for key in (
                    "parent_id",
                    "history_id",
                    "continue_clip_id",
                    "remix_of",
                    "cover_of",
                    "extend_from",
                ):
                    if data.get(key):
                        link(
                            i,
                            origins.get((platform, str(data[key]))),
                            key.replace("_", " ").title(),
                        )
        title = title_key(t["source_title"] or t["stem"])
        if title and title not in {"untitled", "track", "song"}:
            match = index.setdefault(("title", title), i)
            link(i, match, "Possible remix" if t["source_is_remix"] else "Related titles")
        match = index.setdefault(("digest", t["digest"]), i)
        link(i, match, "Identical file")
        if (t["similarity"] or 0) >= 0.95:
            link(i, t["related_id"], "Close sound")
        tokens = lyric_phrases(t["source_lyrics"])
        phrases[i] = tokens
        if tokens:
            candidates = {j for phrase in tokens for j in inverted[phrase]}
            for j in candidates:
                score = len(tokens & phrases[j]) / len(tokens | phrases[j])
                if score >= 0.6:
                    link(i, j, f"Lyrics overlap {score:.0%}")
            for phrase in tokens:
                if len(inverted[phrase]) < 12:
                    inverted[phrase].append(i)
    for row in conn.execute(
        "SELECT * FROM comparisons WHERE reason IN ('Alternate encoding','Similar encoding · review only')"
    ):
        link(row["first_id"], row["second_id"], "Matching audio")
    groups = defaultdict(list)
    for i in tracks:
        groups[root(i)].append(i)
    records = []
    for group, ids in groups.items():
        if len(ids) < 2:
            continue
        best = max(
            ids, key=lambda i: (tracks[i]["status"] != "rejected", tracks[i]["quality_score"], -i)
        )
        records.extend((i, group, best, ", ".join(sorted(reasons[i]))) for i in ids)
    with conn:
        conn.execute("DELETE FROM families")
        conn.executemany("INSERT INTO families VALUES(?,?,?,?)", records)
    return len({r[1] for r in records})
