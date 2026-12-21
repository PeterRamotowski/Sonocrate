"""Metadata adapter for Udio exports (.json/.txt sidecars and embedded MP3/WAV tags)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sonocrate.adapters.base import MetadataAdapter, SourceMetadata, has_real_sung_lyrics


class UdioAdapter(MetadataAdapter):
    """Parses Udio track metadata from JSON/TXT sidecars or embedded tags."""

    name = "udio"

    def _find_sidecar(self, audio_path: Path) -> Path | None:
        candidates = [
            audio_path.with_suffix(".udio.json"),
            audio_path.with_suffix(".json"),
            audio_path.with_name(f"{audio_path.name}.json"),
            audio_path.with_suffix(".txt"),
        ]
        for cand in candidates:
            if cand.is_file():
                head = cand.read_text(encoding="utf-8", errors="ignore")[:2048].lower()
                if "udio" in head or "song_path" in head or "generation_id" in head:
                    return cand
        return None

    def can_handle(self, audio_path: Path, ffprobe_tags: dict[str, str]) -> bool:
        if self._find_sidecar(audio_path) is not None:
            return True
        joined = " ".join(ffprobe_tags.values()).lower()
        return "udio" in joined

    def extract(
        self, audio_path: Path, library_root: Path, ffprobe_tags: dict[str, str]
    ) -> SourceMetadata:
        sidecar = self._find_sidecar(audio_path)
        payload: dict[str, Any] = {}
        if sidecar and sidecar.suffix.lower() == ".json":
            try:
                payload = json.loads(sidecar.read_text(encoding="utf-8", errors="ignore"))
            except json.JSONDecodeError:
                payload = {}

        tags_raw = payload.get("tags") or payload.get("prompt") or ffprobe_tags.get("genre")
        if isinstance(tags_raw, list):
            tags_str = ", ".join(str(t) for t in tags_raw)
        else:
            tags_str = str(tags_raw) if tags_raw else None

        lyrics = payload.get("lyrics") or ffprobe_tags.get("lyrics")
        instrumental = payload.get("instrumental")
        if instrumental is None and lyrics is not None:
            instrumental = not has_real_sung_lyrics(str(lyrics))

        model = payload.get("model_version") or payload.get("model")
        return SourceMetadata(
            platform="udio",
            source_id=payload.get("id") or payload.get("generation_id"),
            title=payload.get("title") or ffprobe_tags.get("title"),
            artist=payload.get("artist") or ffprobe_tags.get("artist"),
            model=f"udio-{model}" if model else None,
            tags=tags_str,
            lyrics=str(lyrics) if lyrics else None,
            make_instrumental=bool(instrumental) if instrumental is not None else None,
            is_remix=bool(payload.get("is_remix")) if "is_remix" in payload else None,
            sidecar_rel_path=str(sidecar.relative_to(library_root)) if sidecar else None,
            raw=payload or {"ffprobe_tags": ffprobe_tags},
        )
