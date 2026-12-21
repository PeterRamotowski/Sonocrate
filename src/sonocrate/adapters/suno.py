"""Metadata adapter for Suno (.txt / .json sidecars, including numbered exports)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sonocrate.adapters.base import MetadataAdapter, SourceMetadata, has_real_sung_lyrics

# Matches "Track (2).wav" -> looks for "Track.wav (2).txt" as well as "Track (2).wav.txt"
NUM_AUDIO_RE = re.compile(r"^(?P<base>.+?)\s*\((?P<num>\d+)\)$")


class SunoAdapter(MetadataAdapter):
    """Parses Suno export sidecars (.txt with Raw API Response JSON, or standalone .json)."""

    name = "suno"

    def _find_sidecar(self, audio_path: Path) -> Path | None:
        candidates = [
            audio_path.with_name(f"{audio_path.name}.txt"),
            audio_path.with_suffix(".suno.json"),
            audio_path.with_suffix(".json"),
        ]
        m = NUM_AUDIO_RE.match(audio_path.stem)
        if m:
            base, num = m.group("base"), m.group("num")
            candidates.insert(1, audio_path.with_name(f"{base}{audio_path.suffix} ({num}).txt"))

        for cand in candidates:
            if cand.is_file():
                text = cand.read_text(encoding="utf-8", errors="ignore")[:2048]
                if "suno" in text.lower() or "major_model_version" in text or "Raw API Response" in text:
                    return cand
        return None

    def can_handle(self, audio_path: Path, ffprobe_tags: dict[str, str]) -> bool:
        if self._find_sidecar(audio_path) is not None:
            return True
        comment = (ffprobe_tags.get("comment") or "").lower()
        return "suno" in comment

    def extract(
        self, audio_path: Path, library_root: Path, ffprobe_tags: dict[str, str]
    ) -> SourceMetadata:
        sidecar = self._find_sidecar(audio_path)
        if sidecar is None:
            return SourceMetadata(
                platform="suno",
                title=ffprobe_tags.get("title"),
                artist=ffprobe_tags.get("artist"),
                raw={"ffprobe_tags": ffprobe_tags},
            )

        text = sidecar.read_text(encoding="utf-8", errors="ignore")
        payload: dict[str, Any] = {}

        # Try parsing raw JSON directly or extracting JSON block from Suno .txt sidecar
        if sidecar.suffix.lower() == ".json":
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = {}
        else:
            idx = text.find("{")
            if idx != -1:
                try:
                    payload = json.loads(text[idx:])
                except json.JSONDecodeError:
                    payload = {}

        meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        lyrics = meta.get("prompt") or payload.get("prompt")
        make_inst = meta.get("make_instrumental")
        if make_inst is None and lyrics is not None:
            make_inst = not has_real_sung_lyrics(str(lyrics))

        model_ver = payload.get("major_model_version") or payload.get("model_name")
        return SourceMetadata(
            platform="suno",
            source_id=payload.get("id"),
            title=payload.get("title") or ffprobe_tags.get("title"),
            artist=payload.get("display_name") or ffprobe_tags.get("artist"),
            model=f"suno-{model_ver}" if model_ver else None,
            tags=meta.get("tags") or payload.get("tags"),
            lyrics=str(lyrics) if lyrics else None,
            make_instrumental=bool(make_inst) if make_inst is not None else None,
            is_remix=bool(payload.get("is_remix")) if "is_remix" in payload else None,
            sidecar_rel_path=str(sidecar.relative_to(library_root)),
            raw=payload,
        )
