"""Base interface for pluggable music source metadata adapters (Suno, Udio, DAW, ID3)."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BRACKET_STAGE_RE = re.compile(r"\[[^\]]*\]", re.DOTALL)


def has_real_sung_lyrics(lyrics: str | None) -> bool:
    """Strip bracketed stage directions ([Intro], [Instrumental]) before checking for lyrics."""
    if not lyrics:
        return False
    cleaned = BRACKET_STAGE_RE.sub(" ", lyrics)
    words = re.findall(r"[A-Za-zÀ-ÿ]{2,}", cleaned)
    return len(words) >= 6


@dataclass
class SourceMetadata:
    """Normalized metadata extracted from any music platform or embedded audio tag."""

    platform: str = "unknown"  # 'suno' | 'udio' | 'embedded' | 'unknown'
    source_id: str | None = None
    title: str | None = None
    artist: str | None = None
    model: str | None = None
    tags: str | None = None
    lyrics: str | None = None
    make_instrumental: bool | None = None
    is_remix: bool | None = None
    sidecar_rel_path: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class MetadataAdapter(ABC):
    """Contract for platform-specific sidecar or tag parsers."""

    name: str = "base"

    @abstractmethod
    def can_handle(self, audio_path: Path, ffprobe_tags: dict[str, str]) -> bool:
        """Return True if this adapter recognizes metadata for the given track."""

    @abstractmethod
    def extract(
        self, audio_path: Path, library_root: Path, ffprobe_tags: dict[str, str]
    ) -> SourceMetadata:
        """Extract normalized SourceMetadata for the given audio file."""


def parse_flag(value: Any) -> bool | None:
    if value is None:
        return None
    return {"true": True, "false": False, "1": True, "0": False}[str(value).lower()]
