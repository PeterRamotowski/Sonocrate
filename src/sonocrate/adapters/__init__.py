"""Metadata adapter registry (first matching adapter wins; audio stays ground truth)."""

from __future__ import annotations

from pathlib import Path

from sonocrate.adapters.base import MetadataAdapter, SourceMetadata
from sonocrate.adapters.embedded import EmbeddedTagAdapter
from sonocrate.adapters.suno import SunoAdapter
from sonocrate.adapters.udio import UdioAdapter

ADAPTERS: list[MetadataAdapter] = [
    SunoAdapter(),
    UdioAdapter(),
    EmbeddedTagAdapter(),
]


def extract_metadata(
    audio_path: Path, library_root: Path, ffprobe_tags: dict[str, str]
) -> SourceMetadata:
    """Auto-detect source platform (Suno, Udio, DAW/ID3, etc.) and return normalized metadata."""
    normalized_tags = {k.lower(): str(v) for k, v in ffprobe_tags.items() if v is not None}
    for adapter in ADAPTERS:
        if adapter.can_handle(audio_path, normalized_tags):
            return adapter.extract(audio_path, library_root, normalized_tags)
    return SourceMetadata()
