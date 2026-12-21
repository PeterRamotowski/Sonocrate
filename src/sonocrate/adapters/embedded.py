"""Fallback adapter for standard embedded tags (ID3, Vorbis, FLAC, MP4, DAW exports)."""

from __future__ import annotations

from pathlib import Path

from sonocrate.adapters.base import MetadataAdapter, SourceMetadata, has_real_sung_lyrics


class EmbeddedTagAdapter(MetadataAdapter):
    """Extracts standard audio tags from ffprobe (works for Bandcamp, DAWs, Riffusion, Mureka, etc.)."""

    name = "embedded"

    def can_handle(self, audio_path: Path, ffprobe_tags: dict[str, str]) -> bool:
        return True

    def extract(
        self, audio_path: Path, library_root: Path, ffprobe_tags: dict[str, str]
    ) -> SourceMetadata:
        lyrics = ffprobe_tags.get("lyrics") or ffprobe_tags.get("unsyncedlyrics")
        make_inst = (not has_real_sung_lyrics(lyrics)) if lyrics else None
        return SourceMetadata(
            platform="embedded" if ffprobe_tags else "unknown",
            title=ffprobe_tags.get("title"),
            artist=ffprobe_tags.get("artist"),
            tags=ffprobe_tags.get("genre") or ffprobe_tags.get("comment"),
            lyrics=lyrics,
            make_instrumental=make_inst,
            raw={"ffprobe_tags": ffprobe_tags},
        )
