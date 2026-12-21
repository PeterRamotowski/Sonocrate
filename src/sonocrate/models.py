"""Registry and auto-downloader for lightweight local Essentia ONNX models (~24 MB total)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class ModelSpec:
    name: str
    onnx_filename: str
    json_filename: str
    onnx_url: str
    json_url: str
    description: str


ESSENTIA_BASE = "https://essentia.upf.edu/models"

MODELS: dict[str, ModelSpec] = {
    "effnet": ModelSpec(
        name="effnet",
        onnx_filename="discogs-effnet-bsdynamic-1.onnx",
        json_filename="discogs-effnet-bsdynamic-1.json",
        onnx_url=f"{ESSENTIA_BASE}/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx",
        json_url=f"{ESSENTIA_BASE}/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json",
        description="1280-d audio embeddings + 400 Discogs genres/styles (~18 MB)",
    ),
    "voice": ModelSpec(
        name="voice",
        onnx_filename="voice_instrumental-discogs-effnet-1.onnx",
        json_filename="voice_instrumental-discogs-effnet-1.json",
        onnx_url=f"{ESSENTIA_BASE}/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.onnx",
        json_url=f"{ESSENTIA_BASE}/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.json",
        description="Vocal vs. instrumental classifier (~0.5 MB)",
    ),
    "mood": ModelSpec(
        name="mood",
        onnx_filename="mtg_jamendo_moodtheme-discogs-effnet-1.onnx",
        json_filename="mtg_jamendo_moodtheme-discogs-effnet-1.json",
        onnx_url=f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.onnx",
        json_url=f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_moodtheme/mtg_jamendo_moodtheme-discogs-effnet-1.json",
        description="56 MTG-Jamendo mood & theme tags (~2.7 MB)",
    ),
    "instrument": ModelSpec(
        name="instrument",
        onnx_filename="mtg_jamendo_instrument-discogs-effnet-1.onnx",
        json_filename="mtg_jamendo_instrument-discogs-effnet-1.json",
        onnx_url=f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.onnx",
        json_url=f"{ESSENTIA_BASE}/classification-heads/mtg_jamendo_instrument/mtg_jamendo_instrument-discogs-effnet-1.json",
        description="40 MTG-Jamendo instrument tags (~2.7 MB, reuses EffNet embeddings)",
    ),
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                fh.write(chunk)
    tmp.replace(dest)


def ensure_models(models_dir: Path, force: bool = False) -> dict[str, tuple[Path, Path]]:
    """Ensure all required Essentia ONNX models and metadata JSONs exist locally."""
    models_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, tuple[Path, Path]] = {}
    for key, spec in MODELS.items():
        onnx_path = models_dir / spec.onnx_filename
        json_path = models_dir / spec.json_filename
        if force or not onnx_path.exists():
            _download(spec.onnx_url, onnx_path)
        if force or not json_path.exists():
            _download(spec.json_url, json_path)
        paths[key] = (onnx_path, json_path)
    return paths
