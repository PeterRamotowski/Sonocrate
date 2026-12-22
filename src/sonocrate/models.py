"""Registry and auto-downloader for lightweight local Essentia ONNX models (~24 MB total)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import httpx

from sonocrate.versions import FINGERPRINT_VERSION, VERIFY_VERSION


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


PINS = {
    "discogs-effnet-bsdynamic-1.json": "a2e85b2e7372d5f8e0f35bdd6aeae1139f101087d183d0b2fb60b0ea0f01a0ff",
    "discogs-effnet-bsdynamic-1.onnx": "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
    "mtg_jamendo_instrument-discogs-effnet-1.json": "7d02204c6451b5615e2968ec6364bbae3b915c886e608f05f00d3a38dc5177c4",
    "mtg_jamendo_instrument-discogs-effnet-1.onnx": "9ae2d9e763d66bd8eed654d1ac3aa171e6539cb8a0e11f3dcd53df1428980802",
    "mtg_jamendo_moodtheme-discogs-effnet-1.json": "d62cd90263e4d613fa7fcce7a831e339450394794af63685f96e065c1a896ab0",
    "mtg_jamendo_moodtheme-discogs-effnet-1.onnx": "7d6270acaa5f4bba4b115a0d6849aca05ed6bd153dcb6d9da4f6ab9f99ef10ff",
    "voice_instrumental-discogs-effnet-1.json": "43ac2c3b055dfaed20f6232e0f10636c287f1c5a6e5bd02c5585860031964c8f",
    "voice_instrumental-discogs-effnet-1.onnx": "20155e4c439714b0c45c08644b73c8e12d9dccb173bd4ab9934bf1e5aee837ca",
}


def analysis_version():
    return f"selection-3:{feature_version()}:{FINGERPRINT_VERSION}:{VERIFY_VERSION}"


def feature_version():
    return "dsp-2:" + hashlib.sha256(json.dumps(PINS, sort_keys=True).encode()).hexdigest()


def validate(path, name):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PINS[name]:
            raise ValueError(f"Checksum mismatch: {name}. Check provenance and run models --force.")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=65536):
                fh.write(chunk)
    validate(tmp, dest.name)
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
        validate(onnx_path, onnx_path.name)
        validate(json_path, json_path.name)
        paths[key] = (onnx_path, json_path)
    return paths
