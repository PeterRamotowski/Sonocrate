"""Configuration, presets, and environment settings for Sonocrate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PresetName = Literal["ai-music", "archive", "conservative"]


@dataclass(frozen=True)
class PresetThresholds:
    """Tuned defaults per catalog type so autopilot needs zero manual tuning."""

    wav_mp3_sim_threshold: float = 0.92
    wav_mp3_max_duration_diff: float = 1.5
    duplicate_sim_threshold: float = 0.90
    cousin_sim_threshold: float = 0.85
    vocal_mean_threshold: float = 0.35
    vocal_p90_threshold: float = 0.65
    min_album_tracks: int = 4
    max_album_tracks: int = 12
    min_song_duration_sec: float = 60.0
    strict_language_cohesion: bool = True
    separate_vocal_instrumental: bool = True


PRESETS: dict[PresetName, PresetThresholds] = {
    "ai-music": PresetThresholds(
        duplicate_sim_threshold=0.90,
        cousin_sim_threshold=0.85,
        min_song_duration_sec=60.0,
    ),
    "archive": PresetThresholds(
        duplicate_sim_threshold=0.93,
        cousin_sim_threshold=0.88,
        min_song_duration_sec=45.0,
    ),
    "conservative": PresetThresholds(
        duplicate_sim_threshold=0.95,
        cousin_sim_threshold=0.90,
        min_song_duration_sec=30.0,
    ),
}


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="SONOCRATE_",
        env_file=".env",
        extra="ignore",
    )

    library_dir: Path = Path("/music")
    data_dir: Path = Path("/data")
    preset: PresetName = "ai-music"
    workers: int = 4
    device: Literal["cpu", "cuda"] = "cpu"
    offline: bool = False
    search: Literal["exact", "hnsw"] = "exact"
    web_password: str = ""

    # Optional OpenAI-compatible LLM (Ollama, OpenRouter, Kilo, OpenAI, etc.)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""

    # Directories skipped during scanning (always includes Sonocrate's own output folders)
    skip_dirs: tuple[str, ...] = (
        "_Albums",
        "_Quarantine",
        "_MP3_Archive",
        "_tools",
        ".git",
        "sonocrate",
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "library.db"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def thresholds(self) -> PresetThresholds:
        return PRESETS[self.preset]

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)
