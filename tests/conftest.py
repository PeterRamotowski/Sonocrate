"""Offline library for exercising the real scanner, catalog, runner and journal."""

from pathlib import Path

import numpy as np
import pytest

from sonocrate.config import Settings
from sonocrate.pipeline import analyze, pairing, scan


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    root = tmp_path / "music"
    root.mkdir()
    (root / "A.wav").write_bytes(b"first")

    # Stub only external audio tools. All tracks intentionally sound alike to the
    # ranker so byte identity and semantic similarity are exercised separately.
    def probe(path):
        return {
            "format": {"duration": "90", "tags": {"artist": "Studio Audio"}},
            "streams": [{"codec_name": "pcm_s16le", "channels": 2, "sample_rate": 44100}],
        }

    def features(task):
        return {"track_id": task[0], "embedding": np.array([1, 0], dtype="<f4").tobytes()}

    monkeypatch.setattr(scan, "_ffprobe", probe)
    monkeypatch.setattr(pairing, "fingerprint", lambda *args: b"")
    monkeypatch.setattr(analyze, "ensure_models", lambda directory, **kwargs: {})
    monkeypatch.setattr(analyze, "_init_worker", lambda paths, device: None)
    monkeypatch.setattr(analyze, "_analyze_one", features)
    return Settings(
        _env_file=None,
        library_dir=root,
        data_dir=tmp_path / "data",
        workers=1,
        preset="ai-music",
        web_password="test-password",
        skip_dirs=(),
    )
