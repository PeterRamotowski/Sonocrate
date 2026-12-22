"""Small deterministic audio examples. No network or trained models required."""

import io
import shutil
import subprocess
import wave

import numpy as np
import pytest

from sonocrate.catalog import writer
from sonocrate.config import Settings
from sonocrate.pipeline import pairing
from sonocrate.pipeline.cluster import neighbors, select_recordings
from sonocrate.pipeline.scan import scan_locked


def pcm(samples):
    return io.BytesIO(samples.astype("<f4").tobytes())


@pytest.fixture
def signal():
    # A moving pitch makes the true delay unambiguous in both channels.
    t = np.arange(6 * pairing.RATE) / pairing.RATE
    return 0.3 * np.sin(2 * np.pi * (t[:, None] * [220, 330] + 15 * t[:, None] ** 2))


@pytest.mark.parametrize("delay", [-1280, 0, 1280])
def test_constant_gain_and_encoder_delay(signal, delay):
    first = np.pad(signal * 0.6, ((max(0, delay), 0), (0, 0)))
    second = np.pad(signal, ((max(0, -delay), 0), (0, 0)))
    result = pairing.verify_pcm(pcm(first), pcm(second))
    assert not result.reason
    assert result.lag == delay
    assert result.score == pytest.approx(1.0)


@pytest.mark.parametrize("edit", ["mute", "fade", "different_ending", "one_channel", "extra_audio"])
def test_local_edits_are_not_equivalent(signal, edit):
    changed = signal.copy()
    if edit == "mute":
        changed[pairing.RATE : pairing.RATE + 1600] = 0
    elif edit == "fade":
        changed[-8000:] *= np.linspace(1, 0, 8000)[:, None]
    elif edit == "different_ending":
        changed[-pairing.RATE :] = signal[: pairing.RATE]
    elif edit == "one_channel":
        changed[-1600:, 1] = 0
    else:
        changed = np.vstack([changed, signal[:800]])
    result = pairing.verify_pcm(pcm(changed), pcm(signal))
    assert result.reason or result.score < 0.92


def test_silence_provides_no_matching_evidence(signal):
    silence = np.zeros_like(signal)
    assert pairing.verify_pcm(pcm(silence), pcm(silence)).reason


@pytest.mark.parametrize(
    "preset,expected", [("ai-music", "review"), ("archive", "review"), ("conservative", "winner")]
)
def test_encoding_policy_respects_overrides_and_remixes(preset, expected):
    tracks = [{"id": i, "digest": str(i), "source_is_remix": i == 3} for i in range(1, 5)]
    pairs = {2: 1, 3: 1}
    selection = select_recordings(tracks, pairs, {}, preset)
    assert selection[2].status == expected
    assert selection[3].status == selection[4].status == "winner"
    for overrides in ({1: "rejected"}, {2: "winner"}):
        assert select_recordings(tracks, pairs, overrides, preset)[2].status == "winner"


def test_batched_neighbors_match_dense_reference():
    vectors = np.random.default_rng(42).standard_normal((517, 32), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors @ vectors.T
    np.fill_diagonal(scores, -np.inf)
    actual = list(neighbors(vectors))
    assert [i for i, _ in actual] == scores.argmax(axis=1).tolist()
    expected = 1 - np.sort(scores, axis=1)[:, -5:].mean(axis=1)
    np.testing.assert_allclose([s for _, s in actual], expected, atol=0.000051)


def test_ffmpeg_pairing_and_cached_rerun(tmp_path, monkeypatch):
    """Run the actual Chromaprint and PCM path on the original 1 Hz regression."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Requires FFmpeg and ffprobe")
    for option, feature in [("-muxers", "chromaprint"), ("-encoders", "libmp3lame")]:
        available = subprocess.run(
            ["ffmpeg", "-hide_banner", option], capture_output=True, text=True, check=True
        )
        if feature not in available.stdout:
            pytest.skip(f"FFmpeg lacks {feature}")
    root = tmp_path / "music"
    root.mkdir()
    settings = Settings(
        _env_file=None, library_dir=root, data_dir=tmp_path / "data", preset="archive"
    )
    t = np.arange(8 * pairing.RATE) / pairing.RATE
    for name, hz in [("master", 440), ("neighbor", 441)]:
        audio = (8000 * np.sin(2 * np.pi * hz * t)).astype("<i2")
        with wave.open(str(root / f"{name}.wav"), "wb") as stream:
            stream.setparams((1, 2, pairing.RATE, 0, "NONE", "not compressed"))
            stream.writeframes(audio.tobytes())
        target = "copy" if name == "master" else name
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(root / f"{name}.wav"),
                "-c:a",
                "libmp3lame",
                str(root / f"{target}.mp3"),
            ],
            check=True,
        )
    (root / "neighbor.wav").unlink()
    with writer(settings) as db:
        assert scan_locked(db, settings)["errors"] == 0
        result = pairing.run_format_pairing(db, settings)
        assert not result["unavailable"]
        assert result["paired"] == 1
        row = db.execute("""SELECT a.rel_path,b.rel_path FROM format_pairs p
            JOIN tracks a ON a.id=p.lossy_track_id JOIN tracks b ON b.id=p.master_track_id""").fetchone()
        assert tuple(row) == ("copy.mp3", "master.wav")

        def no_decode(*args, **kwargs):
            pytest.fail("Unchanged pairing launched FFmpeg")

        monkeypatch.setattr(pairing.subprocess, "run", no_decode)
        assert pairing.run_format_pairing(db, settings) == result
