"""Stage 2: Acoustic format pairing + local DSP & Essentia ONNX analysis.

Extracts:
  - Acoustic lossless (WAV/FLAC/AIFF) <-> lossy (MP3/M4A/OGG) pairing
  - DSP features: BPM, musical key & Camelot code, RMS/peak, clipping ratio,
    dynamic range, ending-fade score, brightness, within-song structural evolution
  - Local Essentia ONNX (~24 MB total, CPU):
      * discogs-effnet (1280-d sonic embedding + 400 genres)
      * voice_instrumental (vocal probability mean & p90)
      * mtg_jamendo_moodtheme (56 mood/theme tags)
      * mtg_jamendo_instrument (40 instrument tags, reusing EffNet embeddings)
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import multiprocessing
import os
import re
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort

from sonocrate.config import Settings
from sonocrate.models import ensure_models, feature_version
from sonocrate.pipeline.cache import cache, lookup, save
from sonocrate.pipeline.pairing import run_format_pairing

MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

CAMELOT_MAJOR = {
    "C": "8B",
    "G": "9B",
    "D": "10B",
    "A": "11B",
    "E": "12B",
    "B": "1B",
    "F#": "2B",
    "C#": "3B",
    "Ab": "4B",
    "Eb": "5B",
    "Bb": "6B",
    "F": "7B",
}
CAMELOT_MINOR = {
    "A": "8A",
    "E": "9A",
    "B": "10A",
    "F#": "11A",
    "C#": "12A",
    "Ab": "1A",
    "Eb": "2A",
    "Bb": "3A",
    "F": "4A",
    "C": "5A",
    "G": "6A",
    "D": "7A",
}

_WORKER_MODELS: dict[str, Any] = {}


def decode_audio_ffmpeg(
    path: Path, sr: int = 16000, max_seconds: float = 300, start: float = 0
) -> np.ndarray:
    """Decode any audio file to float32 mono numpy array via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
    ]
    cmd.extend(["-t", str(max_seconds)])
    cmd.extend(["-f", "f32le", "pipe:1"])
    proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace")[:200])
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _init_worker(model_paths: dict[str, tuple[str, str]], device="cpu") -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_CACHE_DIR"] = f"/tmp/numba_cache_{os.getpid()}"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    for key in ("effnet", "voice", "mood", "instrument"):
        onnx_p, json_p = model_paths[key]
        provider = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise ValueError(f"{provider} is unavailable. Check the inference runtime.")
        sess = ort.InferenceSession(onnx_p, sess_options=opts, providers=[provider])
        if provider not in sess.get_providers():
            raise ValueError(f"Failed to initialize {provider}")
        labels = json.loads(Path(json_p).read_text())["classes"]
        count = {"effnet": 400, "voice": 2, "mood": 56, "instrument": 40}[key]
        inputs = [("melspectrogram", [128, 96])] if key == "effnet" else [("embeddings", [1280])]
        outputs = [("activations", [count])]
        if key == "effnet":
            outputs.append(("embeddings", [1280]))
        for actual, expected in ((sess.get_inputs(), inputs), (sess.get_outputs(), outputs)):
            if (
                [(x.name, x.shape[1:]) for x in actual] != expected
                or len(labels) != count
                or any(x.type != "tensor(float)" for x in actual)
            ):
                raise ValueError(f"Unexpected {key} model contract")
        _WORKER_MODELS[key] = sess
        _WORKER_MODELS[f"{key}_input"] = sess.get_inputs()[0].name
        _WORKER_MODELS[f"{key}_labels"] = labels


def estimate_key(y: np.ndarray, sr: int) -> tuple[str, str]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=1024)
    chroma_mean = chroma.mean(axis=1)
    if np.linalg.norm(chroma_mean) < 1e-8:
        return "Unknown", "Unknown"
    best_score = -1e9
    best_key, best_cam = "C major", "8B"
    for shift in range(12):
        maj = float(np.corrcoef(chroma_mean, np.roll(MAJOR_PROFILE, shift))[0, 1])
        if maj > best_score:
            best_score = maj
            p = PITCH_NAMES[shift]
            best_key, best_cam = f"{p} major", CAMELOT_MAJOR[p]
        mn = float(np.corrcoef(chroma_mean, np.roll(MINOR_PROFILE, shift))[0, 1])
        if mn > best_score:
            best_score = mn
            p = PITCH_NAMES[shift]
            best_key, best_cam = f"{p} minor", CAMELOT_MINOR[p]
    return best_key, best_cam


def compute_evolution_score(y: np.ndarray, sr: int = 16000) -> float:
    """Measure section-to-section contrast across 15s windows (0..100) to distinguish arcs from loops."""
    win = sr * 15
    n_wins = y.size // win
    if n_wins < 4:
        return 40.0
    segs = [y[i * win : (i + 1) * win] for i in range(n_wins)]
    rms_vals = [float(20.0 * np.log10(np.sqrt(np.mean(s * s)) + 1e-7)) for s in segs]
    cent_vals = [float(np.mean(librosa.feature.spectral_centroid(y=s, sr=sr))) for s in segs]
    chromas = []
    for s in segs:
        c = librosa.feature.chroma_stft(y=s, sr=sr).mean(axis=1)
        chromas.append(c / (np.linalg.norm(c) + 1e-8))

    body_rms = rms_vals[1:-1] if len(rms_vals) > 3 else rms_vals
    e_std = float(np.std(body_rms))
    c_cv = float(np.std(cent_vals) / (np.mean(cent_vals) + 1e-6))
    c_mat = np.stack(chromas)
    sim_c = c_mat @ c_mat.T
    harm_var = float(1.0 - np.mean(sim_c[np.triu_indices(len(chromas), k=1)]))

    evo = (
        min(e_std / 5.0, 1.0) * 35.0
        + min(c_cv / 0.28, 1.0) * 30.0
        + min(harm_var / 0.16, 1.0) * 35.0
    )
    return round(evo, 2)


def compute_effnet_patches(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute Essentia-compatible 96-band log-mel patches of shape (N, 128, 96)."""
    import essentia.standard as es

    if sr != 16000:
        raise ValueError("EffNet requires 16 kHz audio")
    frontend = es.TensorflowInputMusiCNN()
    log_mel = np.stack(
        [
            frontend(frame)
            for frame in es.FrameGenerator(y, frameSize=512, hopSize=256, startFromZero=False)
        ]
    )
    n_frames = log_mel.shape[0]
    patch_len, hop = 128, 62
    if n_frames < patch_len:
        pad = np.zeros((patch_len - n_frames, 96), dtype=np.float32)
        return np.vstack([log_mel, pad])[np.newaxis, :, :]
    starts = list(range(0, n_frames - patch_len + 1, hop))
    if len(starts) > 64:
        idx = np.linspace(0, len(starts) - 1, 64, dtype=int)
        starts = [starts[i] for i in idx]
    return np.stack([log_mel[s : s + patch_len, :] for s in starts], axis=0)


def integrated_loudness(path, duration):
    """EBU R128 over the full first audio stream, before mono resampling."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-af",
            "ebur128=framelog=verbose",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=max(60, duration),
        text=True,
        errors="replace",
    )
    matches = re.findall(r"I:\s+(-?[\d.]+) LUFS", result.stderr)
    return float(matches[-1]) if matches else None


def _analyze_one(task: tuple[int, str, float]) -> dict[str, Any]:
    track_id, abs_path, duration = task
    try:
        if duration > 300:
            y = np.concatenate(
                [
                    decode_audio_ffmpeg(Path(abs_path), 16000, 100, t)
                    for t in (0, (duration - 100) / 2, duration - 100)
                ]
            )
        else:
            y = decode_audio_ffmpeg(Path(abs_path), sr=16000)
        if y.size < 16000:
            return {"track_id": track_id, "error": "Audio shorter than 1s"}

        # Objective DSP quality metrics
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(y * y)) + 1e-9))
        peak_db = float(20.0 * np.log10(np.max(np.abs(y)) + 1e-9))
        clipping_ratio = float(np.mean(np.abs(y) >= 0.999))

        frame_rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=1024)[0]
        frame_db = 20.0 * np.log10(frame_rms + 1e-7)
        dynamic_range_db = float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10))

        tail_samples = min(y.size, 16000 * 2)
        tail_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(y[-tail_samples:] ** 2)) + 1e-7))
        ending_fade_score = float(np.median(frame_db) - tail_rms_db)

        mid_len = min(y.size, 16000 * 120)
        start = max(0, (y.size - mid_len) // 2)
        y_mid = y[start : start + mid_len]
        tempo, _ = librosa.beat.beat_track(y=y_mid, sr=16000)
        bpm = float(np.asarray(tempo).reshape(-1)[0])
        key_name, camelot = estimate_key(y_mid, 16000)
        brightness_hz = float(np.mean(librosa.feature.spectral_centroid(y=y_mid, sr=16000)))
        evolution_score = compute_evolution_score(y, sr=16000)

        # Local Essentia ONNX inference (all 4 heads share the same EffNet forward pass)
        patches = compute_effnet_patches(y, sr=16000)
        genre_acts, embs = _WORKER_MODELS["effnet"].run(
            None, {_WORKER_MODELS["effnet_input"]: patches}
        )
        mean_emb = embs.mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_emb))
        if norm > 1e-8:
            mean_emb = mean_emb / norm

        mean_genres = genre_acts.mean(axis=0)
        g_labels = _WORKER_MODELS["effnet_labels"]
        top_genres = [
            [g_labels[i], round(float(mean_genres[i]), 4)]
            for i in np.argsort(mean_genres)[::-1][:8]
        ]

        v_acts = _WORKER_MODELS["voice"].run(None, {_WORKER_MODELS["voice_input"]: embs})[0]
        v_idx = _WORKER_MODELS["voice_labels"].index("voice")
        v_probs = v_acts[:, v_idx]
        voice_prob_mean = float(np.mean(v_probs))
        voice_prob_p90 = float(np.percentile(v_probs, 90))

        m_acts = _WORKER_MODELS["mood"].run(None, {_WORKER_MODELS["mood_input"]: embs})[0]
        mean_moods = m_acts.mean(axis=0)
        m_labels = _WORKER_MODELS["mood_labels"]
        top_moods = [
            [m_labels[i], round(float(mean_moods[i]), 4)] for i in np.argsort(mean_moods)[::-1][:6]
        ]

        i_acts = _WORKER_MODELS["instrument"].run(None, {_WORKER_MODELS["instrument_input"]: embs})[
            0
        ]
        mean_inst = i_acts.mean(axis=0)
        i_labels = _WORKER_MODELS["instrument_labels"]
        top_instruments = [
            [i_labels[i], round(float(mean_inst[i]), 4)] for i in np.argsort(mean_inst)[::-1][:8]
        ]

        return {
            "track_id": track_id,
            "bpm": round(bpm, 2),
            "key_name": key_name,
            "camelot": camelot,
            "lufs": integrated_loudness(abs_path, duration),
            "rms_db": round(rms_db, 2),
            "peak_db": round(peak_db, 2),
            "clipping_ratio": round(clipping_ratio, 6),
            "dynamic_range_db": round(dynamic_range_db, 2),
            "ending_fade_score": round(ending_fade_score, 2),
            "brightness_hz": round(brightness_hz, 1),
            "evolution_score": evolution_score,
            "voice_prob_mean": round(voice_prob_mean, 4),
            "voice_prob_p90": round(voice_prob_p90, 4),
            "top_genres_json": json.dumps(top_genres),
            "top_moods_json": json.dumps(top_moods),
            "top_instruments_json": json.dumps(top_instruments),
            "embedding": mean_emb.tobytes(),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - isolate third-party model failures per track
        return {"track_id": track_id, "error": f"{type(exc).__name__}: {exc}"[:300]}


def run_analyze(
    conn: sqlite3.Connection, settings: Settings, limit: int | None = None, *, progress=None
) -> dict[str, Any]:
    """Compare encodings and analyze each distinct audio input, including review candidates."""
    pair_stats = run_format_pairing(conn, settings)
    version = feature_version() + ":" + settings.device
    conn.execute("DELETE FROM audio_features WHERE version IS NOT ?", (version,))
    pending = conn.execute("""SELECT id,rel_path,digest,duration_sec FROM tracks
        WHERE available AND probe_error IS NULL AND id NOT IN
        (SELECT track_id FROM audio_features WHERE error IS NULL) ORDER BY id""").fetchall()
    tasks = []
    failures = {}
    analyzed = 0
    now = dt.datetime.now(dt.UTC).isoformat()

    def store(track_id, values):
        values = dict(values, track_id=track_id, version=version, analyzed_at=now)
        columns = ",".join(values)
        params = ",".join(":" + k for k in values)
        conn.execute(f"INSERT OR REPLACE INTO audio_features ({columns}) VALUES ({params})", values)

    with cache(settings) as db:
        groups = {}
        for r in pending[:limit]:
            groups.setdefault(version + r["digest"], []).append(r)
        keys = {}
        for key, group in groups.items():
            raw = lookup(db, key)
            if raw:
                values = json.loads(raw)
                values["embedding"] = bytes.fromhex(values["embedding"])
                for r in group:
                    store(r["id"], values)
            else:
                r = group[0]
                keys[r["id"]] = key
                tasks.append(
                    (
                        r["id"],
                        str(settings.library_dir.resolve() / r["rel_path"]),
                        r["duration_sec"],
                    )
                )
        if tasks:
            model_paths = ensure_models(settings.models_dir, offline=settings.offline)
            str_paths = {k: (str(v[0]), str(v[1])) for k, v in model_paths.items()}
            workers = max(1, min(settings.workers, len(tasks)))
            initargs = (str_paths, settings.device)
            if progress:
                progress(0, len(tasks), None)
            if workers == 1:
                _init_worker(*initargs)
                results_iter = (_analyze_one(t) for t in tasks)
                pool_ctx = None
            else:
                pool_ctx = concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_worker,
                    initargs=initargs,
                )
                results_iter = pool_ctx.map(_analyze_one, tasks)

            try:
                for done, res in enumerate(results_iter, 1):
                    if progress:
                        progress(done, len(tasks), groups[keys[res["track_id"]]][0]["rel_path"])
                    key = keys[res.pop("track_id")]
                    if not res.get("error"):
                        analyzed += 1
                        save(db, key, json.dumps(res | {"embedding": res["embedding"].hex()}))
                    for r in groups[key]:
                        if res.get("error"):
                            failures[r["rel_path"]] = res["error"]
                        store(r["id"], res)
            finally:
                if pool_ctx is not None:
                    pool_ctx.shutdown(wait=True)
    conn.commit()
    success = conn.execute(
        "SELECT count(*) FROM tracks t JOIN audio_features f ON t.id=f.track_id WHERE available AND probe_error IS NULL AND f.error IS NULL"
    ).fetchone()[0]
    return {
        "pairing": pair_stats,
        "analyzed": analyzed,
        "cached": success - analyzed,
        "successful": success,
        "errors": len(failures),
        "failures": failures,
        "skipped": max(0, len(pending) - len(pending[:limit])),
    }
