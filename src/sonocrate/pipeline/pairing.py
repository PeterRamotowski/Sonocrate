"""Duration and Chromaprint retrieval followed by independent PCM verification."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO

import numpy as np
from scipy.signal import correlate

from sonocrate.config import Settings
from sonocrate.pipeline.cache import cache, lookup, save
from sonocrate.versions import FINGERPRINT_VERSION, VERIFY_VERSION

RATE = 16000
BLOCK = 2 * RATE
MAX_DELAY = RATE // 4
SILENCE = 1e-4

LOSSY = {"mp3", "aac", "vorbis", "opus", "mp2", "ac3"}
FFMPEG = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]


@dataclass(frozen=True, slots=True)
class Recording:
    id: int
    rel_path: str
    digest: str
    duration_sec: float
    codec_name: str
    channels: int

    @property
    def lossless(self):
        return self.codec_name in {"flac", "alac"} or self.codec_name.startswith("pcm_")


@dataclass(frozen=True, slots=True)
class Evidence:
    score: float
    lag: int
    blocks: int
    reason: str = ""


def fingerprint(db, root: Path, track: Recording) -> bytes:
    key = f"{FINGERPRINT_VERSION}:{track.digest}"
    raw = lookup(db, key)
    if raw is None:
        proc = subprocess.run(
            [
                *FFMPEG,
                "-i",
                str(root / track.rel_path),
                "-map",
                "0:a:0",
                "-t",
                "90",
                "-ac",
                "1",
                "-ar",
                "11025",
                "-f",
                "chromaprint",
                "-algorithm",
                "1",
                "-fp_format",
                "raw",
                "pipe:1",
            ],
            capture_output=True,
            timeout=60,
            check=True,
        )
        raw = proc.stdout
        save(db, key, raw)
    return raw


def affinity(left: bytes, right: bytes) -> float:
    """Compare raw 32-bit subfingerprints with a small tolerance for encoder delay."""
    length = min(len(left), len(right))
    if length < 32:
        return 0.0
    best = 0.0
    for shift in range(-8, 9, 4):
        a, b = max(shift, 0), max(-shift, 0)
        size = min(len(left) - a, len(right) - b)
        xor = int.from_bytes(left[a : a + size], "little") ^ int.from_bytes(
            right[b : b + size], "little"
        )
        best = max(best, 1 - xor.bit_count() / (size * 8))
    return best


def decode(path: Path, out: BinaryIO, duration: float):
    # Disk-backed PCM bounds resident memory independently of recording length.
    subprocess.run(
        [
            *FFMPEG,
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdout=out,
        stderr=subprocess.PIPE,
        timeout=max(60, duration),
        check=True,
    )
    out.seek(0)


def read_pcm(stream: BinaryIO, n: int) -> np.ndarray:
    samples = np.frombuffer(stream.read(n * 8), dtype="<f4").reshape(-1, 2)
    if not np.isfinite(samples).all():
        raise ValueError("Non-finite samples in decoded audio")
    return samples


def alignment(x: np.ndarray, y: np.ndarray) -> int:
    """Choose one offset for both channels and the entire recording."""
    size = min(len(x), len(y))
    corr = sum(correlate(x[:size, c], y[:size, c], method="fft") for c in range(2))
    peak = corr[size - 1 - MAX_DELAY : size + MAX_DELAY]
    # Prefer zero over a nearly equivalent period on sustained tones.
    if peak[MAX_DELAY] >= 0.999 * peak.max():
        return 0
    return int(peak.argmax()) - MAX_DELAY


FRAME = RATE // 20  # 50 ms
RINGING = RATE // 100  # 10 ms adjacent to an aligned boundary


def padding(extra: np.ndarray, adjacent: np.ndarray) -> bool:
    """Samples ordered outwards from the cut. Allow quiet codec ringing only at the cut."""
    if not extra.size or np.max(np.abs(extra)) <= SILENCE:
        return True
    if len(extra) > RINGING and np.max(np.abs(extra[RINGING:])) > SILENCE:
        return False
    return bool(np.sum(extra[:RINGING] ** 2) < 0.01 * np.sum(adjacent**2))


@dataclass(slots=True)
class LevelRange:
    """Track relative gain over time without storing the full recording."""

    low: float = float("inf")
    high: float = -float("inf")

    def consistent(self, a: np.ndarray, b: np.ndarray) -> bool:
        # Keep the partial final frame. A gain change in either channel matters.
        starts = np.arange(0, len(a), FRAME)
        lengths = np.diff(np.append(starts, len(a)))[:, None]
        x, y = (np.add.reduceat(z * z, starts, axis=0) / lengths for z in (a, b))
        power = np.maximum(x, y)
        db = 10 * np.log10((x + 1e-14) / (y + 1e-14))
        active = power > SILENCE**2
        if active.any():
            self.low = min(self.low, float(db[active].min()))
            self.high = max(self.high, float(db[active].max()))
            if self.high - self.low > 4:
                return False
        # Below the normal signal floor require sustained divergence, not a single
        # quiet quantization difference. Ignore frames below -100 dBFS.
        if self.low <= self.high:
            quiet = (power > 1e-10) & ~active
            outliers = quiet & ((db < self.low - 10) | (db > self.high + 10))
            if np.any(outliers[1:] & outliers[:-1]):
                return False
        return True


def verify_pcm(left: BinaryIO, right: BinaryIO) -> Evidence:
    lag = blocks = 0
    score = 1.0
    while True:
        pos = left.tell()
        x, y = read_pcm(left, BLOCK), read_pcm(right, BLOCK)
        if min(len(x), len(y)) < RATE:
            return Evidence(0, 0, 0, "Too little signal for alignment")
        if np.max(abs(x)) > SILENCE or np.max(abs(y)) > SILENCE:
            lag = alignment(x, y)
            break
    left.seek(pos + 8 * max(0, lag))
    right.seek(pos + 8 * max(0, -lag))
    prefix = x[:lag] if lag > 0 else y[:-lag]
    adjacent = x[lag : lag + FRAME] if lag > 0 else y[-lag : -lag + FRAME]
    if not padding(prefix[::-1], adjacent):
        return Evidence(0, lag, 0, "Unmatched introduction")
    levels = LevelRange()
    previous = (np.empty((0, 2)), np.empty((0, 2)))
    while True:
        x, y = read_pcm(left, BLOCK), read_pcm(right, BLOCK)
        size = min(len(x), len(y))
        if len(x) != len(y):
            tail = x[size:] if len(x) > size else y[size:]
            channel = 0 if len(x) > size else 1
            adjacent = (x if channel == 0 else y)[max(0, size - FRAME) : size]
            if not padding(tail, adjacent if size else previous[channel]):
                return Evidence(0, lag, blocks, "Unmatched ending")
        if not size:
            if not len(x) and not len(y):
                break
            continue
        a, b = x[:size].astype(np.float64), y[:size].astype(np.float64)
        previous = (a[-FRAME:], b[-FRAME:])
        if not levels.consistent(a, b):
            return Evidence(0, lag, blocks, "Local level change")
        xx, yy = (np.sum(z * z, axis=0) for z in (a, b))
        active = np.maximum(xx, yy) > size * SILENCE**2
        if not active.any():
            continue
        if np.any(np.minimum(xx, yy)[active] <= size * SILENCE**2):
            return Evidence(0, lag, blocks, "Signal missing in one recording")
        similarity = np.sum(a * b, axis=0)[active] / np.sqrt(xx[active] * yy[active])
        score = min(score, float(similarity.min()))
        blocks += 1
    if blocks < 2:
        return Evidence(0, lag, blocks, "Insufficient active audio")
    return Evidence(score, lag, blocks)


def verify_pair(db, root: Path, track: Recording, master: Recording) -> Evidence:
    key = f"{VERIFY_VERSION}:{track.digest}:{master.digest}"
    raw = lookup(db, key)
    if raw is not None:
        return Evidence(**json.loads(raw))
    if track.channels != master.channels or track.channels not in (1, 2):
        return Evidence(0, 0, 0, "Unsupported channel comparison")
    with TemporaryFile() as x, TemporaryFile() as y:
        decode(root / track.rel_path, x, track.duration_sec)
        decode(root / master.rel_path, y, master.duration_sec)
        evidence = verify_pcm(x, y)
    save(db, key, json.dumps(asdict(evidence)))
    return evidence


def run_format_pairing(conn: sqlite3.Connection, settings: Settings) -> dict:
    root = settings.library_dir.resolve()
    rows = [
        Recording(*r)
        for r in conn.execute("""SELECT id,rel_path,digest,duration_sec,codec_name,channels
        FROM tracks WHERE available AND probe_error IS NULL AND duration_sec>0 AND review_reason IS NULL
        ORDER BY duration_sec,id""")
    ]
    # Compare one representative per byte identity. Exact copies are handled by selection.
    unique = {}
    copies = {}
    for row in rows:
        unique.setdefault(row.digest, row)
        copies.setdefault(row.digest, []).append(row)
    recordings = list(unique.values())
    durations = [r.duration_sec for r in recordings]
    delta = settings.thresholds.wav_mp3_max_duration_diff
    pairs, conflicts, comparisons, ambiguous = [], [], [], []
    failures = {}
    candidates = 0
    with cache(settings) as db:
        for i, track in enumerate(recordings):
            matches = []
            left = None
            start = bisect_left(durations, track.duration_sec - delta)
            stop = bisect_right(durations, track.duration_sec + delta)
            for j in range(start, stop):
                master = recordings[j]
                cross = track.codec_name in LOSSY and master.lossless
                if not cross and (j <= i or master.lossless != track.lossless):
                    continue
                try:
                    if left is None:
                        left = fingerprint(db, root, track)
                    right = fingerprint(db, root, master)
                    if affinity(left, right) < 0.75:
                        continue
                    candidates += 1
                    evidence = verify_pair(db, root, track, master)
                except (ValueError, OSError, subprocess.SubprocessError) as exc:
                    error = getattr(exc, "stderr", None)
                    failures[track.rel_path] = (
                        error.decode(errors="replace")[:500] if error else str(exc)
                    )
                    break
                reason = evidence.reason
                if not reason and evidence.score < settings.thresholds.wav_mp3_sim_threshold:
                    reason = "Waveforms disagree"
                if reason:
                    conflicts.append(
                        {
                            "source": track.rel_path,
                            "master": master.rel_path,
                            **asdict(evidence),
                            "reason": reason,
                        }
                    )
                elif cross:
                    matches.append((master, evidence.score))
                comparisons.append(
                    (
                        track.id,
                        master.id,
                        evidence.score,
                        evidence.lag,
                        reason
                        or ("Alternate encoding" if cross else "Similar encoding · review only"),
                    )
                )
            if len(matches) > 1:
                ambiguous.extend(r.id for r in copies[track.digest])
            elif matches:
                master, score = matches[0]
                for r in copies[track.digest]:
                    pairs.append(
                        (
                            r.id,
                            master.id,
                            score,
                            abs(r.duration_sec - master.duration_sec),
                            int(Path(r.rel_path).parent == Path(master.rel_path).parent),
                        )
                    )
    with conn:
        conn.execute("DELETE FROM format_pairs")
        conn.execute("DELETE FROM comparisons")
        conn.executemany("INSERT INTO comparisons VALUES(?,?,?,?,?)", comparisons)
        conn.executemany(
            "UPDATE tracks SET review_reason='Multiple matching masters. Review before selecting.' WHERE id=?",
            [(i,) for i in ambiguous],
        )
        conn.executemany("INSERT INTO format_pairs VALUES(?,?,?,?,?)", pairs)
    return {
        "paired": len(pairs),
        "ambiguous": len(ambiguous),
        "orphan_lossy": sum(r.codec_name in LOSSY for r in rows) - len(pairs),
        "candidates": candidates,
        "unavailable": failures,
        "conflicts": conflicts,
    }
