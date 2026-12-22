"""Generate controlled full-duration variants in a new directory and score pairing by preset."""

import argparse
import json
import subprocess
from pathlib import Path

from sonocrate.catalog import writer
from sonocrate.config import PRESETS, Settings
from sonocrate.pipeline.pairing import run_format_pairing
from sonocrate.pipeline.scan import scan_locked


def convert(source, dest, *args):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            *args,
            "-map_metadata",
            "-1",
            str(dest),
        ],
        check=True,
    )


def corpus(folder, sources):
    labels = {}
    for i, source in enumerate(sources):
        master = folder / f"{i}.wav"
        convert(source, master, "-ac", "2", "-ar", "44100")
        for ext, codec in [("mp3", "libmp3lame"), ("m4a", "aac"), ("opus", "libopus")]:
            name = f"{i}.{ext}"
            convert(master, folder / name, "-c:a", codec, "-b:a", "160k")
            labels[name] = master.name
        for kind, effect in [
            ("mute", "volume=0:enable=between(t\\,20\\,20.2)"),
            ("fade", "areverse,afade=in:d=2,areverse"),
            ("edit", "volume=-1:enable=between(t\\,25\\,25.25)"),
        ]:
            name = f"{i}-{kind}.mp3"
            convert(master, folder / name, "-af", effect, "-b:a", "192k")
            labels[name] = None
        name = f"{i}-remix.mp3"
        convert(
            master,
            folder / name,
            "-stream_loop",
            "-1",
            "-i",
            str(sources[(i + 1) % len(sources)]),
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.6",
            "-b:a",
            "192k",
        )
        labels[name] = None
    return labels


def score(base, sources):
    folder = base / "music"
    folder.mkdir(parents=True)
    labels = corpus(folder, sources)
    (base / "expected.json").write_text(json.dumps(labels, indent=2))
    for preset in PRESETS:
        s = Settings(_env_file=None, library_dir=folder, data_dir=base / "data", preset=preset)
        with writer(s) as db:
            report = scan_locked(db, s)
            if report["failures"]:
                raise RuntimeError(report["failures"])
            stats = run_format_pairing(db, s)
            if stats["unavailable"]:
                raise RuntimeError(stats["unavailable"])
            actual = dict(
                db.execute("""SELECT a.rel_path,b.rel_path FROM format_pairs p
                JOIN tracks a ON a.id=p.lossy_track_id JOIN tracks b ON b.id=p.master_track_id""")
            )
        print(
            preset,
            json.dumps(
                {
                    "pairs": len(actual),
                    "cases": len(labels),
                    "incorrect": [k for k, v in actual.items() if labels[k] != v],
                    "missed": [k for k, v in labels.items() if v and actual.get(k) != v],
                },
                indent=2,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    if len(args.sources) < 2:
        parser.error("Supply at least two distinct songs for mixing.")
    score(args.output, args.sources)
