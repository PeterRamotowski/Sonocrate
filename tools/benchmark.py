"""Measure full preview runs in disposable catalogs, optionally expanding repeated paths."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from sonocrate.config import Settings
from sonocrate.pipeline.scan import inventory

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("library", type=Path)
parser.add_argument(
    "--models", required=True, type=Path, help="Prepared ONNX and Whisper directory"
)
parser.add_argument(
    "--repeat",
    type=int,
    nargs="+",
    help="Benchmark these path counts using copies of the input corpus",
)
args = parser.parse_args()
source = args.library.resolve(strict=True)
models = args.models.resolve(strict=True)
for size in args.repeat or [None]:
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = source
        if size:
            root = base / "music"
            root.mkdir()
            files = [p for p, _ in inventory(Settings(library_dir=source))]
            if not files:
                raise SystemExit("Supply at least one audio file")
            for i in range(size):
                file = files[i % len(files)]
                target = root / f"{i}{file.suffix}"
                if i < len(files):
                    import shutil

                    shutil.copyfile(file, target)
                else:
                    os.link(root / f"{i % len(files)}{file.suffix}", target)
        data = base / "catalog"
        data.mkdir()
        (data / "models").symlink_to(models, target_is_directory=True)
        for label in ("initial", "unchanged"):
            timing = base / "time"
            proc = subprocess.run(
                [
                    "/usr/bin/time",
                    "-o",
                    str(timing),
                    "-f",
                    "%e %M",
                    "sonocrate",
                    "run",
                    str(root),
                    "--data",
                    str(data),
                ],
                env=dict(os.environ, SONOCRATE_OFFLINE="true", NO_COLOR="1"),
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
            result = json.loads(proc.stdout.split("\n", 1)[1])
            print(
                label,
                timing.read_text().strip(),
                result["scan"]["scanned"],
                result["analyze"]["analyzed"],
                result["curate"],
                flush=True,
            )
