"""Library-relative filesystem operations anchored to directory descriptors."""

import os
from contextlib import contextmanager
from pathlib import Path

from sonocrate.catalog import Conflict


@contextmanager
def parent(root, dst, create=False):
    """Anchor changes at an open directory, refusing symlinks at every level."""
    path = Path(dst)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise Conflict(f"Unsafe destination {dst}")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in path.parts[:-1]:
            if create:
                try:
                    os.mkdir(part, dir_fd=fd)
                    os.fsync(fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, path.name
    finally:
        os.close(fd)


def stamp(fd, name):
    try:
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        return f"{info.st_dev}:{info.st_ino}:{info.st_mtime_ns}:{info.st_size}"
    except FileNotFoundError:
        return None
