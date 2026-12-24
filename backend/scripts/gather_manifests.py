"""Copy every app's ``app.yaml``, and nothing else, to where conductor reads it (#348).

Runs in its own container (``manifests`` in docker-compose.yml), the only one
that sees the whole deploy folder. The backend sees only the copies, so the
private files beside a manifest are out of its reach. Repeats every few
seconds: a new, changed or removed app is picked up without a deploy.

Links are never followed: an ``app.yaml`` (or app folder) that is a link could
point at a private file. Standard library only.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from pathlib import Path

MANIFEST = "app.yaml"
_NO_LINKS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def read_manifest(source: Path, app: str) -> bytes | None:
    """``source/app/app.yaml``, or ``None`` when there isn't one.

    Raises ``OSError`` when there is one that must not or cannot be read."""
    try:
        folder = os.open(source / app, _NO_LINKS | os.O_DIRECTORY)
    except FileNotFoundError:
        return None
    except NotADirectoryError:
        if (source / app).is_symlink():
            raise
        return None  # a plain file
    try:
        file = os.open(MANIFEST, _NO_LINKS, dir_fd=folder)
    except FileNotFoundError:
        return None
    finally:
        os.close(folder)
    try:
        if not stat.S_ISREG(os.fstat(file).st_mode):
            raise OSError("not a regular file")
        with os.fdopen(file, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(file)


def gather(source: Path, target: Path) -> dict[str, str]:
    """Make ``target`` hold exactly the manifests in ``source``.

    Returns the apps whose manifest was refused or unreadable, with why."""
    skipped: dict[str, str] = {}
    found: set[str] = set()
    for app in sorted(os.listdir(source)):
        try:
            content = read_manifest(source, app)
        except OSError as exc:
            skipped[app] = str(exc)
            continue
        if content is None:
            continue
        found.add(app)
        copy = target / app / MANIFEST
        if copy.is_file() and copy.read_bytes() == content:
            continue
        copy.parent.mkdir(exist_ok=True)
        # Swapped in whole, so the backend never reads half a file.
        partial = copy.with_name("partial")
        partial.write_bytes(content)
        partial.replace(copy)
        print(f"copied {app}/{MANIFEST}", flush=True)
    for old in set(os.listdir(target)) - found:
        shutil.rmtree(target / old)
        print(f"removed {old}", flush=True)
    return skipped


def main(source: Path, target: Path, done: Path, every: float) -> None:
    """Gather forever; ``done`` is touched after each pass, for the healthcheck."""
    before: dict[str, str] = {}
    while True:
        try:
            skipped = gather(source, target)
        except OSError as exc:
            # Keep the last good copies, go unhealthy, and try again.
            print(f"could not gather: {exc}", flush=True)
        else:
            for app in skipped:
                if skipped[app] != before.get(app):
                    print(f"skipped {app}/{MANIFEST}: {skipped[app]}", flush=True)
            before = skipped
            done.touch()
        time.sleep(every)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path("/tmp/done"), every=5)
