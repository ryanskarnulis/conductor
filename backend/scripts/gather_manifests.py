"""Copy every app's ``app.yaml``, and nothing else, to where conductor reads it (#348).

Runs in its own container (``manifests`` in docker-compose.yml), the only one
that sees the whole deploy folder. The backend sees only the copies, so the
private files beside a manifest are out of its reach. Repeats every second: a
new, changed or removed app is picked up without a deploy.

Links are never followed: an ``app.yaml`` (or app folder) that is a link could
point at a private file. Standard library only.
"""

from __future__ import annotations

import errno
import os
import shutil
import stat
import sys
import time
from pathlib import Path

MANIFEST = "app.yaml"
STARTED = ".gathered"  # says when the last good pass began; the backend waits for a new one
_NO_LINKS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


class Refused(Exception):
    """It could be, or lead to, something other than the app's own manifest."""


def read_manifest(source: Path, app: str) -> bytes | None:
    """``source/app/app.yaml``, or ``None`` when there isn't one.

    Raises ``Refused``, or ``OSError`` when it can't be read just now."""
    try:
        folder = os.open(source / app, _NO_LINKS | os.O_DIRECTORY)
    except FileNotFoundError:
        return None
    except NotADirectoryError:
        if (source / app).is_symlink():
            raise Refused("the folder is a link") from None
        return None  # a plain file
    try:
        file = os.open(MANIFEST, _NO_LINKS, dir_fd=folder)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENXIO):
            raise Refused("a link or a socket") from None
        raise
    finally:
        os.close(folder)
    try:
        about = os.fstat(file)
        if not stat.S_ISREG(about.st_mode):
            raise Refused("not a regular file")
        if about.st_nlink != 1:
            raise Refused("the same file has another name too")
        with os.fdopen(file, "rb", closefd=False) as handle:
            return handle.read()
    finally:
        os.close(file)


def gather(source: Path, target: Path) -> dict[str, str]:
    """Make ``target`` hold exactly the manifests in ``source``.

    Returns the apps whose manifest was refused, with why. One that can't be
    read just now keeps its last copy, and raises ``OSError`` once the others
    are done. If it never had one, it is only skipped."""
    skipped: dict[str, str] = {}
    unread: dict[str, str] = {}
    found = {STARTED, f"{STARTED}-new"}
    for app in sorted(os.listdir(source)):
        try:
            content = read_manifest(source, app)
        except Refused as exc:
            skipped[app] = str(exc)
            continue
        except OSError as exc:
            known = (target / app / MANIFEST).exists()
            (unread if known else skipped)[app] = str(exc)
            found.add(app)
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
    if unread:
        raise OSError(f"kept the last copies of {unread}")
    return skipped


def main(source: Path, target: Path, done: Path, every: float) -> None:
    """Gather forever. ``done`` is for the healthcheck: this container's own, so
    not left from one before it. Both marks stay old while a copy can't be renewed."""
    before: dict[str, str] = {}
    failed = ""
    while True:
        began = time.time()
        try:
            skipped = gather(source, target)
        except OSError as exc:
            # Keep the last good copies, go unhealthy, and try again.
            if str(exc) != failed:
                print(f"could not gather: {exc}", flush=True)
            failed = str(exc)
        else:
            for app in skipped:
                if skipped[app] != before.get(app):
                    print(f"skipped {app}/{MANIFEST}: {skipped[app]}", flush=True)
            before, failed = skipped, ""
            # Whole and with its time, so the backend never sees a newer one.
            new = target / f"{STARTED}-new"
            new.touch()
            os.utime(new, (began, began))
            new.replace(target / STARTED)
            done.touch()
        time.sleep(every)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path("/tmp/done"), every=1)
