"""Conductor sees the fleet's app.yaml files and nothing beside them (#348).

The last test starts the real compose services on a made-up deploy folder. It
needs Docker and builds images, so it runs in CI, or by hand with
``CONDUCTOR_CONTAINER_TESTS=1``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import pytest

from app.fleet.manifests import wait_for_copies
from scripts import gather_manifests
from scripts.gather_manifests import gather

REPO = Path(__file__).resolve().parents[2]
SECRET = "made-up-private-value"


def _manifest(name: str) -> str:
    return (
        f"name: {name}\ntitle: {name.title()}\nupstream: 127.0.0.1:9\n"
        f"agent:\n  description: Does {name}.\n  api: /api/agent\n  examples: [hello]\n"
    )


def _add_app(deploy: Path, name: str) -> Path:
    app = deploy / name
    (app / "data").mkdir(parents=True)
    (app / "app.yaml").write_text(_manifest(name))
    (app / ".env").write_text(f"KEY={SECRET}\n")
    (app / "data" / "app.yaml").write_text(SECRET)
    return app


def _files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if not p.is_dir())


@pytest.fixture
def deploy(tmp_path: Path) -> Path:
    folder = tmp_path / "deploy"
    _add_app(folder, "chess")
    (folder / "runners" / "one").mkdir(parents=True)
    (folder / "runners" / "one" / ".credentials").write_text(SECRET)
    (folder / "cutover.sh").write_text(SECRET)
    return folder


@pytest.fixture
def copies(tmp_path: Path) -> Path:
    folder = tmp_path / "copies"
    folder.mkdir()
    return folder


def test_copies_only_the_manifests(deploy: Path, copies: Path) -> None:
    assert gather(deploy, copies) == {}
    assert _files(copies) == ["chess/app.yaml"]
    assert (copies / "chess" / "app.yaml").read_text() == _manifest("chess")


def test_follows_apps_as_they_come_change_and_go(deploy: Path, copies: Path) -> None:
    gather(deploy, copies)
    _add_app(deploy, "music")
    (deploy / "chess" / "app.yaml").write_text(_manifest("checkers"))
    gather(deploy, copies)
    assert _files(copies) == ["chess/app.yaml", "music/app.yaml"]
    assert (copies / "chess" / "app.yaml").read_text() == _manifest("checkers")

    (deploy / "chess" / "app.yaml").unlink()
    shutil.rmtree(deploy / "music")
    gather(deploy, copies)
    assert list(copies.iterdir()) == []


def test_an_empty_folder_is_fine(tmp_path: Path, copies: Path) -> None:
    (tmp_path / "empty").mkdir()
    assert gather(tmp_path / "empty", copies) == {}


def test_a_missing_folder_keeps_the_last_copies(deploy: Path, copies: Path) -> None:
    gather(deploy, copies)
    with pytest.raises(OSError):
        gather(deploy / "gone", copies)
    assert _files(copies) == ["chess/app.yaml"]


@pytest.mark.parametrize("target", ["../chess/.env", "/etc/hostname"])
def test_a_linked_manifest_is_refused_and_its_old_copy_dropped(
    deploy: Path, copies: Path, target: str
) -> None:
    app = _add_app(deploy, "music")
    gather(deploy, copies)
    (app / "app.yaml").unlink()
    (app / "app.yaml").symlink_to(target)
    assert list(gather(deploy, copies)) == ["music"]
    assert _files(copies) == ["chess/app.yaml"]


def test_another_name_for_a_private_file_is_refused(deploy: Path, copies: Path) -> None:
    (deploy / "sneaky").mkdir()
    os.link(deploy / "chess" / ".env", deploy / "sneaky" / "app.yaml")
    assert list(gather(deploy, copies)) == ["sneaky"]
    assert _files(copies) == ["chess/app.yaml"]


def test_one_that_cannot_be_read_just_now_keeps_its_copy(deploy: Path, copies: Path) -> None:
    gather(deploy, copies)
    _add_app(deploy, "music")
    (deploy / "chess" / "app.yaml").chmod(0)
    with pytest.raises(OSError, match="chess"):
        gather(deploy, copies)
    assert _files(copies) == ["chess/app.yaml", "music/app.yaml"]


def test_a_private_folder_that_is_no_app_is_only_skipped(deploy: Path, copies: Path) -> None:
    (deploy / "private").mkdir(mode=0)
    assert list(gather(deploy, copies)) == ["private"]
    assert _files(copies) == ["chess/app.yaml"]


def test_the_mark_says_when_the_pass_began(
    deploy: Path, copies: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An app that came during it may not be in it."""
    ended: list[float] = []

    def slow(source: Path, target: Path) -> dict[str, str]:
        time.sleep(0.3)
        ended.append(time.time())
        return {}

    def stop(_: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(gather_manifests, "gather", slow)
    with pytest.raises(KeyboardInterrupt):
        nap, pause = time.sleep, stop
        monkeypatch.setattr(gather_manifests.time, "sleep", lambda s: nap(s) if s < 1 else pause(s))
        gather_manifests.main(deploy, copies, tmp_path / "done", every=1)
    assert (copies / ".gathered").stat().st_mtime < ended[0] - 0.2


def test_startup_waits_for_a_new_copy(tmp_path: Path) -> None:
    began = time.monotonic()
    wait_for_copies(tmp_path)  # not copies at all
    assert time.monotonic() - began < 0.1

    marker = tmp_path / ".gathered"
    marker.touch()
    os.utime(marker, (1, 1))
    threading.Timer(0.5, marker.touch).start()
    wait_for_copies(tmp_path)
    assert 0.4 < time.monotonic() - began < 5

    os.utime(marker, (1, 1))
    wait_for_copies(tmp_path, seconds=0.3)  # the helper is down: go on with what's there


def test_a_linked_app_folder_is_refused(deploy: Path, copies: Path) -> None:
    (deploy / "sneaky").symlink_to("chess/data")
    assert list(gather(deploy, copies)) == ["sneaky"]
    assert _files(copies) == ["chess/app.yaml"]


def test_odd_things_named_app_yaml_do_not_stop_the_others(deploy: Path, copies: Path) -> None:
    (deploy / "folder" / "app.yaml").mkdir(parents=True)
    (deploy / "pipe").mkdir()
    os.mkfifo(deploy / "pipe" / "app.yaml")
    assert list(gather(deploy, copies)) == ["folder", "pipe"]
    assert _files(copies) == ["chess/app.yaml"]


@pytest.mark.skipif(
    os.environ.get("CONDUCTOR_CONTAINER_TESTS") != "1", reason="starts real containers"
)
def test_the_backend_container_cannot_read_a_private_file(deploy: Path) -> None:
    """The real docker-compose.yml, under its own project, image and network names."""
    _add_app(deploy, "music")
    (deploy / "sneaky").mkdir()
    (deploy / "sneaky" / "app.yaml").symlink_to("../chess/.env")
    here = deploy / "conductor"
    shutil.copytree(
        REPO / "backend", here / "backend", ignore=shutil.ignore_patterns(".*", "__pycache__")
    )
    shutil.copy(REPO / "docker-compose.yml", here)
    # Nothing here may reach the live model, voice or embeddings services.
    (here / ".env").write_text(
        "APP_ENV=production\nLLAMACPP_BASE_URL=http://127.0.0.1:9/v1\nCONDUCTOR_EMBEDDINGS=false\n"
        "SPEECH_BASE_URL=\nTTS_BASE_URL=\n"
    )
    project = f"conductor-test-{uuid.uuid4().hex[:8]}"
    images = [f"{project}-{service}" for service in ("manifests", "backend")]
    (here / "test.yml").write_text(
        f"services:\n  manifests:\n    image: {images[0]}\n  backend:\n    image: {images[1]}\n"
        "networks:\n  appnet:\n    ipam: !reset null\n"
    )

    def docker(*args: str, ok: bool = True) -> subprocess.CompletedProcess[str]:
        done = subprocess.run(["docker", *args], cwd=here, capture_output=True, text=True)
        assert not ok or done.returncode == 0, done.stdout + done.stderr
        return done

    compose = ("compose", "-p", project, "-f", "docker-compose.yml", "-f", "test.yml")

    def inside(service: str, *command: str, ok: bool = True) -> subprocess.CompletedProcess[str]:
        return docker(*compose, "exec", "-T", service, *command, ok=ok)

    def fleet_files() -> list[str]:
        return sorted(inside("backend", "find", "/fleet", "-name", "app.yaml").stdout.split())

    def agents_at_startup() -> list[str]:
        lines = docker(*compose, "logs", "--no-log-prefix", "backend").stdout.splitlines()
        starts = [json.loads(line) for line in lines if '"event": "startup"' in line]
        return sorted(starts[-1]["agents"])

    try:
        docker(*compose, "up", "-d", "--build", "--wait", "backend")
        assert fleet_files() == ["/fleet/chess/app.yaml", "/fleet/music/app.yaml"]
        assert agents_at_startup() == ["chess", "music"]

        # The helper sees the private files (so they are really there); the
        # backend finds them nowhere, under any path.
        assert SECRET in inside("manifests", "cat", "/deploy/chess/.env").stdout
        search = ["grep", "-rIl", SECRET, "/", "--exclude-dir=proc", "--exclude-dir=sys"]
        found = inside("backend", *search, "--exclude-dir=tests", ok=False).stdout
        assert found == ""

        # Nobody can write to the deploy folder, nor the backend to the copies.
        assert inside("manifests", "touch", "/deploy/x", ok=False).returncode != 0
        assert inside("backend", "touch", "/fleet/x", ok=False).returncode != 0

        # A brand new app needs only the restart it always needed.
        _add_app(deploy, "garden")
        (deploy / "music" / "app.yaml").unlink()
        docker(*compose, "restart", "backend")
        docker(*compose, "up", "-d", "--wait", "backend")
        assert agents_at_startup() == ["chess", "garden"]

        # As after a reboot: the backend is up before the helper.
        docker(*compose, "stop")
        _add_app(deploy, "music2")
        ids = [docker(*compose, "ps", "-aq", s).stdout.strip() for s in ("backend", "manifests")]
        docker("start", ids[0])
        time.sleep(2)
        docker("start", ids[1])
        docker(*compose, "up", "-d", "--wait", "backend")
        assert agents_at_startup() == ["chess", "garden", "music2"]
    finally:
        docker(*compose, "down", "-v", ok=False)
        docker("image", "rm", *images, ok=False)
