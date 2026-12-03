"""GET /api/voice/status: the route over the canonical checker (speech#14).

The servers' /health is an ``httpx.MockTransport`` fake swapped in for the
process-wide checker, so nothing real is reached. The checker's own behaviour
is covered by ``test_voice_status.py``."""

from __future__ import annotations

from collections.abc import Generator

import httpx
import pytest
from fastapi.testclient import TestClient

from app.ai import speech_client
from app.config import get_settings
from app.main import app


# --- GET /api/voice/status (the route over the canonical checker) -------------


@pytest.fixture
def health_server(monkeypatch: pytest.MonkeyPatch) -> Generator[dict[str, int], None, None]:
    """Both servers' /health behind a MockTransport, in place of the process-wide
    checker; nothing real is reached."""
    answers = {"speech": 200, "tts": 200}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(answers[request.url.host])

    fake = speech_client.VoiceStatusChecker(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(speech_client, "_checker", fake)
    yield answers


def _configure(monkeypatch: pytest.MonkeyPatch, speech: str | None, tts: str | None) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "speech_base_url", speech)
    monkeypatch.setattr(settings, "tts_base_url", tts)


def test_status_route_off_without_speech_base_url(
    monkeypatch: pytest.MonkeyPatch, health_server: dict[str, int]
) -> None:
    _configure(monkeypatch, None, "http://tts:8410/v1")
    with TestClient(app) as client:
        response = client.get("/api/voice/status")
    assert response.status_code == 200
    assert response.json() == {
        "listen": {"ok": False, "reason": "Voice isn't set up here"},
        "speak": {"ok": False, "reason": "Spoken replies aren't set up here"},
    }


def test_status_route_up(monkeypatch: pytest.MonkeyPatch, health_server: dict[str, int]) -> None:
    _configure(monkeypatch, "http://speech:8400/v1", "http://tts:8410/v1")
    with TestClient(app) as client:
        response = client.get("/api/voice/status")
    assert response.status_code == 200
    assert response.json() == {
        "listen": {"ok": True, "reason": None},
        "speak": {"ok": True, "reason": None},
    }


def test_status_route_down_is_still_200(
    monkeypatch: pytest.MonkeyPatch, health_server: dict[str, int]
) -> None:
    health_server.update(speech=503, tts=500)
    _configure(monkeypatch, "http://speech:8400/v1", "http://tts:8410/v1")
    with TestClient(app) as client:
        response = client.get("/api/voice/status")
    assert response.status_code == 200
    assert response.json() == {
        "listen": {"ok": False, "reason": "Voice is down right now — try again in a bit"},
        "speak": {"ok": False, "reason": "Spoken replies are down right now"},
    }


def test_status_route_is_outside_the_voice_rate_limit(
    monkeypatch: pytest.MonkeyPatch, health_server: dict[str, int]
) -> None:
    _configure(monkeypatch, "http://speech:8400/v1", "http://tts:8410/v1")
    monkeypatch.setattr(get_settings(), "voice_requests_per_min", 2)
    with TestClient(app) as client:
        codes = {client.get("/api/voice/status").status_code for _ in range(6)}
    assert codes == {200}
