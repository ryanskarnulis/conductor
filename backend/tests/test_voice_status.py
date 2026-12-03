"""Canonical tests for `voice_status` (speech#14), the health checks behind
each app's `GET /api/voice/status`.

Run here with a plain venv (`pip install httpx pydantic pytest`, then `pytest
client/python`). A consumer copies them next to its vendored client and swaps
the `speech_client` import for its own (`chessapp.speech_client`,
`app.ai.speech_client`). The servers are `httpx.MockTransport` fakes and the
clock is injected, so nothing real is reached or waited on.
"""

from __future__ import annotations

import httpx

from app.ai.speech_client import (
    HEALTH_TIMEOUT,
    LISTEN_DOWN,
    LISTEN_OFF,
    SPEAK_DOWN,
    SPEAK_OFF,
    VoiceStatusChecker,
    health_url,
    voice_status,
)

STT = "http://speech:8400/v1"
TTS = "http://tts:8410/v1"


class FakeHealth:
    """Both servers' `/health` behind one `httpx.MockTransport`. A host maps to
    a status code, or to an exception the transport raises."""

    def __init__(self, **answers: int | Exception) -> None:
        self.answers: dict[str, int | Exception] = {"speech": 200, "tts": 200}
        self.answers.update(answers)
        self.requests: list[httpx.Request] = []

    def _handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers[request.url.host]
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, json={"status": "ok"})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self._handler))


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def checker(server: FakeHealth, clock: Clock | None = None) -> VoiceStatusChecker:
    return VoiceStatusChecker(client=server.client(), clock=clock or Clock())


def test_health_url_is_the_server_root_health() -> None:
    assert health_url("http://host.docker.internal:8400/v1") == (
        "http://host.docker.internal:8400/health"
    )
    assert health_url("http://localhost:8410/v1/") == "http://localhost:8410/health"
    assert health_url("http://localhost:8410") == "http://localhost:8410/health"


def test_both_servers_up() -> None:
    server = FakeHealth()
    status = checker(server).check(STT, TTS)
    assert status.model_dump() == {
        "listen": {"ok": True, "reason": None},
        "speak": {"ok": True, "reason": None},
    }
    urls = sorted(str(r.url) for r in server.requests)
    assert urls == ["http://speech:8400/health", "http://tts:8410/health"]
    assert all(r.method == "GET" for r in server.requests)


def test_no_speech_base_url_is_voice_off_and_checks_nothing() -> None:
    server = FakeHealth()
    for stt in (None, ""):
        status = checker(server).check(stt, TTS)
        assert status.listen.model_dump() == {"ok": False, "reason": LISTEN_OFF}
        # No STT means the app builds no client, so speak answers 503 too.
        assert status.speak.model_dump() == {"ok": False, "reason": SPEAK_OFF}
    assert server.requests == []


def test_no_tts_base_url_is_speak_off_and_listen_still_checked() -> None:
    server = FakeHealth()
    status = checker(server).check(STT, None)
    assert status.listen.ok is True
    assert status.speak.model_dump() == {"ok": False, "reason": SPEAK_OFF}
    assert [str(r.url) for r in server.requests] == ["http://speech:8400/health"]


def test_a_server_that_answers_an_error_is_down() -> None:
    status = checker(FakeHealth(speech=503)).check(STT, TTS)
    assert status.listen.model_dump() == {"ok": False, "reason": LISTEN_DOWN}
    assert status.speak.ok is True

    status = checker(FakeHealth(tts=500)).check(STT, TTS)
    assert status.listen.ok is True
    assert status.speak.model_dump() == {"ok": False, "reason": SPEAK_DOWN}


def test_unreachable_or_stuck_servers_are_down_never_raised() -> None:
    server = FakeHealth(
        speech=httpx.ConnectError("refused"),
        tts=httpx.ReadTimeout("stuck"),
    )
    status = checker(server).check(STT, TTS)
    assert status.listen.reason == LISTEN_DOWN
    assert status.speak.reason == SPEAK_DOWN


def test_a_malformed_base_url_is_down_never_raised() -> None:
    status = VoiceStatusChecker().check("not a url", None)
    assert status.listen.reason == LISTEN_DOWN


def test_the_check_uses_the_short_timeout() -> None:
    server = FakeHealth()
    checker(server).check(STT, TTS)
    for request in server.requests:
        assert request.extensions["timeout"]["read"] == HEALTH_TIMEOUT
        assert request.extensions["timeout"]["connect"] == HEALTH_TIMEOUT


def test_answers_are_cached_for_the_ttl() -> None:
    server, clock = FakeHealth(), Clock()
    check = checker(server, clock)
    check.check(STT, TTS)
    clock.now += 9.9
    check.check(STT, TTS)
    assert len(server.requests) == 2

    clock.now += 0.2  # 10.1 s after the first check
    check.check(STT, TTS)
    assert len(server.requests) == 4


def test_down_is_cached_too_and_recovery_shows_after_the_ttl() -> None:
    server, clock = FakeHealth(speech=503), Clock()
    check = checker(server, clock)
    assert check.check(STT, TTS).listen.ok is False

    server.answers["speech"] = 200
    clock.now += 5
    assert check.check(STT, TTS).listen.ok is False
    clock.now += 5
    assert check.check(STT, TTS).listen.ok is True


def test_voice_status_off_needs_no_server() -> None:
    # The module-level entry point the app routes call.
    assert voice_status(None, None).model_dump() == {
        "listen": {"ok": False, "reason": LISTEN_OFF},
        "speak": {"ok": False, "reason": SPEAK_OFF},
    }
