"""Voice endpoints: STT/TTS proxied through the shared speech service.

The browser never talks to the speech servers directly — it posts audio to
the app, which forwards it and hands back plain text destined for the same
agent pipeline as typed input. The speech layer speaks the OpenAI audio wire
format over plain httpx per the fleet contract (``../agent-standard/voice.md``);
tests inject an ``httpx.MockTransport``, so no live speech server (or audio
model) is ever required.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Generator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.ai.speech import (
    STT_PROMPT,
    VOCABULARY,
    speech_client_from_settings,
)
from app.ai.speech_client import (
    SpeechClient,
    SpeechRequestError,
    SpeechResponseError,
)
from app.api import routes_voice
from app.config import get_settings
from app.main import app


class FakeSpeechServer:
    """An OpenAI-audio-shaped server behind ``httpx.MockTransport``.

    Records every request so tests can assert on the wire: multipart fields
    for /audio/transcriptions, the JSON body for /audio/speech.
    """

    def __init__(
        self,
        text: str = "ask tasks what's due today",
        audio: bytes = b"mp3-bytes",
        status: int = 200,
        body: dict[str, str] | None = None,
    ) -> None:
        self.text = text
        self.audio = audio
        self.status = status
        self.body = body  # overrides the transcription JSON body when set
        self.requests: list[httpx.Request] = []

    def _handler(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, text="upstream sad")
        if request.url.path.endswith("/audio/transcriptions"):
            body = self.body if self.body is not None else {"text": self.text}
            return httpx.Response(200, json=body)
        if request.url.path.endswith("/audio/speech"):
            return httpx.Response(200, content=self.audio, headers={"content-type": "audio/mpeg"})
        return httpx.Response(404)

    def client(self, base_url: str = "http://speech:8400/v1") -> httpx.Client:
        return httpx.Client(base_url=base_url, transport=httpx.MockTransport(self._handler))


# --- SpeechClient unit --------------------------------------------------------


def test_transcribe_forwards_audio_and_returns_text() -> None:
    server = FakeSpeechServer(text="ask chess to play e4")
    speech = SpeechClient(vocabulary=VOCABULARY, client=server.client(), stt_model="whisper-test")
    text = speech.transcribe(b"opus-bytes", filename="clip.webm")
    assert text == "ask chess to play e4"
    (request,) = server.requests
    assert request.url.path == "/v1/audio/transcriptions"
    body = request.read()
    assert b'filename="clip.webm"' in body
    assert b"opus-bytes" in body
    assert b"whisper-test" in body


def test_transcribe_biases_whisper_with_the_routing_vocabulary_prompt() -> None:
    server = FakeSpeechServer()
    speech = SpeechClient(vocabulary=VOCABULARY, client=server.client())
    speech.transcribe(b"opus-bytes")
    (request,) = server.requests
    assert STT_PROMPT.encode() in request.read()


def test_transcribe_names_the_language_so_whisper_skips_detection() -> None:
    # Detection is a third of the transcription time on CPU (speech#4).
    server = FakeSpeechServer()
    speech = SpeechClient(vocabulary=VOCABULARY, client=server.client())
    speech.transcribe(b"opus-bytes")
    (request,) = server.requests
    assert b'name="language"\r\n\r\nen\r\n' in request.read()


def test_stt_prompt_covers_the_fleet_routing_vocabulary() -> None:
    # The prompt biases recognition toward conductor's routing phrasing —
    # crucially the fleet app names the router must hear correctly — and
    # whisper also mimics its formatting.
    for term in ("ask", "chess", "tasks", "due", "apps"):
        assert term in STT_PROMPT


def test_speak_forwards_text_and_returns_audio_bytes() -> None:
    server = FakeSpeechServer(audio=b"kokoro-mp3")
    speech = SpeechClient(
        vocabulary=VOCABULARY, client=server.client(), tts_model="tts-test", tts_voice="af_test"
    )
    assert speech.speak("Asked chess.") == b"kokoro-mp3"
    (request,) = server.requests
    assert request.url.path == "/v1/audio/speech"
    assert json.loads(request.read()) == {
        "model": "tts-test",
        "voice": "af_test",
        "input": "Asked chess.",
        "response_format": "mp3",
    }


def test_speak_uses_the_dedicated_tts_client_when_given() -> None:
    stt_server = FakeSpeechServer()
    tts_server = FakeSpeechServer(audio=b"house-voice-mp3")
    speech = SpeechClient(
        vocabulary=VOCABULARY, client=stt_server.client(), tts_client=tts_server.client()
    )
    assert speech.speak("Done.") == b"house-voice-mp3"
    assert stt_server.requests == []
    assert speech.transcribe(b"opus-bytes") == "ask tasks what's due today"
    assert len(tts_server.requests) == 1  # STT never touches the TTS client


# --- typed errors -------------------------------------------------------------


def test_transcribe_upstream_http_error_raises_request_error() -> None:
    speech = SpeechClient(vocabulary=VOCABULARY, client=FakeSpeechServer(status=500).client())
    with pytest.raises(SpeechRequestError):
        speech.transcribe(b"opus-bytes")


def test_transcribe_unreachable_server_raises_request_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(base_url="http://speech:8400/v1", transport=httpx.MockTransport(refuse))
    with pytest.raises(SpeechRequestError):
        SpeechClient(vocabulary=VOCABULARY, client=client).transcribe(b"opus-bytes")


def test_transcribe_malformed_body_raises_response_error() -> None:
    speech = SpeechClient(
        vocabulary=VOCABULARY, client=FakeSpeechServer(body={"nope": "x"}).client()
    )
    with pytest.raises(SpeechResponseError):
        speech.transcribe(b"opus-bytes")


def test_speak_upstream_http_error_raises_request_error() -> None:
    speech = SpeechClient(vocabulary=VOCABULARY, client=FakeSpeechServer(status=503).client())
    with pytest.raises(SpeechRequestError):
        speech.speak("Done.")


# --- settings factory ---------------------------------------------------------


def test_factory_returns_none_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "speech_base_url", None)
    assert speech_client_from_settings() is None


def test_factory_builds_split_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "speech_base_url", "http://speech:8400/v1")
    monkeypatch.setattr(get_settings(), "tts_base_url", "http://kokoro:8410/v1")
    speech = speech_client_from_settings()
    assert speech is not None
    assert "speech:8400" in str(speech.client.base_url)
    assert speech.tts_client is not None
    assert "kokoro:8410" in str(speech.tts_client.base_url)
    speech.close()


def test_factory_single_backend_without_tts_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "speech_base_url", "http://speech:8400/v1")
    monkeypatch.setattr(get_settings(), "tts_base_url", None)
    speech = speech_client_from_settings()
    assert speech is not None
    assert speech.tts_client is None
    speech.close()


# --- API endpoints -------------------------------------------------------------


@pytest.fixture
def voice_client() -> Generator[TestClient, None, None]:
    """App client with a fake speech backend injected."""
    server = FakeSpeechServer()
    app.dependency_overrides[routes_voice.get_speech_client] = lambda: SpeechClient(
        vocabulary=VOCABULARY, client=server.client()
    )
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_transcribe_endpoint_returns_text(voice_client: TestClient) -> None:
    response = voice_client.post(
        "/api/voice/transcribe",
        files={"audio": ("clip.webm", b"opus-bytes", "audio/webm")},
    )
    assert response.status_code == 200
    assert response.json() == {"text": "ask tasks what's due today"}


def test_transcribe_saves_nothing_unless_capture_is_switched_on(
    voice_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = get_settings()
    files = {"audio": ("clip.webm", b"opus-bytes", "audio/webm")}

    assert voice_client.post("/api/voice/transcribe", files=files).status_code == 200
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(settings, "conductor_voice_capture_dir", tmp_path / "capture")
    assert voice_client.post("/api/voice/transcribe", files=files).status_code == 200
    saved = sorted(path.suffix for path in (tmp_path / "capture").iterdir())
    assert saved == [".json", ".webm"]
    audio = next((tmp_path / "capture").glob("*.webm"))
    assert audio.read_bytes() == b"opus-bytes"
    heard = json.loads(audio.with_suffix(".json").read_text())
    assert heard == {"heard": "ask tasks what's due today"}


class BlockingSpeechClient:
    """A ``SpeechClient`` stand-in whose transcribe blocks the calling thread,
    like a slow or cold-starting Speaches would."""

    def __init__(self, delay: float) -> None:
        self.delay = delay

    def transcribe(self, data: bytes, filename: str = "audio.webm") -> str:
        time.sleep(self.delay)
        return "slow transcript"


def test_transcribe_does_not_block_the_event_loop() -> None:
    """A slow transcription must not stall the event loop (#273).

    A background coroutine ticks every 5 ms for the whole request; with the
    synchronous call on the loop, one tick would swallow the entire 250 ms
    wait and the largest gap would exceed it."""
    blocking = BlockingSpeechClient(delay=0.25)
    app.dependency_overrides[routes_voice.get_speech_client] = lambda: blocking
    gaps: list[float] = []

    async def ticker() -> None:
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            beat = asyncio.create_task(ticker())
            try:
                return await client.post(
                    "/api/voice/transcribe",
                    files={"audio": ("clip.webm", b"opus-bytes", "audio/webm")},
                )
            finally:
                beat.cancel()

    try:
        response = asyncio.run(run())
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {"text": "slow transcript"}
    assert gaps, "the ticker never ran"
    assert max(gaps) < 0.15, f"event loop was blocked for {max(gaps):.3f}s"


def test_speak_endpoint_returns_audio(voice_client: TestClient) -> None:
    response = voice_client.post("/api/voice/speak", json={"text": "Asked chess."})
    assert response.status_code == 200
    assert response.content == b"mp3-bytes"
    assert response.headers["content-type"] == "audio/mpeg"


def test_speak_rejects_blank_text(voice_client: TestClient) -> None:
    assert voice_client.post("/api/voice/speak", json={"text": "   "}).status_code == 422


def test_transcribe_without_speech_service_is_503() -> None:
    app.dependency_overrides[routes_voice.get_speech_client] = lambda: None
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"opus-bytes", "audio/webm")},
            )
        assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_speak_without_speech_service_is_503() -> None:
    app.dependency_overrides[routes_voice.get_speech_client] = lambda: None
    try:
        with TestClient(app) as client:
            response = client.post("/api/voice/speak", json={"text": "hi"})
        assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_transcribe_upstream_failure_is_502() -> None:
    server = FakeSpeechServer(status=500)
    app.dependency_overrides[routes_voice.get_speech_client] = lambda: SpeechClient(
        vocabulary=VOCABULARY, client=server.client()
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"opus-bytes", "audio/webm")},
            )
        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_speak_upstream_failure_is_502() -> None:
    server = FakeSpeechServer(status=503)
    app.dependency_overrides[routes_voice.get_speech_client] = lambda: SpeechClient(
        vocabulary=VOCABULARY, client=server.client()
    )
    try:
        with TestClient(app) as client:
            response = client.post("/api/voice/speak", json={"text": "hi"})
        assert response.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_voice_endpoints_are_rate_limited(
    voice_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "voice_requests_per_min", 1)
    ok = voice_client.post("/api/voice/speak", json={"text": "one"})
    assert ok.status_code == 200
    throttled = voice_client.post("/api/voice/speak", json={"text": "two"})
    assert throttled.status_code == 429
    assert "Retry-After" in throttled.headers


# --- Spoken dates (live test 2026-11-20) --------------------------------------
#
# Kokoro read "2026-11-22" as digits and "minus". The reply text keeps the
# date as written; only what is sent to the voice changes.


def test_a_written_date_is_spoken_as_month_and_day(monkeypatch: pytest.MonkeyPatch) -> None:
    from datetime import date

    from app import clock
    from app.ai.speech import speakable

    monkeypatch.setattr(clock, "local_today", lambda: date(2026, 11, 20))
    said = speakable('I updated "Test the fence" to be due on Sunday 2026-11-22.')
    assert said == 'I updated "Test the fence" to be due on Sunday November 22nd.'
    assert speakable("due 2026-11-01, 2026-11-02, 2026-11-03 and 2026-11-11") == (
        "due November 1st, November 2nd, November 3rd and November 11th"
    )
    # Another year is said; a non-date and an id are left alone.
    assert speakable("due 2027-01-05") == "due January 5th, 2027"
    assert speakable("ref 2026-13-40, order 12026-11-22-7") == "ref 2026-13-40, order 12026-11-22-7"


def test_the_voice_is_sent_the_spoken_form() -> None:
    server = FakeSpeechServer()
    speech = SpeechClient(vocabulary=VOCABULARY, client=server.client())
    speech.speak("Due 2026-11-22.")
    (request,) = server.requests
    assert "2026-11-22" not in json.loads(request.read())["input"]
