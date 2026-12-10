# vendored — canonical: speech/client/python/speech_client.py; re-copy, never edit
"""Speech client: STT + TTS against the shared workspace speech service.

Speaches (STT) and Kokoro-FastAPI (TTS) both speak the OpenAI audio API, so
the client is two POSTs over plain httpx, no SDK: `/audio/transcriptions`
(multipart) and `/audio/speech` (JSON → mp3). STT and TTS are separate
servers in the fleet, so there is no TTS fallback: with no TTS server
configured, `speak` raises at once. The response body is validated
by a Pydantic wire model at the boundary; failures raise typed errors, never
best-effort parses. The httpx clients are injected in tests
(`httpx.MockTransport`), so live audio models never run in a suite.

App-agnostic on purpose: everything domain-specific arrives as a
`Vocabulary` (the STT prompt plus optional transcript/TTS text repairs), and
settings stay in the host app, which builds the client from its own config.

`speakable_dates` is the text repair every app's `speakable` wants: an ISO
date said as words, with the year only when it isn't the app's today.

`voice_status` backs each app's `GET /api/voice/status` (speech#14): a cached
health check of each server, so the page can grey the mic before anyone talks.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

import httpx
from pydantic import BaseModel, ValidationError

# Speaches serves faster-whisper models by HF repo id; `small` is a good
# home-box default (CPU-friendly, solid English accuracy for short commands).
DEFAULT_STT_MODEL = "Systran/faster-whisper-small"
# The fleet speaks English. Naming the language skips whisper's detection
# pass, about a third of the transcription time on CPU (speech#4).
DEFAULT_STT_LANGUAGE = "en"
# Kokoro is Speaches' recommended TTS: ~82M params, natural voices, CPU-fine.
DEFAULT_TTS_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX"
DEFAULT_TTS_VOICE = "af_heart"

# STT/TTS of a short utterance is seconds even on CPU; only a cold model load
# on the speech server is slow. Generous read, short connect (a dead server
# fails fast).
TIMEOUT = httpx.Timeout(60.0, connect=10.0)


def _unchanged(text: str) -> str:
    return text


# An ISO date standing alone: not part of a longer id ("order 12026-11-22-7").
_ISO_DATE = re.compile(r"(?<![\w-])(\d{4})-(\d{2})-(\d{2})(?![\w-])")


def _ordinal(day: int) -> str:
    if 10 <= day % 100 <= 20:
        return f"{day}th"
    return f"{day}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th') }"


def speakable_dates(text: str, *, today: date) -> str:
    """Display text with its dates as they should be said: 2026-11-22 becomes
    "November 22nd". Read as written, the voice says the digits and "minus"
    for the dashes (conductor#228, project-command-center#543). The year is
    said only when it isn't `today`'s, so the app passes its own today (its
    household clock, not the server's UTC day). Anything that isn't a real
    date is left alone. Meant for an app's `Vocabulary.speakable`, so only the
    audio copy changes; the reply text keeps the date as written."""

    def said(found: re.Match[str]) -> str:
        try:
            day = date(int(found.group(1)), int(found.group(2)), int(found.group(3)))
        except ValueError:
            return found.group(0)
        words = f"{day.strftime('%B')} {_ordinal(day.day)}"
        return words if day.year == today.year else f"{words}, {day.year}"

    return _ISO_DATE.sub(said, text)


@dataclass(frozen=True)
class Vocabulary:
    """An app's domain layer over the generic client.

    `stt_prompt` is required by the voice standard: whisper conditions on it
    as if it preceded the audio, biasing recognition toward the app's phrases
    and mimicking their formatting. `normalize` repairs transcript slips with
    exactly one domain reading; `speakable` re-renders display text into what
    the TTS can say. Both default to passing text through unchanged."""

    stt_prompt: str
    normalize: Callable[[str], str] = _unchanged
    speakable: Callable[[str], str] = _unchanged


class SpeechError(Exception):
    """Base for everything a speech round-trip can raise."""


class SpeechRequestError(SpeechError):
    """No usable HTTP response: connect/timeout failure or a non-200 status."""


class SpeechResponseError(SpeechError):
    """The server answered 200 but the body failed validation."""


class _TranscriptionResponse(BaseModel):
    """The one field of the OpenAI transcription response the app uses."""

    text: str


@dataclass
class SpeechClient:
    """STT + TTS bound to OpenAI-compatible backends and model choices.

    `client` is the STT server (Speaches). `tts_client` is the TTS server (the
    fleet house voice lives in a Kokoro-FastAPI container) and is required for
    `speak`: the apps' TTS model (`kokoro`) and blended voice mean nothing to
    Speaches, so `client` is never used for speech (speech#12)."""

    client: httpx.Client
    vocabulary: Vocabulary
    stt_model: str = DEFAULT_STT_MODEL
    tts_model: str = DEFAULT_TTS_MODEL
    tts_voice: str = DEFAULT_TTS_VOICE
    tts_client: httpx.Client | None = None
    stt_language: str | None = DEFAULT_STT_LANGUAGE

    def transcribe(self, audio: bytes, filename: str = "audio.webm") -> str:
        """Audio bytes (any container whisper accepts; the browser sends
        webm/opus or wav) → plain text for the app's pipeline, biased by the
        vocabulary prompt and repaired by its normalizer. The filename's
        extension is how the backend sniffs the container format.
        `stt_language=None` leaves the language to whisper's detection."""
        data = {"model": self.stt_model, "prompt": self.vocabulary.stt_prompt}
        if self.stt_language:
            data["language"] = self.stt_language
        try:
            response = self.client.post(
                "audio/transcriptions",
                files={"file": (filename, audio)},
                data=data,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise SpeechRequestError(f"transcription request failed: {exc}") from exc
        try:
            parsed = _TranscriptionResponse.model_validate_json(response.content)
        except ValidationError as exc:
            msg = f"malformed transcription response: {exc}"
            raise SpeechResponseError(msg) from exc
        return self.vocabulary.normalize(parsed.text)

    def speak(self, text: str) -> bytes:
        """Text → spoken audio bytes. mp3, because every browser `<audio>`
        plays it and it's small enough for LAN round-trips. The text passes
        through the vocabulary's `speakable` on the way out — the caller's
        string is display text. With no `tts_client`, raises
        `SpeechRequestError` without sending anything."""
        if self.tts_client is None:
            raise SpeechRequestError("no TTS server configured (set TTS_BASE_URL)")
        try:
            response = self.tts_client.post(
                "audio/speech",
                json={
                    "model": self.tts_model,
                    "voice": self.tts_voice,
                    "input": self.vocabulary.speakable(text),
                    "response_format": "mp3",
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise SpeechRequestError(f"speech request failed: {exc}") from exc
        return response.content

    def close(self) -> None:
        self.client.close()
        if self.tts_client is not None:
            self.tts_client.close()


def create_speech_client(
    *,
    base_url: str,
    vocabulary: Vocabulary,
    tts_base_url: str | None = None,
    stt_model: str = DEFAULT_STT_MODEL,
    tts_model: str = DEFAULT_TTS_MODEL,
    tts_voice: str = DEFAULT_TTS_VOICE,
    stt_language: str | None = DEFAULT_STT_LANGUAGE,
    client: httpx.Client | None = None,
    tts_client: httpx.Client | None = None,
) -> SpeechClient:
    """Build a SpeechClient against a real Speaches (e.g. host:8400/v1).

    `tts_base_url` points TTS at its own OpenAI-compatible server (the
    Kokoro-FastAPI house voice). Without it (or a `tts_client`) transcription
    works and `speak` raises `SpeechRequestError`.
    `client`/`tts_client` inject fakes in tests; otherwise the factory builds
    real httpx clients."""
    if client is None:
        client = httpx.Client(base_url=base_url, timeout=TIMEOUT)
    if tts_client is None and tts_base_url:
        tts_client = httpx.Client(base_url=tts_base_url, timeout=TIMEOUT)
    return SpeechClient(
        client=client,
        vocabulary=vocabulary,
        stt_model=stt_model,
        tts_model=tts_model,
        tts_voice=tts_voice,
        tts_client=tts_client,
        stt_language=stt_language,
    )


# A page checks voice status on load, on focus and before listening, so a dead
# or stuck server must answer fast: a short timeout, both servers at once.
HEALTH_TIMEOUT = 1.5
# Each server's answer, up or down, is reused this long, so a page's checks
# never hammer the speech servers.
HEALTH_TTL = 10.0

# The reasons are shown to the person as they are (MicButton's title and tap).
LISTEN_OFF = "Voice isn't set up here"
LISTEN_DOWN = "Voice is down right now — try again in a bit"
SPEAK_OFF = "Spoken replies aren't set up here"
SPEAK_DOWN = "Spoken replies are down right now"


class VoicePart(BaseModel):
    """One half of voice: `ok`, or the `reason` it isn't."""

    ok: bool
    reason: str | None = None


class VoiceStatus(BaseModel):
    """The body of `GET /api/voice/status`: listening (STT) and speaking
    (TTS), each up, down, or not set up."""

    listen: VoicePart
    speak: VoicePart


def health_url(base_url: str) -> str:
    """The server's root `/health` for an OpenAI-style base URL (`.../v1`)."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root.removesuffix("/v1")
    return f"{root}/health"


@dataclass
class VoiceStatusChecker:
    """Voice status from the servers' `GET /health`. Never raises: a timeout,
    a refused connection or a non-2xx answer all mean down. Each server's
    answer is cached for `ttl` seconds. `client` and `clock` are injected in
    tests; without a client each check is a one-off `httpx.get`."""

    client: httpx.Client | None = None
    timeout: float = HEALTH_TIMEOUT
    ttl: float = HEALTH_TTL
    clock: Callable[[], float] = time.monotonic
    _cache: dict[str, tuple[float, bool]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def check(
        self,
        speech_base_url: str | None,
        tts_base_url: str | None,
    ) -> VoiceStatus:
        """Status for an app's two settings. No `speech_base_url` means voice
        is off altogether (the app builds no client, so speak is off too)."""
        if not speech_base_url:
            off = VoicePart(ok=False, reason=LISTEN_OFF)
            return VoiceStatus(listen=off, speak=VoicePart(ok=False, reason=SPEAK_OFF))
        urls = [health_url(speech_base_url)]
        if tts_base_url:
            urls.append(health_url(tts_base_url))
        # At once, so two stuck servers cost one timeout, not two.
        with ThreadPoolExecutor(max_workers=len(urls)) as pool:
            up = list(pool.map(self._up, urls))
        if up[0]:
            listen = VoicePart(ok=True)
        else:
            listen = VoicePart(ok=False, reason=LISTEN_DOWN)
        if not tts_base_url:
            speak = VoicePart(ok=False, reason=SPEAK_OFF)
        elif up[1]:
            speak = VoicePart(ok=True)
        else:
            speak = VoicePart(ok=False, reason=SPEAK_DOWN)
        return VoiceStatus(listen=listen, speak=speak)

    def _up(self, url: str) -> bool:
        now = self.clock()
        cached = self._cache.get(url)
        if cached is not None and now - cached[0] < self.ttl:
            return cached[1]
        try:
            if self.client is not None:
                response = self.client.get(url, timeout=self.timeout)
            else:
                response = httpx.get(url, timeout=self.timeout)
            up = response.is_success
        except (httpx.HTTPError, httpx.InvalidURL):
            up = False
        self._cache[url] = (now, up)
        return up


_checker = VoiceStatusChecker()


def voice_status(speech_base_url: str | None, tts_base_url: str | None) -> VoiceStatus:
    """What each app's `GET /api/voice/status` returns, from its
    `SPEECH_BASE_URL` and `TTS_BASE_URL`: one process-wide cache."""
    return _checker.check(speech_base_url, tts_base_url)
