"""What conductor sends the model, pinned byte for byte: Level 0's proof (#309).

**The canonical turns** (``test_the_canonical_turns_send_the_pinned_bytes``):
three real turns through the route, the interpreter and the provider as
shipped (``provider_from_settings``, no ``.env``) over a faked llama-server,
on the fixture fleet (``fake_world.FIXTURE_MANIFESTS``), a fixed clock and an
empty database: "what's due today?" (a look, then the narrator), "add a task
to water the plants tomorrow" (an ask to the fake tasks app, then the
narrator) and "what did you just do?" (the speaker). Every body, in order, is
compared with ``fixtures/canonical_turn_requests.jsonl``, one per line. So the
planner prompt, the schema, the state block, recall, the narrator's and
speaker's prompts, the personality, sampling, caps and the thinking kwarg all
show here.

**The transport** (the other two tests, agent-standard#32): a planner, a
narrator and a think call around a dummy message, against literal bytes.

A diff here is a model-facing change: Level 1 or above
(``../agent-standard/eval-scope.md``, ``CLAUDE.md``'s eval gate). Re-record
only for a change meant to move the bytes, read the fixture diff, and say so
in the PR::

    cd backend && CONDUCTOR_UPDATE_FIXTURES=1 .venv/bin/pytest tests/test_request_bytes.py
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

import app.main as main_module
from app import clock
from app.ai import compiler, narrator
from app.ai import interpreter as interpreter_module
from app.ai import trace as run_trace
from app.ai.interpreter import Interpreter, conductor_from_settings
from app.ai.providers.llamacpp import LlamaCppProvider, provider_from_settings
from app.ai.runtime import Runtime
from app.api import routes_agent
from app.config import get_settings
from app.fleet.manifests import Fleet, discover_fleet
from app.main import app
from app.services.thinker import Thinker, think_provider_from_settings
from tests.fake_world import FakeGlances, World, client_factory, write_fixture_fleet

FIXTURE = Path(__file__).parent / "fixtures" / "canonical_turn_requests.jsonl"
# Read at import: the canonical fixture clears every CONDUCTOR_ variable.
_UPDATE = os.environ.get("CONDUCTOR_UPDATE_FIXTURES") == "1"

_MESSAGES: list[dict[str, Any]] = [
    {"role": "system", "content": "You plan."},
    {"role": "user", "content": "add a task to pay rent"},
]
_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {"name": "plan", "strict": True, "schema": {"type": "object"}},
}

_HEAD = (
    b'"messages":[{"role":"system","content":"You plan."},'
    b'{"role":"user","content":"add a task to pay rent"}],'
    b'"temperature":1.0,"top_p":0.95,"top_k":20,'
)
_SCHEMA = (
    b'"response_format":{"type":"json_schema","json_schema":'
    b'{"name":"plan","strict":true,"schema":{"type":"object"}}}'
)
# qwen4-35b-a3b since 2026-12-05: every role thinks at xhigh, uncapped.
_THINKING = b'"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"},'
PLANNER = (
    b'{"model":"qwen4-35b-a3b",' + _HEAD + _THINKING + b'"max_tokens":131072,' + _SCHEMA + b"}"
)
NARRATOR = b'{"model":"qwen4-35b-a3b",' + _HEAD + _THINKING + b'"max_tokens":131072}'
THINK = (
    b'{"model":"qwen4-35b-a3b",'
    + _HEAD
    + _THINKING
    + b'"max_tokens":131072,'
    + _SCHEMA.replace(b'"name":"plan"', b'"name":"proposal"')
    + b',"stream":true}'
)


@pytest.fixture
def default_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """The settings as shipped: no ``.env``, none of the knobs set."""
    monkeypatch.chdir(tmp_path)
    for name in (
        "LLAMACPP_MODEL",
        "CONDUCTOR_MAX_TOKENS",
        "CONDUCTOR_PLANNER_TEMPERATURE",
        "CONDUCTOR_THINK_MODEL",
        "CONDUCTOR_CONTEXT_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _over(provider: LlamaCppProvider, response: httpx.Response) -> list[bytes]:
    """Point ``provider`` at a fake server; the bodies it receives."""
    bodies: list[bytes] = []

    def server(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        return response

    provider._client.close()
    provider._client = httpx.Client(transport=httpx.MockTransport(server))
    return bodies


_ANSWER = httpx.Response(
    200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
)


def test_a_planner_and_a_narrator_call_send_the_pinned_bytes(default_settings: None) -> None:
    with provider_from_settings() as provider:
        bodies = _over(provider, _ANSWER)
        rt = Runtime(provider, max_tokens=get_settings().conductor_max_tokens)
        trace = run_trace.RunTrace(run_id="pinned", actor="test", utterance="pinned")
        rt.chat(
            _MESSAGES,
            trace,
            role="compiler",
            max_tokens=compiler.MAX_TOKENS,
            response_format=_FORMAT,
        )
        rt.chat(_MESSAGES, trace, role="narrator", max_tokens=narrator.MAX_TOKENS)
    assert bodies == [PLANNER, NARRATOR]


def test_a_think_call_sends_the_pinned_bytes(
    default_settings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.ai.think.response_format",
        lambda fleet: {**_FORMAT, "json_schema": {**_FORMAT["json_schema"], "name": "proposal"}},
    )
    provider = think_provider_from_settings()
    stream = httpx.Response(
        200,
        content=b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        b"data: [DONE]\n\n",
    )
    bodies = _over(provider, stream)
    thinker = Thinker(
        cast("sessionmaker[Session]", None), Fleet(apps=()), provider=lambda: provider
    )
    try:
        assert thinker._call(provider, _MESSAGES, "think-pinned").content == "ok"
    finally:
        provider.close()
    assert bodies == [THINK]


# --- the canonical turns (#309) ----------------------------------------------------------

# A Thursday evening in the household's zone (America/Denver).
_NOW = datetime(2026, 11, 6, 1, 30, tzinfo=UTC)

_CANONICAL: tuple[str, ...] = (
    "what's due today?",
    "add a task to water the plants tomorrow",
    "what did you just do?",
)


def _plan(*steps: dict[str, Any]) -> str:
    return json.dumps({"steps": [{"id": f"s{n}", **step} for n, step in enumerate(steps, 1)]})


# The model's side, in order: what a right answer to each request looks like.
_REPLIES: tuple[str, ...] = (
    _plan({"do": "look", "app": "tasks"}),
    "Two things are due today: “Pay rent” and “Water the plants”. Two more are overdue.",
    _plan(
        {
            "do": "ask",
            "app": "tasks",
            "request": "add a task to water the plants tomorrow",
            "read": False,
            "destructive": False,
        }
    ),
    "Added “water the plants” for tomorrow, Friday.",
    json.dumps({"answer": "self"}),
    json.dumps({"about_you": True, "reply": "I added “water the plants” for tomorrow."}),
)


class _Server:
    """A llama-server that answers each request with the next scripted reply."""

    def __init__(self) -> None:
        self.bodies: list[bytes] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions", request.url
        self.bodies.append(request.content)
        content = _REPLIES[len(self.bodies) - 1]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )


@dataclass
class _Canonical:
    server: _Server
    world: World


@pytest.fixture
def canonical(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[_Canonical]:
    """Shipped settings (no ``.env``, no knobs) over the fixture fleet, a fixed
    clock, the fake apps and glances; requested before ``client`` so the app
    starts on them."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith(("CONDUCTOR_", "LLAMACPP_", "EMBEDDINGS_", "FLEET_")):
            monkeypatch.delenv(name)
    get_settings.cache_clear()
    settings = get_settings()
    monkeypatch.setattr(settings, "fleet_manifest_dir", write_fixture_fleet(tmp_path / "fleet"))
    # Offline, as CI: no embeddings service, and the watcher is never started
    # (conftest's ``no_job_watcher``).
    monkeypatch.setattr(settings, "conductor_embeddings", False)
    monkeypatch.setattr(clock, "utc_now", lambda: _NOW)
    world = World()
    monkeypatch.setattr(main_module, "default_client_factory", lambda: client_factory(world))
    monkeypatch.setattr(interpreter_module, "read_glance", FakeGlances())
    server = _Server()

    def conductor(request: Request) -> Generator[Interpreter, None, None]:
        provider = provider_from_settings()
        provider._client.close()
        provider._client = httpx.Client(transport=httpx.MockTransport(server))
        try:
            yield conductor_from_settings(provider, request.app.state.fleet)
        finally:
            provider.close()

    app.dependency_overrides[routes_agent.get_conductor] = conductor
    yield _Canonical(server, world)
    get_settings.cache_clear()


def canonical_bodies(canonical: _Canonical, client: TestClient) -> list[bytes]:
    """The exact request bodies of the canonical turns, in the order sent."""
    conversation = client.post("/api/agent/conversations", json={}).json()["id"]
    for words in _CANONICAL:
        response = client.post(
            f"/api/agent/conversations/{conversation}/messages", json={"content": words}
        )
        assert response.status_code == 200, response.text
    assert [receipt.title for receipt in canonical.world.receipts] == ["water the plants"]
    return canonical.server.bodies


def _serialized(bodies: list[bytes]) -> bytes:
    # A compact JSON body holds no raw newline, so one body per line is exact
    # and a diff names the request that moved.
    for body in bodies:
        assert b"\n" not in body
    return b"".join(body + b"\n" for body in bodies)


def test_the_canonical_turns_send_the_pinned_bytes(
    canonical: _Canonical, client: TestClient
) -> None:
    sent = _serialized(canonical_bodies(canonical, client))
    if _UPDATE:
        FIXTURE.parent.mkdir(exist_ok=True)
        FIXTURE.write_bytes(sent)
    now, then = sent.splitlines(), FIXTURE.read_bytes().splitlines()
    assert len(now) == len(then), f"{len(now)} requests sent, {len(then)} pinned"
    for index, (got, want) in enumerate(zip(now, then, strict=True)):
        assert got == want, (
            f"request {index} of the canonical turns changed: a model-facing change "
            "(Level 1+). Re-record with CONDUCTOR_UPDATE_FIXTURES=1, read the fixture "
            "diff, and run the evals it reaches (../agent-standard/eval-scope.md)"
        )


def test_the_canonical_turns_cover_the_planner_narrator_and_speaker(tmp_path: Path) -> None:
    # What the pin is worth depends on what it drove: a fixture that never
    # reached a phase would pass any change to it.
    bodies = [json.loads(line) for line in FIXTURE.read_bytes().splitlines()]
    assert len(bodies) == len(_REPLIES)
    assert {body["model"] for body in bodies} == {"qwen4-35b-a3b"}
    schemas = [
        body.get("response_format", {}).get("json_schema", {}).get("name") for body in bodies
    ]
    assert schemas == ["plan", None, "plan", None, "plan", None]
    planners, narrations, (spoken,) = bodies[0:5:2], bodies[1:4:2], bodies[5:]
    # The shipped planner prompt over the fixture fleet, byte for byte.
    prompt = compiler.planner_prompt(discover_fleet(write_fixture_fleet(tmp_path)))
    assert {body["messages"][0]["content"] for body in planners} == {prompt}
    # Each turn opens with the state block on the fixed day, then the words;
    # the later turns carry what came before as recall.
    for body, words in zip(planners, _CANONICAL, strict=True):
        opening = body["messages"][1]["content"]
        assert opening.startswith("[State at the start of this turn")
        assert "Today: Thursday 2026-11-05" in opening
        assert opening.endswith(f"The person said: {words}")
    assert "ask_tasks" in planners[2]["messages"][1]["content"]
    # The narrator speaks from receipts in the vendored persona; the speaker
    # answers about itself from the ledger's facts.
    for body in narrations:
        assert narrator.PERSONA in body["messages"][0]["content"]
        assert "Receipts:" in body["messages"][1]["content"]
    assert narrations[1]["messages"][1]["content"].count("water the plants") >= 2
    assert spoken["messages"][1]["content"].startswith("Facts:")
