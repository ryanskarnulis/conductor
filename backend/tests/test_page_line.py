"""``POST /api/agent/page-line``: the model writes the page's status lines.

The page asks for a line when a re-read fails (#314), a search fails (#317)
or Stop answers (#323). The model writes every word in Glitch's voice, with
thinking on; a failed call is a 502 the page waits on and retries, never
code's wording. The details are typed facts: no words of the person's, no
transcript.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.ai import foreground, narrator, page_line
from app.ai.provider import ChatResult, ProviderRequestError
from app.api import routes_page
from app.main import app
from tests.scripted_provider import ScriptedProvider, text_turn


Install = Callable[..., ScriptedProvider]


@pytest.fixture
def model() -> Generator[Install, None, None]:
    """Install a scripted model for the route, the way the real one is called."""

    def install(*turns: ChatResult | Exception) -> ScriptedProvider:
        provider = ScriptedProvider(list(turns))

        def chat(messages: list[dict[str, Any]]) -> ChatResult:
            assert foreground.busy(), "a page line holds the GPU like a turn"
            return provider.chat(messages, enable_thinking=True, role="narrator")

        app.dependency_overrides[routes_page.get_page_line_chat] = lambda: chat
        return provider

    yield install
    app.dependency_overrides.pop(routes_page.get_page_line_chat, None)


def test_the_real_model_is_the_narrators_role_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    """No length cap of the route's: the role's own, as the profile says."""
    seen: dict[str, Any] = {}

    class Provider:
        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> ChatResult:
            seen.update(kwargs)
            return text_turn("Hi.")

        def close(self) -> None:
            seen["closed"] = True

    monkeypatch.setattr(routes_page, "provider_from_settings", Provider)
    dependency = routes_page.get_page_line_chat()
    chat = next(dependency)
    chat([{"role": "user", "content": "x"}])
    dependency.close()
    assert seen == {"role": "narrator", "enable_thinking": True, "closed": True}


def _ask(client: TestClient, body: dict[str, Any]) -> Any:
    return client.post("/api/agent/page-line", json=body)


@pytest.mark.parametrize(
    ("body", "fact"),
    [
        ({"situation": "refresh_failed", "details": {"after": "send"}}, '"after": "send"'),
        ({"situation": "refresh_failed", "details": {"after": "retry"}}, '"after": "retry"'),
        ({"situation": "search_failed", "details": {}}, '"situation": "search_failed"'),
        (
            {"situation": "stop_outcome", "details": {"outcome": "stopping"}},
            '"outcome": "stopping"',
        ),
        (
            {"situation": "stop_outcome", "details": {"outcome": "nothing_running"}},
            '"outcome": "nothing_running"',
        ),
        ({"situation": "stop_outcome", "details": {"outcome": "failed"}}, '"outcome": "failed"'),
    ],
)
def test_the_model_writes_the_line_from_the_facts(
    client: TestClient, model: Install, body: dict[str, Any], fact: str
) -> None:
    provider = model(text_turn("  The thread didn't refresh; tap retry to read it again.  "))
    response = _ask(client, body)
    assert response.status_code == 200, response.text
    # The model's words, whole: nothing added, cut or reworded by code.
    assert response.json() == {"line": "The thread didn't refresh; tap retry to read it again."}
    (request,) = provider.requests
    system, user = request["messages"]
    assert system["role"] == "system" and user["role"] == "user"
    # Glitch's voice, as the narrator speaks it, and thinking on.
    assert narrator.PERSONA in system["content"]
    assert request["enable_thinking"] is True
    assert fact in user["content"]


def test_the_facts_are_typed_data_only(client: TestClient, model: Install) -> None:
    provider = model(text_turn("Stopping it now."))
    _ask(client, {"situation": "stop_outcome", "details": {"outcome": "stopping"}})
    user = provider.requests[0]["messages"][1]["content"]
    facts = json.loads(user[user.index("{") :])
    assert facts == {"situation": "stop_outcome", "outcome": "stopping"}


def test_no_prompt_holds_a_hard_number() -> None:
    """Style guidance only: the line's length is the model's call (#300)."""
    for char in page_line.SYSTEM_PROMPT.replace(narrator.PERSONA, ""):
        assert not char.isdigit()


@pytest.mark.parametrize(
    "body",
    [
        {"situation": "anything_else", "details": {}},
        {"situation": "refresh_failed", "details": {}},
        {"situation": "refresh_failed", "details": {"after": "lunch"}},
        {"situation": "refresh_failed", "details": {"after": "send", "said": "my words"}},
        {"situation": "search_failed", "details": {"query": "what I typed"}},
        {"situation": "stop_outcome", "details": {"outcome": "stopping", "turn": "transcript"}},
        {"situation": "stop_outcome", "details": {"outcome": "done"}},
        {"situation": "stop_outcome", "details": {}},
        {"situation": "search_failed"},
        {"situation": "search_failed", "details": {}, "words": "extra"},
        {},
    ],
)
def test_situations_and_details_are_validated_strictly(
    client: TestClient, model: Install, body: dict[str, Any]
) -> None:
    provider = model()
    assert _ask(client, body).status_code == 422
    assert provider.requests == []


@pytest.mark.parametrize(
    "turn",
    [
        ProviderRequestError("connection refused"),
        text_turn("   "),
        ChatResult(content="The thread di", tool_calls=[], finish_reason="length", usage=None),
        ChatResult(content=None, tool_calls=[], finish_reason="stop", usage=None),
    ],
)
def test_a_failed_call_is_a_502_with_no_words_of_codes(
    client: TestClient, model: Install, turn: ChatResult | Exception
) -> None:
    model(turn)
    response = _ask(client, {"situation": "search_failed", "details": {}})
    assert response.status_code == 502
    assert "line" not in response.json()
    assert not foreground.busy()
