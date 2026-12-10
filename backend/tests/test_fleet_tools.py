"""Delegate tools, list_agents, and the path through a compiled turn.

All fakes — no live delegate calls. The ask_<app> tools are exercised against a
scriptable fake client so the contract behaviors (the thread choice, 404
recreate-once, typed faults → ToolError, the per-turn budget, and the audit
event) can be asserted deterministically. Since #262 every ask but an answer
opens a fresh thread.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator, Sequence
from datetime import datetime
from typing import Any

import httpx
import pytest
import structlog

from app.ai import trace as run_trace
from app.ai.interpreter import Interpreter
from app.fleet.context import (
    DelegationContext,
    InMemoryThreadStore,
    answering,
    use_delegation_context,
)
from app.fleet.delegate import (
    DelegateClient,
    DelegateRateLimited,
    DelegateRequestRejected,
    DelegateThreadGone,
    DelegateUnavailable,
    MessageExchange,
    MessageRead,
    ToolCallRead,
)
from app.fleet.manifests import AgentSpec, Fleet, FleetApp, OpenSpec
from app.fleet.tools import MAX_INTENT_LENGTH, build_delegate_tools
from app.tools import registry
from app.tools.registry import ToolError
from tests.scripted_provider import ScriptedProvider
from tests.scripted_provider import text_turn as _text


def _plan(app_name: str, request: str) -> Any:
    step = {"id": "s1", "do": "ask", "app": app_name, "request": request, "destructive": False}
    return _text(json.dumps({"steps": [step]}))


def _fleet() -> Fleet:
    return Fleet(
        apps=(
            FleetApp(
                name="chess",
                title="Chess",
                upstream="127.0.0.1:8000",
                agent=AgentSpec(
                    description="Plays chess.",
                    api="/api/agent",
                    examples=("move my knight to f3", "castle kingside"),
                ),
            ),
            FleetApp(
                name="tasks",
                title="Project Command Center",
                upstream="127.0.0.1:8100",
                agent=AgentSpec(
                    description="Manages projects and tasks.",
                    api="/api/agent",
                    examples=("what's due today",),
                ),
            ),
            # Openable, not delegable: conductor hands the user over to it.
            FleetApp(
                name="arcade",
                title="Arcade",
                upstream="127.0.0.1:8500",
                agent=None,
                open=OpenSpec(
                    description="Opens the arcade in the browser.",
                    path="/play",
                    intent_param="intent",
                    examples=("fire up the arcade",),
                ),
            ),
            FleetApp(name="odysseus", title="Odysseus", upstream="127.0.0.1:7000", agent=None),
        )
    )


def _exchange(
    content: str | None = "played e4",
    *,
    tool_calls: list[ToolCallRead] | None = None,
    stop_reason: str | None = "completed",
) -> MessageExchange:
    when = datetime(2026, 7, 11, 0, 0, 0)
    return MessageExchange(
        user_message=MessageRead(
            id=1, conversation_id=1, role="user", content="msg", created_at=when
        ),
        assistant_message=MessageRead(
            id=2,
            conversation_id=1,
            role="assistant",
            content=content,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            created_at=when,
        ),
    )


class FakeClient:
    """A scriptable stand-in for DelegateClient, shared across ask_ calls.

    ``send_effects`` is a queue of what each ``send_message`` yields (a
    MessageExchange to return, or an exception to raise); it defaults to a
    plain successful exchange. Every create/send/delete is recorded in ``log``.
    """

    def __init__(
        self, log: list[tuple[object, ...]], send_effects: Sequence[object] | None = None
    ) -> None:
        self._log = log
        self._next_id = 1
        self._send_effects = list(send_effects or [])

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        return None

    def create_conversation(self, *, title: str | None = None) -> int:
        cid = self._next_id
        self._next_id += 1
        self._log.append(("create", cid))
        return cid

    def send_message(
        self,
        conversation_id: int,
        message: str,
        *,
        confirm_token: str | None = None,
        context: dict[str, Any] | None = None,
        mode: str | None = None,
    ) -> MessageExchange:
        self._log.append(("send", conversation_id, message))
        effect: object = self._send_effects.pop(0) if self._send_effects else _exchange()
        if isinstance(effect, Exception):
            raise effect
        assert isinstance(effect, MessageExchange)
        return effect

    def cancel(self, conversation_id: int) -> bool:
        return False

    def delete_conversation(self, conversation_id: int) -> None:
        self._log.append(("delete", conversation_id))


def _factory(client: FakeClient) -> Callable[[FleetApp], FakeClient]:
    """A client_factory that always hands back the same shared fake client."""

    def factory(app: FleetApp) -> FakeClient:
        return client

    return factory


@pytest.fixture
def bound_context() -> Generator[DelegationContext, None, None]:
    context = DelegationContext(
        master_conversation_id="m1",
        thread_store=InMemoryThreadStore(),
    )
    with use_delegation_context(context):
        yield context


def _opened(context: DelegationContext) -> list[tuple[str, int]]:
    store = context.thread_store
    assert isinstance(store, InMemoryThreadStore)
    return [(app_name, thread) for _, app_name, thread in store.threads]


def _ask(name: str, message: str) -> str:
    result = registry.get_tool(name).fn(message=message)
    assert isinstance(result, str)
    return result


# --- registry integration -----------------------------------------------------


def test_tools_are_registered_with_manifest_descriptions_and_message_schema() -> None:
    names = build_delegate_tools(_fleet(), _factory(FakeClient([])))
    assert names == ["ask_chess", "ask_tasks", "open_arcade", "list_agents"]

    specs = {spec.name: spec for spec in registry.tool_specs()}
    assert set(specs) == {"ask_chess", "ask_tasks", "open_arcade", "list_agents"}
    assert specs["ask_chess"].description == "Plays chess."
    assert specs["ask_tasks"].description == "Manages projects and tasks."
    # Each ask_ tool takes a single required string `message`.
    for name in ("ask_chess", "ask_tasks"):
        schema = specs[name].parameters
        assert schema["properties"]["message"]["type"] == "string"
        assert schema["required"] == ["message"]
    # The open tool leads with the manifest's description and takes an
    # optional `intent` — a handoff with nothing to carry is still a handoff.
    assert specs["open_arcade"].description.startswith("Opens the arcade in the browser.")
    open_schema = specs["open_arcade"].parameters
    assert open_schema["properties"]["intent"]["type"] == "string"
    assert open_schema.get("required", []) == []


# --- open_<app> handoff --------------------------------------------------------


def _open(name: str, **kwargs: str) -> dict[str, object]:
    result = registry.get_tool(name).fn(**kwargs)
    assert isinstance(result, str)
    payload = json.loads(result)
    assert isinstance(payload, dict)
    return payload


def test_open_tool_returns_the_handoff_payload_with_the_users_intent() -> None:
    build_delegate_tools(_fleet(), _factory(FakeClient([])))

    payload = _open("open_arcade", intent="fire up the arcade")

    assert payload == {
        "handoff": "arcade",
        "title": "Arcade",
        "path": "/play",
        "upstream": "127.0.0.1:8500",
        "intent_param": "intent",
        "intent": "fire up the arcade",
    }


@pytest.mark.parametrize(
    ("surface", "spoken"),
    [("voice", True), ("room_speaker", True), ("desktop", False), (None, False)],
)
def test_open_tool_marks_a_spoken_turns_handoff(surface: str | None, spoken: bool) -> None:
    """chess#583: code marks a handoff the person said aloud, from the turn's
    surface, so the app can speak a reply that lands late."""
    build_delegate_tools(_fleet(), _factory(FakeClient([])))
    trace = run_trace.RunTrace(run_id="r", actor="a", utterance="u", surface=surface)

    with run_trace.tracing(trace):
        payload = _open("open_arcade", intent="fire up the arcade")
        blank = _open("open_arcade", intent="  ")

    assert payload.get("spoken", False) is spoken
    # No words handed over, no reply owed: nothing to mark.
    assert "spoken" not in blank


def test_open_tool_outside_a_turn_is_not_spoken() -> None:
    build_delegate_tools(_fleet(), _factory(FakeClient([])))

    assert "spoken" not in _open("open_arcade", intent="fire up the arcade")


def test_open_tool_omits_a_blank_intent() -> None:
    build_delegate_tools(_fleet(), _factory(FakeClient([])))

    payload = _open("open_arcade", intent="   ")

    # Nothing to carry: hand off to a bare URL rather than an empty query param.
    assert "intent" not in payload
    assert "intent_param" not in payload
    assert payload["handoff"] == "arcade"


def test_open_tool_truncates_an_overlong_intent() -> None:
    build_delegate_tools(_fleet(), _factory(FakeClient([])))

    payload = _open("open_arcade", intent="x" * 900)

    assert payload["intent"] == "x" * MAX_INTENT_LENGTH


def test_open_tool_makes_no_delegate_call(
    bound_context: DelegationContext,
) -> None:
    log: list[tuple[object, ...]] = []
    build_delegate_tools(_fleet(), _factory(FakeClient(log)))

    # A handoff asks the app for nothing, so there is no thread to keep.
    for _ in range(5):
        _open("open_arcade", intent="fire up the arcade")

    assert log == []
    assert _opened(bound_context) == []


# --- the thread choice (#262) ----------------------------------------------------


def test_every_ask_opens_a_fresh_thread(bound_context: DelegationContext) -> None:
    log: list[tuple[object, ...]] = []
    build_delegate_tools(_fleet(), _factory(FakeClient(log)))

    _ask("ask_tasks", "give me a report of my tasks")
    _ask("ask_tasks", "give me a report of my tasks")

    # The same read twice: two threads, so no answer comes from history.
    assert log == [
        ("create", 1),
        ("send", 1, "give me a report of my tasks"),
        ("create", 2),
        ("send", 2, "give me a report of my tasks"),
    ]
    assert _opened(bound_context) == [("tasks", 1), ("tasks", 2)]
    assert bound_context.used == {("tasks", 1), ("tasks", 2)}


def test_an_answer_goes_to_the_thread_that_asked(bound_context: DelegationContext) -> None:
    log: list[tuple[object, ...]] = []
    build_delegate_tools(_fleet(), _factory(FakeClient(log)))

    with answering("tasks", 7):
        _ask("ask_tasks", "add it (the person's answer to your question: Friday)")
        _ask("ask_chess", "play e4")  # another app inside the block opens its own
    _ask("ask_tasks", "what's due")

    assert log == [
        ("send", 7, "add it (the person's answer to your question: Friday)"),
        ("create", 1),
        ("send", 1, "play e4"),
        ("create", 2),
        ("send", 2, "what's due"),
    ]
    assert _opened(bound_context) == [("chess", 1), ("tasks", 2)]
    assert bound_context.used == {("tasks", 7), ("chess", 1), ("tasks", 2)}


def test_without_a_store_each_thread_is_deleted_after_its_call() -> None:
    log: list[tuple[object, ...]] = []
    effects = [_exchange(), DelegateUnavailable("down")]
    build_delegate_tools(_fleet(), _factory(FakeClient(log, send_effects=effects)))
    context = DelegationContext(master_conversation_id="mcp", thread_store=None)

    with use_delegation_context(context):
        _ask("ask_tasks", "what's due")
        with pytest.raises(ToolError):
            _ask("ask_tasks", "what's due")

    # The MCP server's case: nothing can answer a thread later.
    assert log == [
        ("create", 1),
        ("send", 1, "what's due"),
        ("delete", 1),
        ("create", 2),
        ("send", 2, "what's due"),
        ("delete", 2),
    ]


def test_the_thread_a_call_went_to_is_on_its_record(bound_context: DelegationContext) -> None:
    fleet = _fleet()
    build_delegate_tools(fleet, _factory(FakeClient([])))
    provider = ScriptedProvider([_plan("tasks", "what's due"), _text("Nothing.")])

    run = Interpreter(provider, fleet).run("what's due")

    (record,) = run.tool_calls
    assert record.app_thread == 1


# --- reply + activity note formatting -----------------------------------------


def test_reply_relays_text_and_a_compact_activity_note(bound_context: DelegationContext) -> None:
    exchange = _exchange(
        content="two tasks due: rent, dentist",
        tool_calls=[
            ToolCallRead(tool="list_tasks", arguments={}, result="[...]"),
            ToolCallRead(tool="get_focus_plan", arguments={}, error="blocked"),
        ],
    )
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=[exchange])))

    reply = _ask("ask_tasks", "what's due today")
    assert reply.startswith("two tasks due: rent, dentist")
    # Compact note names the tools; the failed one is marked, no raw transcript.
    assert "[tasks did: list_tasks, get_focus_plan(failed)]" in reply
    assert "[...]" not in reply  # the raw tool result never leaks into history


def test_the_apps_own_tools_are_recorded_structurally(
    bound_context: DelegationContext,
) -> None:
    """The note is prose for the model; the UI needs to know what a turn did.

    A panel that has to find "sort_music" inside a 12B's paraphrase of its own
    reply is a panel that stops working the first time the model rephrases.
    """
    exchange = _exchange(
        content="filed 5 into Dubstep",
        tool_calls=[ToolCallRead(tool="sort_music", arguments={}, result="{}")],
    )
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=[exchange])))

    from app.tools import runtime

    token = runtime.delegated_tools.set(None)
    try:
        _ask("ask_tasks", "sort my music")
        assert runtime.delegated_tools.get() == ("sort_music",)
    finally:
        runtime.delegated_tools.reset(token)


def test_a_dispatched_delegate_call_carries_what_the_app_ran(
    bound_context: DelegationContext,
) -> None:
    """End to end through a compiled turn: the record the UI reads."""
    exchange = _exchange(
        content="filed 5 into Dubstep",
        tool_calls=[ToolCallRead(tool="sort_music", arguments={}, result="{}")],
    )
    fleet = _fleet()
    build_delegate_tools(fleet, _factory(FakeClient([], send_effects=[exchange])))
    provider = ScriptedProvider([_plan("tasks", "sort my music")])

    run = Interpreter(provider, fleet).run("sort my music")

    (record,) = run.tool_calls
    assert record.app_tools == ["sort_music"]
    # And it stays out of the result text, apart from the activity note.
    assert "sort_music" not in (record.result or "").replace("[tasks did: sort_music]", "")


def test_empty_reply_reports_stop_reason(bound_context: DelegationContext) -> None:
    exchange = _exchange(content=None, stop_reason="max_iterations")
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=[exchange])))

    reply = _ask("ask_chess", "do a thing")
    assert "without a text reply" in reply
    assert "max_iterations" in reply


# --- 404 → recreate once -------------------------------------------------------


def test_404_recreates_thread_and_retries_once(bound_context: DelegationContext) -> None:
    log: list[tuple[object, ...]] = []
    effects = [DelegateThreadGone("gone"), _exchange(content="ok now")]
    build_delegate_tools(_fleet(), _factory(FakeClient(log, send_effects=effects)))

    reply = _ask("ask_chess", "play e4")

    assert reply.startswith("ok now")
    # create(1) → send(1) 404 → recreate(2) → send(2) ok.
    assert log == [
        ("create", 1),
        ("send", 1, "play e4"),
        ("create", 2),
        ("send", 2, "play e4"),
    ]
    assert _opened(bound_context) == [("chess", 1), ("chess", 2)]


def test_double_404_becomes_a_tool_error(bound_context: DelegationContext) -> None:
    effects = [DelegateThreadGone("gone"), DelegateThreadGone("gone again")]
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=effects)))

    with pytest.raises(ToolError, match="chess"):
        _ask("ask_chess", "play e4")


# --- typed faults → informative ToolError -------------------------------------


def test_rate_limited_becomes_tool_error_with_retry_hint(
    bound_context: DelegationContext,
) -> None:
    effects = [DelegateRateLimited("429", retry_after=9)]
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=effects)))

    with pytest.raises(ToolError) as excinfo:
        _ask("ask_tasks", "what's due")
    message = str(excinfo.value)
    assert "rate-limiting" in message
    assert "9s" in message
    assert "Do not retry" in message


def test_unavailable_becomes_tool_error(bound_context: DelegationContext) -> None:
    effects = [DelegateUnavailable("down")]
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=effects)))

    with pytest.raises(ToolError, match="unavailable"):
        _ask("ask_chess", "play e4")


class _FakeApp:
    """A fake app agent behind httpx.MockTransport for the real DelegateClient.

    Each ``POST …/messages`` records a write and then answers with
    ``message_status`` — the shape of PCC/music persisting a partial run and
    returning 5xx when the run dies after its tools ran (#60). ``refuse_connect``
    makes every request fail before it is sent.
    """

    def __init__(self, *, message_status: int = 502, refuse_connect: bool = False) -> None:
        self.message_status = message_status
        self.refuse_connect = refuse_connect
        self.writes: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if self.refuse_connect:
            raise httpx.ConnectError("connection refused")
        if request.url.path.endswith("/conversations"):
            return httpx.Response(201, json={"id": 7})
        self.writes.append(json.loads(request.content)["content"])
        return httpx.Response(self.message_status, json={"detail": "provider failed"})

    def factory(self, app: FleetApp) -> DelegateClient:
        transport = httpx.MockTransport(self.handle)
        return DelegateClient(
            f"http://{app.upstream}/api/agent", client=httpx.Client(transport=transport)
        )


@pytest.mark.parametrize("status", [500, 502, 504])
def test_5xx_after_a_write_reports_partial_work_and_never_suggests_retry(
    bound_context: DelegationContext, status: int
) -> None:
    app = _FakeApp(message_status=status)
    build_delegate_tools(_fleet(), app.factory)

    with pytest.raises(ToolError) as excinfo:
        _ask("ask_tasks", "add a task to pay rent")

    message = str(excinfo.value)
    assert "stopped partway" in message
    assert "may have been made" in message
    assert "Do not retry" in message
    assert "try again" not in message.lower()
    assert "unavailable" not in message
    # Exactly one write went out: conductor never resent it.
    assert app.writes == ["add a task to pay rent"]


def test_connect_error_keeps_the_unavailable_try_again_wording(
    bound_context: DelegationContext,
) -> None:
    app = _FakeApp(refuse_connect=True)
    build_delegate_tools(_fleet(), app.factory)

    with pytest.raises(ToolError) as excinfo:
        _ask("ask_tasks", "add a task to pay rent")

    message = str(excinfo.value)
    assert "unavailable right now" in message
    assert "try again shortly" in message
    assert app.writes == []


def test_outcome_unknown_audits_its_error_class(bound_context: DelegationContext) -> None:
    build_delegate_tools(_fleet(), _FakeApp(message_status=502).factory)

    with structlog.testing.capture_logs() as logs:
        with pytest.raises(ToolError):
            _ask("ask_tasks", "add a task to pay rent")

    events = [log for log in logs if log["event"] == "delegate_call"]
    assert [event["error"] for event in events] == ["DelegateOutcomeUnknown"]


def test_request_rejected_becomes_do_not_retry_tool_error(
    bound_context: DelegationContext,
) -> None:
    # A 422 means the request is at fault, not the app — the model must not be
    # told the app is down (a retry with the same message can never succeed).
    effects = [DelegateRequestRejected("POST → 422: rejected")]
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=effects)))

    with pytest.raises(ToolError, match="Do not retry"):
        _ask("ask_chess", "play e4")


def test_empty_message_is_rejected_before_any_network_call(
    bound_context: DelegationContext,
) -> None:
    log: list[tuple[object, ...]] = []
    build_delegate_tools(_fleet(), _factory(FakeClient(log)))

    with pytest.raises(ToolError, match="empty"):
        _ask("ask_chess", "   ")
    assert log == []  # the doomed request never left conductor
    for _ in range(3):  # and the rejected call didn't charge the budget of 3
        _ask("ask_chess", "again")


def test_oversized_message_is_rejected_before_any_network_call(
    bound_context: DelegationContext,
) -> None:
    log: list[tuple[object, ...]] = []
    build_delegate_tools(_fleet(), _factory(FakeClient(log)))

    with pytest.raises(ToolError, match="Shorten"):
        _ask("ask_chess", "x" * 8_001)
    assert log == []


# --- audit ---------------------------------------------------------------------


def test_every_delegate_call_emits_one_audit_event(bound_context: DelegationContext) -> None:
    build_delegate_tools(_fleet(), _factory(FakeClient([])))

    with structlog.testing.capture_logs() as logs:
        _ask("ask_chess", "play e4")

    events = [log for log in logs if log["event"] == "delegate_call"]
    assert len(events) == 1
    event = events[0]
    assert event["app"] == "chess"
    assert event["subagent_conversation_id"] == 1
    assert event["stop_reason"] == "completed"
    assert event["error"] is None
    assert isinstance(event["latency_ms"], int)


def test_failed_delegate_call_audits_the_error_class(bound_context: DelegationContext) -> None:
    effects = [DelegateUnavailable("down")]
    build_delegate_tools(_fleet(), _factory(FakeClient([], send_effects=effects)))

    with structlog.testing.capture_logs() as logs:
        with pytest.raises(ToolError):
            _ask("ask_chess", "play e4")

    events = [log for log in logs if log["event"] == "delegate_call"]
    assert len(events) == 1
    assert events[0]["error"] == "DelegateUnavailable"
    assert events[0]["stop_reason"] is None


# --- list_agents ---------------------------------------------------------------


def test_list_agents_reports_fleet_from_manifests() -> None:
    build_delegate_tools(_fleet(), _factory(FakeClient([])))

    listing = registry.get_tool("list_agents").fn()
    apps = {entry["app"]: entry for entry in listing["agents"]}
    assert set(apps) == {"chess", "tasks"}
    assert apps["chess"]["tool"] == "ask_chess"
    assert apps["chess"]["description"] == "Plays chess."
    assert apps["tasks"]["examples"] == ["what's due today"]
    # Openable apps are reported separately — they're a handoff, not a delegate.
    openable = {entry["app"]: entry for entry in listing["openable_apps"]}
    assert set(openable) == {"arcade"}
    assert openable["arcade"]["tool"] == "open_arcade"
    assert openable["arcade"]["examples"] == ["fire up the arcade"]
    # Only an app with neither block is inert.
    assert listing["inert_apps"] == ["odysseus"]


# --- a turn's path -------------------------------------------------------------


def test_a_plan_delegates_via_context_and_keeps_the_reply() -> None:
    """A plan that asks chess, then code's reply — the full path through the
    DelegationContext with a fake client."""
    log: list[tuple[object, ...]] = []
    exchange = _exchange(
        content="e4 played",
        tool_calls=[ToolCallRead(tool="make_move", arguments={"uci": "e2e4"}, result="{}")],
    )
    fleet = _fleet()
    build_delegate_tools(fleet, _factory(FakeClient(log, send_effects=[exchange])))

    provider = ScriptedProvider([_plan("chess", "play e4")])
    conductor = Interpreter(provider, fleet)

    context = DelegationContext(
        master_conversation_id="master-1",
        thread_store=InMemoryThreadStore(),
    )
    with use_delegation_context(context):
        result = conductor.run("play e4 in chess")

    assert result.stop_reason == "completed"
    assert [record.tool for record in result.tool_calls] == ["ask_chess"]
    (record,) = result.tool_calls
    assert record.error is None
    # The delegated reply + activity note is the step's result; with no typed
    # record (a v1 app) code's reply says it in the app's words.
    assert "e4 played" in (record.result or "")
    assert "[chess did: make_move]" in (record.result or "")
    assert result.reply == "chess said: e4 played"
    # The planner prompt carries the fleet's routing examples, not tool docstrings.
    system_prompt = provider.requests[0]["messages"][0]["content"]
    assert "- chess (ask): Plays chess." in system_prompt
    assert "move my knight to f3" in system_prompt
    assert provider.requests[0]["tools"] == []
    assert context.used == {("chess", 1)}
