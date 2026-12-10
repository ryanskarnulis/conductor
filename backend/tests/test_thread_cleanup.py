"""Subagent-thread cleanup (#262), against httpx.MockTransport.

Each app answers the thread ``DELETE`` the way the scenario needs; what matters
is that every thread to go gets a ``DELETE`` with conductor's actor, that no
app fault escapes, that a row goes only once nothing is left to delete (the
app confirmed, it was gone, or no agent app is left to tell) while a failed
delete keeps its row for a later cleanup (#293), and that a thread a question
may still need is left alone.
"""

from __future__ import annotations

from collections.abc import Callable

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.api import routes_agent
from app.db.models import Conversation, DelegateThread, utcnow
from app.fleet.delegate import CONDUCTOR_ACTOR, DelegateClient
from app.fleet.manifests import AgentSpec, Fleet, FleetApp
from app.fleet.thread_cleanup import SubagentThreadCleanup
from app.fleet.thread_store import DbThreadStore
from app.main import app as fastapi_app


def _agent_app(name: str, port: int) -> FleetApp:
    return FleetApp(
        name=name,
        title=name.title(),
        upstream=f"127.0.0.1:{port}",
        agent=AgentSpec(description=f"{name} agent.", api="/api/agent", examples=()),
    )


_FLEET = Fleet(
    apps=(
        _agent_app("tasks", 8100),
        _agent_app("chess", 8000),
        FleetApp(name="odysseus", title="Odysseus", upstream="127.0.0.1:7000", agent=None),
    )
)

Handler = Callable[[httpx.Request], httpx.Response]


def _cleanup(
    session_factory: sessionmaker[Session], handler: Handler, seen: list[httpx.Request]
) -> SubagentThreadCleanup:
    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def factory(app: FleetApp) -> DelegateClient:
        http = httpx.Client(transport=httpx.MockTransport(recording))
        return DelegateClient(app.agent_base_url, client=http)

    return SubagentThreadCleanup(_FLEET, session_factory, client_factory=factory)


def _rows(session_factory: sessionmaker[Session], master: str) -> list[tuple[str, int]]:
    with session_factory() as session:
        return [
            (row.app_name, row.subagent_conversation_id)
            for row in session.execute(
                select(DelegateThread).where(DelegateThread.master_conversation_id == master)
            ).scalars()
        ]


def test_every_mapped_thread_is_deleted_and_rows_dropped(
    session_factory: sessionmaker[Session],
) -> None:
    store = DbThreadStore(session_factory)
    store.add("1", "tasks", 41)
    store.add("1", "chess", 7)
    store.add("2", "tasks", 99)  # another master's thread is left alone
    seen: list[httpx.Request] = []

    _cleanup(session_factory, lambda _: httpx.Response(204), seen)("1")

    assert sorted(str(request.url) for request in seen) == [
        "http://127.0.0.1:8000/api/agent/conversations/7",
        "http://127.0.0.1:8100/api/agent/conversations/41",
    ]
    assert all(request.method == "DELETE" for request in seen)
    assert all(request.headers["X-Agent-Actor"] == CONDUCTOR_ACTOR for request in seen)
    assert _rows(session_factory, "1") == []
    assert _rows(session_factory, "2") == [("tasks", 99)]


def test_app_faults_are_swallowed_and_only_failed_deletes_keep_their_rows(
    session_factory: sessionmaker[Session],
) -> None:
    """404 (already gone), a transport error, a 503, and an app no longer in
    the fleet: none escapes. The gone thread's and the agentless apps' rows go
    (nothing left to delete); the failed ones stay for a later cleanup (#293)."""
    store = DbThreadStore(session_factory)
    store.add("1", "tasks", 41)  # already gone
    store.add("1", "chess", 7)  # app down
    store.add("1", "chess", 8)  # app erroring
    store.add("1", "odysseus", 3)  # inert now: no agent to tell
    store.add("1", "retired", 5)  # left the fleet entirely

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8100:
            return httpx.Response(404)
        if request.url.path.endswith("/8"):
            return httpx.Response(503)
        raise httpx.ConnectError("connection refused", request=request)

    seen: list[httpx.Request] = []
    _cleanup(session_factory, handler, seen)("1")

    assert {request.url.port for request in seen} == {8000, 8100}
    assert sorted(_rows(session_factory, "1")) == [("chess", 7), ("chess", 8)]


def test_an_app_that_confirms_has_its_row_removed(
    session_factory: sessionmaker[Session],
) -> None:
    DbThreadStore(session_factory).add("1", "tasks", 41)
    seen: list[httpx.Request] = []

    _cleanup(session_factory, lambda _: httpx.Response(204), seen)("1")

    assert len(seen) == 1
    assert _rows(session_factory, "1") == []


def test_a_thread_already_gone_has_its_row_removed(
    session_factory: sessionmaker[Session],
) -> None:
    DbThreadStore(session_factory).add("1", "tasks", 41)
    seen: list[httpx.Request] = []

    _cleanup(session_factory, lambda _: httpx.Response(404), seen)("1")

    assert len(seen) == 1
    assert _rows(session_factory, "1") == []


def test_an_app_down_keeps_the_row(session_factory: sessionmaker[Session]) -> None:
    DbThreadStore(session_factory).add("1", "tasks", 41)

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    seen: list[httpx.Request] = []
    _cleanup(session_factory, down, seen)("1")

    assert len(seen) == 1
    assert _rows(session_factory, "1") == [("tasks", 41)]


def test_a_later_settle_retries_an_earlier_window_s_kept_row(
    session_factory: sessionmaker[Session],
) -> None:
    """A row kept in this window is swept once the window is over."""
    DbThreadStore(session_factory).add("1:30", "tasks", 41)
    seen: list[httpx.Request] = []
    _cleanup(session_factory, lambda _: httpx.Response(503), seen).settle(
        1, "1:30", frozenset({("tasks", 41)})
    )
    assert _rows(session_factory, "1:30") == [("tasks", 41)]

    # The next window's request touched nothing of the old one; it retries it.
    retried: list[httpx.Request] = []
    _cleanup(session_factory, lambda _: httpx.Response(204), retried).settle(1, "1:50", frozenset())

    assert [str(request.url) for request in retried] == [
        "http://127.0.0.1:8100/api/agent/conversations/41"
    ]
    assert _rows(session_factory, "1:30") == []


def test_a_later_cleanup_retries_an_ended_conversation_s_kept_row(
    session_factory: sessionmaker[Session],
) -> None:
    """A deleted conversation or closed side thread takes no more turns, so
    no settle of its own ever comes: any later cleanup retries its rows."""
    with session_factory() as session:
        deleted = Conversation(title="side", kind="thread", deleted_at=utcnow())
        closed = Conversation(title="side", kind="thread", closed_at=utcnow())
        live = Conversation(title="side", kind="thread")
        timeline = Conversation(title="timeline", kind="timeline")
        session.add_all([deleted, closed, live, timeline])
        session.commit()
        ids = (deleted.id, closed.id, live.id, timeline.id)
    deleted_id, closed_id, live_id, timeline_id = ids
    store = DbThreadStore(session_factory)
    store.add(str(deleted_id), "tasks", 41)
    store.add(str(closed_id), "chess", 7)
    store.add(str(live_id), "tasks", 50)  # a live side thread's: a question may wait

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _cleanup(session_factory, down, [])(str(deleted_id))
    _cleanup(session_factory, down, [])(str(closed_id))
    assert _rows(session_factory, str(deleted_id)) == [("tasks", 41)]
    assert _rows(session_factory, str(closed_id)) == [("chess", 7)]

    # The apps are back; a timeline request's settle sweeps the ended ones.
    seen: list[httpx.Request] = []
    _cleanup(session_factory, lambda _: httpx.Response(204), seen).settle(
        timeline_id, str(timeline_id), frozenset()
    )

    assert sorted(str(request.url).rsplit("/", 1)[1] for request in seen) == ["41", "7"]
    assert _rows(session_factory, str(deleted_id)) == []
    assert _rows(session_factory, str(closed_id)) == []
    assert _rows(session_factory, str(live_id)) == [("tasks", 50)]


def test_a_master_with_no_threads_makes_no_calls(session_factory: sessionmaker[Session]) -> None:
    seen: list[httpx.Request] = []
    _cleanup(session_factory, lambda _: httpx.Response(204), seen)("1")
    assert seen == []


def test_deleting_a_conversation_cleans_up_its_threads(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # The timeline is never deleted (#82); a side thread (#139) will be.
    with session_factory() as session:
        thread = Conversation(title="side", kind="thread")
        session.add(thread)
        session.commit()
        conversation_id = thread.id
    DbThreadStore(session_factory).add(str(conversation_id), "tasks", 41)
    seen: list[httpx.Request] = []
    fastapi_app.dependency_overrides[routes_agent.get_thread_cleanup] = lambda: _cleanup(
        session_factory, lambda _: httpx.Response(503), seen
    )

    response = client.delete(f"/api/agent/conversations/{conversation_id}")

    # An app fault never fails the person's delete; the row stays to retry (#293).
    assert response.status_code == 204
    assert [str(request.url) for request in seen] == [
        "http://127.0.0.1:8100/api/agent/conversations/41"
    ]
    assert _rows(session_factory, str(conversation_id)) == [("tasks", 41)]


def test_a_conversation_s_threads_go_from_every_window(
    session_factory: sessionmaker[Session],
) -> None:
    store = DbThreadStore(session_factory)
    store.add("1", "tasks", 41)
    store.add("1:30", "tasks", 42)  # a later window of the same conversation
    store.add("11", "tasks", 43)  # another conversation whose id starts the same
    seen: list[httpx.Request] = []

    _cleanup(session_factory, lambda _: httpx.Response(204), seen)("1")

    assert sorted(str(request.url).rsplit("/", 1)[1] for request in seen) == ["41", "42"]
    assert _rows(session_factory, "11") == [("tasks", 43)]


def test_settle_deletes_what_the_request_is_done_with_and_earlier_windows(
    session_factory: sessionmaker[Session],
) -> None:
    store = DbThreadStore(session_factory)
    store.add("1", "tasks", 40)  # an earlier window's: its cards lapsed with it
    store.add("1:30", "tasks", 41)  # this request's, nothing waits on it
    store.add("1:30", "tasks", 42)  # this window's, a card waits on it
    store.add("1:30", "chess", 7)  # another request's, still running
    store.add("2", "tasks", 99)  # another conversation's
    seen: list[httpx.Request] = []

    _cleanup(session_factory, lambda _: httpx.Response(204), seen).settle(
        1, "1:30", frozenset({("tasks", 41), ("tasks", 77)})
    )

    assert sorted(str(request.url).rsplit("/", 1)[1] for request in seen) == ["40", "41"]
    assert _rows(session_factory, "1:30") == [("tasks", 42), ("chess", 7)]
    assert _rows(session_factory, "2") == [("tasks", 99)]
