"""Fleet discovery: read the sibling apps' ``app.yaml`` manifests.

The fleet is declarative. Each app in the workspace drops an ``app.yaml`` at its
repo root (schema in ``../gateway/README.md``); an app that ships a standard
agent adds an ``agent:`` block (``../agent-standard/app-yaml-agent-block.md``),
and an app the user is better off *inside* adds an ``open:`` block
(``../agent-standard/app-yaml-open-block.md``); either may declare a ``glance:``
(``../agent-standard/app-yaml-glance-block.md``), the one read-only summary
endpoint conductor's ``look(app)`` step reads. Conductor scans
``{fleet_manifest_dir}/*/app.yaml``, records every well-formed app as a fleet
member, and learns from those blocks what it can do with each one: delegate to
it, hand the user over to it, both, or neither. Adding an app to the fleet is
then purely declarative: no conductor code changes.

Discovery never crashes on a bad manifest. A file that isn't valid YAML, isn't
a mapping, or is missing a required field is skipped with a ``structlog``
warning; conductor's own manifest is skipped silently (it is the delegation
root and must never be a delegate of itself); a malformed ``agent:`` block
degrades the app to a non-agent fleet member (recorded, but it gets no tool).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
import yaml

from app.config import get_settings

logger = structlog.get_logger(__name__)

# Conductor's own manifest name — skipped during discovery. Conductor is the
# delegation root; the depth-1 rule (../agent-standard/STANDARD.md) forbids it
# from ever being another agent's delegate, so it never builds a tool for
# itself even if its own app.yaml is inside the scanned directory.
SELF_APP_NAME = "conductor"


@dataclass(frozen=True)
class AgentSpec:
    """An app's ``agent:`` block: what the agent does and how to reach it."""

    # One sentence, third person — becomes the delegate tool's description.
    description: str
    # Delegate API base path on the app's upstream, e.g. "/api/agent".
    api: str
    # Routing hints; conductor embeds them in its system prompt.
    examples: tuple[str, ...]
    # Optional path prefix conductor may proxy a *browser* request to
    # (``../agent-standard/app-yaml-agent-block.md``), so a page in conductor's
    # UI can act on the app without a model turn and without a cross-origin
    # request. ``None`` — the usual case — means the app has no such surface.
    actions: str | None = None
    # ``confirms: true``: the app gates every write its user should confirm and
    # asks itself (delegate-api "Confirmation"), or has none. Conductor then
    # passes destructive asks straight through; without it, conductor asks
    # first (#68).
    confirms: bool = False
    # ``context: true``: the app takes delegate v1.2 (#202): ``context`` and
    # ``mode: "read"`` on a message, and ``needs_input`` when it asks. Conductor
    # sends those only to an app that declares it (a v1.1 app may 422 them).
    context: bool = False


@dataclass(frozen=True)
class OpenSpec:
    """An app's ``open:`` block: hand the *user* over instead of delegating.

    Some apps are places you go, not services you call — chess is a board you
    play in, and relaying moves through conductor's chat is a worse game than
    the app itself. Such an app declares ``open:`` (instead of, or alongside,
    ``agent:``) and conductor builds it an ``open_<app>`` tool that redirects
    the browser rather than an ``ask_<app>`` that proxies it.
    """

    # One sentence, second person — becomes the open tool's description.
    description: str
    # Path on the app's front door to land on, e.g. "/".
    path: str
    # Query param the user's own words ride along in, e.g. "intent". ``None``
    # means the app takes no intent: hand off to a bare URL.
    intent_param: str | None
    # Routing hints; conductor embeds them in its system prompt.
    examples: tuple[str, ...]


# The default path of an app's glance endpoint (agent-standard#21).
DEFAULT_GLANCE_PATH = "/api/agent/glance"


@dataclass(frozen=True)
class GlanceSpec:
    """An app's ``glance:`` block: one read-only summary endpoint (#73).

    ``look(app)`` reads it with a plain GET (no agent loop, no model call).
    The app's absence of the block is the discovery signal that it has none.
    """

    # One line: what the summary holds. It goes in the planner's prompt so the
    # 12B knows which questions a look can answer.
    holds: str
    # The endpoint on the app's upstream.
    path: str = DEFAULT_GLANCE_PATH


@dataclass(frozen=True)
class FleetApp:
    """One fleet member. ``agent``/``open``/``glance`` are ``None`` when not declared.

    The three are independent: an app may be delegable (``agent:``), openable
    (``open:``), readable at a glance (``glance:``), any mix, or none (a fleet
    member conductor can only name).
    """

    name: str
    title: str
    # host:port — the manifest's upstream, with the host half rewritten when
    # `fleet_upstream_host` is set (docker); the port is always preserved.
    upstream: str
    agent: AgentSpec | None
    open: OpenSpec | None = None
    glance: GlanceSpec | None = None

    @property
    def has_glance(self) -> bool:
        return self.glance is not None

    @property
    def glance_url(self) -> str:
        """URL of this app's glance endpoint, e.g. ``http://127.0.0.1:8100/api/agent/glance``.

        Raises :class:`ValueError` for an app without a glance — callers gate on
        :attr:`has_glance` first.
        """
        if self.glance is None:
            raise ValueError(f"{self.name} has no glance block")
        return f"http://{self.upstream}{self.glance.path}"

    @property
    def has_agent(self) -> bool:
        return self.agent is not None

    @property
    def has_open(self) -> bool:
        return self.open is not None

    @property
    def agent_base_url(self) -> str:
        """Base URL of this app's delegate API, e.g. ``http://127.0.0.1:8100/api/agent``.

        Raises :class:`ValueError` for a non-agent app — callers gate on
        :attr:`has_agent` (or iterate :meth:`Fleet.agent_apps`) first.
        """
        if self.agent is None:
            raise ValueError(f"{self.name} has no agent block")
        return f"http://{self.upstream}{self.agent.api}"

    @property
    def actions_base_url(self) -> str:
        """Base URL of the prefix this app lets conductor proxy a page's calls to.

        Raises :class:`ValueError` when the app declares none, which is the
        normal case — the proxy route gates on it rather than guessing a path.
        """
        if self.agent is None or not self.agent.actions:
            raise ValueError(f"{self.name} declares no actions prefix")
        return f"http://{self.upstream}{self.agent.actions}"


@dataclass(frozen=True)
class Fleet:
    """The discovered fleet: every member, tool-bearing or not."""

    apps: tuple[FleetApp, ...]

    def agent_apps(self) -> tuple[FleetApp, ...]:
        """Members that ship an agent (the ones conductor delegates to)."""
        return tuple(app for app in self.apps if app.has_agent)

    def open_apps(self) -> tuple[FleetApp, ...]:
        """Members conductor can hand the user off to (the ones it opens)."""
        return tuple(app for app in self.apps if app.has_open)

    def glance_apps(self) -> tuple[FleetApp, ...]:
        """Members with a glance, the ones ``look`` can read (#73)."""
        return tuple(app for app in self.apps if app.has_glance)

    def inert_apps(self) -> tuple[FleetApp, ...]:
        """Members conductor can neither delegate to nor open — it can only
        name them. An app is inert only when it declares *neither* block."""
        return tuple(app for app in self.apps if not app.has_agent and not app.has_open)

    def get(self, name: str) -> FleetApp | None:
        return next((app for app in self.apps if app.name == name), None)


def _rewrite_host(upstream: str, upstream_host: str) -> str | None:
    """Return ``upstream`` with its host replaced by ``upstream_host`` (port kept).

    Returns ``None`` if ``upstream`` isn't ``host:port``. An empty
    ``upstream_host`` leaves the manifest value verbatim.
    """
    host, sep, port = upstream.rpartition(":")
    if not sep or not host or not port:
        return None
    if not upstream_host:
        return upstream
    return f"{upstream_host}:{port}"


def _parse_agent(block: Any) -> AgentSpec | None:
    """An :class:`AgentSpec` from a manifest ``agent:`` block, or ``None``.

    ``None`` means "no usable agent" — either the block is absent or it is
    malformed (missing ``description``/``api``, or wrong types). A malformed
    block is treated as absent so the app stays a fleet member without a tool.
    """
    if block is None:
        return None
    if not isinstance(block, dict):
        return None
    description = block.get("description")
    api = block.get("api")
    if not isinstance(description, str) or not description.strip():
        return None
    if not isinstance(api, str) or not api.startswith("/"):
        return None
    raw_examples = block.get("examples") or []
    examples: tuple[str, ...] = ()
    if isinstance(raw_examples, list):
        examples = tuple(str(e) for e in raw_examples if isinstance(e, str))
    # A malformed `actions` costs the app its proxy prefix and nothing else —
    # same rule as the block itself. It must be a rooted path: it is the whole
    # of what conductor will forward to, so "anything" is not an option.
    raw_actions = block.get("actions")
    actions = (
        raw_actions.rstrip("/")
        if isinstance(raw_actions, str) and raw_actions.startswith("/")
        else None
    )
    return AgentSpec(
        description=description.strip(),
        api=api,
        examples=examples,
        actions=actions,
        # Only a literal true: anything else keeps conductor's own question.
        confirms=block.get("confirms") is True,
        context=block.get("context") is True,
    )


def _parse_open(block: Any) -> OpenSpec | None:
    """An :class:`OpenSpec` from a manifest ``open:`` block, or ``None``.

    Same contract as :func:`_parse_agent`: absent or malformed both mean "not
    openable", so a bad block costs the app its open tool, never the fleet its
    discovery. ``path`` defaults to ``/``; a blank ``intent_param`` means the
    app wants no intent forwarded.
    """
    if not isinstance(block, dict):
        return None
    description = block.get("description")
    if not isinstance(description, str) or not description.strip():
        return None
    path = block.get("path", "/")
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    raw_param = block.get("intent_param")
    intent_param = raw_param.strip() if isinstance(raw_param, str) and raw_param.strip() else None
    raw_examples = block.get("examples") or []
    examples: tuple[str, ...] = ()
    if isinstance(raw_examples, list):
        examples = tuple(str(e) for e in raw_examples if isinstance(e, str))
    return OpenSpec(
        description=description.strip(),
        path=path,
        intent_param=intent_param,
        examples=examples,
    )


def _parse_glance(block: Any) -> GlanceSpec | None:
    """A :class:`GlanceSpec` from a manifest ``glance:`` block, or ``None``.

    Same contract as the other blocks: absent or malformed both mean "no
    glance", so a bad block costs the app its ``look`` and nothing else.
    ``holds`` is required (one line, whitespace collapsed); ``path`` defaults
    to :data:`DEFAULT_GLANCE_PATH` and must be a rooted path.
    """
    if not isinstance(block, dict):
        return None
    holds = block.get("holds")
    if not isinstance(holds, str) or not holds.strip():
        return None
    path = block.get("path", DEFAULT_GLANCE_PATH)
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    return GlanceSpec(holds=" ".join(holds.split()), path=path)


def _load_manifest(path: Path, *, upstream_host: str, self_name: str) -> FleetApp | None:
    """Parse one ``app.yaml`` into a :class:`FleetApp`, or ``None`` to skip it."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        logger.warning("fleet_manifest_unreadable", path=str(path), error=str(exc))
        return None
    if not isinstance(raw, dict):
        logger.warning("fleet_manifest_not_a_mapping", path=str(path))
        return None

    name = raw.get("name")
    title = raw.get("title")
    upstream = raw.get("upstream")
    if not isinstance(name, str) or not name:
        logger.warning("fleet_manifest_missing_field", path=str(path), field="name")
        return None
    if name == self_name:
        # Conductor's own manifest — expected, not an error.
        logger.debug("fleet_manifest_skipped_self", path=str(path), name=name)
        return None
    if not isinstance(title, str) or not title:
        logger.warning("fleet_manifest_missing_field", path=str(path), field="title", name=name)
        return None
    if not isinstance(upstream, str) or not upstream:
        logger.warning("fleet_manifest_missing_field", path=str(path), field="upstream", name=name)
        return None

    resolved_upstream = _rewrite_host(upstream, upstream_host)
    if resolved_upstream is None:
        logger.warning("fleet_manifest_bad_upstream", path=str(path), name=name, upstream=upstream)
        return None

    agent = _parse_agent(raw.get("agent"))
    if raw.get("agent") is not None and agent is None:
        logger.warning("fleet_agent_block_malformed", path=str(path), name=name)

    open_spec = _parse_open(raw.get("open"))
    if raw.get("open") is not None and open_spec is None:
        logger.warning("fleet_open_block_malformed", path=str(path), name=name)

    glance = _parse_glance(raw.get("glance"))
    if raw.get("glance") is not None and glance is None:
        logger.warning("fleet_glance_block_malformed", path=str(path), name=name)

    return FleetApp(
        name=name,
        title=title,
        upstream=resolved_upstream,
        agent=agent,
        open=open_spec,
        glance=glance,
    )


def discover_fleet(
    manifest_dir: Path,
    *,
    upstream_host: str = "",
    self_name: str = SELF_APP_NAME,
) -> Fleet:
    """Scan ``{manifest_dir}/*/app.yaml`` and return the discovered :class:`Fleet`.

    Deterministic (apps sorted by directory name). Bad manifests are skipped
    with a warning, never raised; a second manifest with an already-seen app
    name is skipped with a warning naming its path (first in sorted order wins); ``self_name`` is skipped silently. When
    ``upstream_host`` is set, every app's upstream host is rewritten to it
    (port preserved) — docker reaches host-bound apps via
    ``host.docker.internal``.
    """
    apps: list[FleetApp] = []
    first_path: dict[str, Path] = {}
    if not manifest_dir.is_dir():
        logger.warning("fleet_manifest_dir_missing", path=str(manifest_dir))
        return Fleet(apps=())
    for path in sorted(manifest_dir.glob("*/app.yaml")):
        app = _load_manifest(path, upstream_host=upstream_host, self_name=self_name)
        if app is None:
            continue
        if app.name in first_path:
            # A second checkout of the same app (`chess-528/`). Keep the first
            # in sorted order; failing would take the whole backend down over a
            # stray worktree, and the sort makes the winner deterministic.
            logger.warning(
                "fleet_manifest_duplicate_name",
                name=app.name,
                path=str(path),
                kept=str(first_path[app.name]),
            )
            continue
        first_path[app.name] = path
        apps.append(app)
    logger.info(
        "fleet_discovered",
        manifest_dir=str(manifest_dir),
        apps=len(apps),
        agents=sum(1 for app in apps if app.has_agent),
        openable=sum(1 for app in apps if app.has_open),
        glances=sum(1 for app in apps if app.has_glance),
    )
    return Fleet(apps=tuple(apps))


def wait_for_copies(folder: Path, seconds: float = 30) -> None:
    """In Docker the manifests are copies, and after a reboot they can be old:
    nothing makes the backend start after the ``manifests`` container then. So
    wait for a pass that began after this. If none comes, the old copies are
    better than no apps. Without the marker they aren't copies."""
    marker, started = folder / ".gathered", time.time()
    while marker.exists() and marker.stat().st_mtime < started:
        if time.time() > started + seconds:
            logger.warning("fleet_copies_are_old", folder=str(folder))
            return
        time.sleep(0.1)


def fleet_from_settings() -> Fleet:
    """The fleet as configured (``FLEET_MANIFEST_DIR`` / ``FLEET_UPSTREAM_HOST``)."""
    settings = get_settings()
    wait_for_copies(Path(settings.fleet_manifest_dir))
    return discover_fleet(
        settings.fleet_manifest_dir,
        upstream_host=settings.fleet_upstream_host,
    )
