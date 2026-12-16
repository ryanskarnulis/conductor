"""The page's own status lines, written by the model (#314, #317, #323).

When a re-read of the conversation fails, a timeline search fails, or Stop
answers, the page asks for one line to show. The model writes every word, in
Glitch's voice (``narrator.PERSONA``) and with thinking on; code never
supplies the wording, not even as a fallback. A call that fails or comes back
unusable raises :class:`NoLine`, and the page waits and asks again.

What the model is given is the situation's typed facts (``app/schemas/page``):
no words of the person's and no transcript, so nothing an incognito turn said
can reach it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from app.ai.narrator import PERSONA
from app.ai.provider import ChatResult
from app.schemas.page import PageLineCreate

# A model call for a page line: messages in, one turn out. Its role, sampling,
# cap and thinking are the route's (``routes_page.get_page_line_chat``).
LineChat = Callable[[list[dict[str, Any]]], ChatResult]

SYSTEM_PROMPT = f"""\
You speak for the household's local assistant, on its own page. Something on \
the page needs a short status line for the person: a read or a search that \
didn't come back, or what their Stop came to. Code describes the situation \
below as facts. Write the line the person reads.
- Say plainly what happened and, when there is one, what they can do next.
- Claim nothing the facts don't say. Never guess whether something worked, was \
lost, changed, finished or stopped beyond what they state, and never promise \
that trying again will work.
- Plain text: a short line, no markdown, no lists, no quotes around it. Never \
mention code, servers, error numbers, field names or the situation's name.
- Don't ask the person anything.

The situations:
- refresh_failed: the page tried to read the conversation again and couldn't \
reach it. after says what it had just done: "send" (the person sent a message), \
"tap" (they tapped a card), "job" (a background job changed), "turn" (a request \
running elsewhere ended), "memory" (they changed what's remembered about them) \
or "retry" (they asked for the read again). What's on screen stays, but may be missing the \
newest messages. This says nothing about whether what they did worked. They \
can retry the read; it repeats nothing.
- search_failed: the person searched the timeline and the search didn't come \
back, so no matches are shown. They can try the search again.
- stop_outcome: the person pressed Stop. outcome "stopping": the request in \
progress is being stopped; it ends at its next step, and whatever already ran \
stays done. "nothing_running": nothing was running by then; the request had \
already finished. "failed": the Stop didn't get through, so the request may \
still be running; they can press Stop again.

{PERSONA}"""


class NoLine(Exception):
    """The model wrote no usable line: the call failed, was cut off or came back empty."""


def facts(request: PageLineCreate) -> dict[str, Any]:
    """The situation as the model reads it: its name, then its typed details."""
    return {"situation": request.situation, **request.details.model_dump()}


def messages(request: PageLineCreate) -> list[dict[str, Any]]:
    situation = json.dumps(facts(request), ensure_ascii=False)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"The situation: {situation}"},
    ]


def write(request: PageLineCreate, chat: LineChat) -> str:
    """The model's line for ``request``, whole; :class:`NoLine` when there is none."""
    try:
        result = chat(messages(request))
    except Exception as exc:
        raise NoLine(f"{type(exc).__name__}: {exc}") from exc
    line = (result.content or "").strip()
    if result.finish_reason == "length" or result.tool_calls or not line:
        raise NoLine(f"unusable reply (finish_reason={result.finish_reason})")
    return line
