"""The page's model-written status lines (#314, #317, #323).

``POST /agent/page-line`` takes a situation and its typed facts and answers
the line the model wrote for it (:mod:`app.ai.page_line`). **502** when the
model wrote none: the page keeps its wordless spinner and asks again; code
never words the line. **422** for any situation or detail it doesn't know.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status

from app.ai import foreground, page_line
from app.ai.provider import ChatResult
from app.ai.providers.llamacpp import provider_from_settings
from app.api.rate_limit import rate_limit
from app.schemas.page import PageLineCreate, PageLineRead

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/agent", tags=["agent"])


def get_page_line_chat() -> Generator[page_line.LineChat, None, None]:
    """The model for a page line; tests override this dependency.

    The narrator's role: like a narrated reply, the line reports what happened
    from facts code gathered, in Glitch's voice, and never answers a question
    of the person's (the speaker's job). Thinking is on whatever the profile
    says, and the cap is the role's own (no length cap of the route's)."""
    provider = provider_from_settings()

    def chat(messages: list[dict[str, Any]]) -> ChatResult:
        return provider.chat(messages, role="narrator", enable_thinking=True)

    try:
        yield chat
    finally:
        provider.close()


@router.post(
    "/page-line",
    response_model=PageLineRead,
    dependencies=[Depends(rate_limit("page_lines", per_min_attr="fleet_actions_per_min"))],
)
def write_page_line(
    data: PageLineCreate,
    chat: page_line.LineChat = Depends(get_page_line_chat),
) -> PageLineRead:
    """The model's line for the page's situation. No conversation is read."""
    # The GPU is the person's meanwhile, as in a turn: a think yields (#78).
    foreground.entered()
    try:
        line = page_line.write(data, chat)
    except page_line.NoLine as exc:
        logger.warning("page_line_failed", situation=data.situation, error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail="no line was written"
        ) from exc
    finally:
        foreground.left()
    logger.info("page_line", situation=data.situation)
    return PageLineRead(line=line)
