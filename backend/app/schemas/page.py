"""The page's status-line request (``POST /agent/page-line``): typed facts only.

Each situation has its own details, every field an enum, and nothing else is
taken: no words of the person's, no transcript, no free text at all.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RefreshDetails(_Strict):
    # What the page had just done when it read the conversation again: a
    # send, a card's tap, a job's event, the end of a turn it didn't send, a
    # change in the memory list, or the person's own retry.
    after: Literal["send", "tap", "job", "turn", "memory", "retry"]


class NoDetails(_Strict):
    pass


class StopDetails(_Strict):
    # What ``POST …/cancel`` came to: a turn was asked to stop, none was
    # running, or the request never got an answer.
    outcome: Literal["stopping", "nothing_running", "failed"]


class RefreshFailed(_Strict):
    situation: Literal["refresh_failed"]
    details: RefreshDetails


class SearchFailed(_Strict):
    situation: Literal["search_failed"]
    details: NoDetails


class StopOutcome(_Strict):
    situation: Literal["stop_outcome"]
    details: StopDetails


PageLineCreate = Annotated[
    RefreshFailed | SearchFailed | StopOutcome, Field(discriminator="situation")
]


class PageLineRead(BaseModel):
    # The model's line, whole.
    line: str
