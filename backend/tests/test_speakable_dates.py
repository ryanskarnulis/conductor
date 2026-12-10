"""Canonical tests for `speakable_dates` (conductor#228,
project-command-center#543): Kokoro read "2026-11-22" as digits and "minus",
so a date is said as words on the way to the voice.

Run here with a plain venv (`pip install httpx pydantic pytest`, then `pytest
client/python`). A consumer copies them next to its vendored client and swaps
the `speech_client` import for its own (`chessapp.speech_client`,
`app.ai.speech_client`). `today` is passed in, so no real clock is read.
"""

from __future__ import annotations

from datetime import date

import pytest

from app.ai.speech_client import speakable_dates

TODAY = date(2026, 11, 20)


def said(text: str, today: date = TODAY) -> str:
    return speakable_dates(text, today=today)


def test_a_date_this_year_is_said_as_month_and_day() -> None:
    reply = 'I updated "Test the fence" to be due on Sunday 2026-11-22.'
    spoken = 'I updated "Test the fence" to be due on Sunday November 22nd.'
    assert said(reply) == spoken


def test_ordinals() -> None:
    text = "due 2026-11-01, 2026-11-02, 2026-11-03 and 2026-11-11"
    spoken = "due November 1st, November 2nd, November 3rd and November 11th"
    assert said(text) == spoken
    text = "2026-12-12 2026-12-13 2026-12-21 2026-12-22"
    assert said(text) == "December 12th December 13th December 21st December 22nd"


def test_another_year_is_said() -> None:
    assert said("due 2027-01-05") == "due January 5th, 2027"
    assert said("done 2025-12-31") == "done December 31st, 2025"


def test_the_year_follows_the_today_given() -> None:
    assert said("due 2027-01-05", today=date(2027, 1, 1)) == "due January 5th"


@pytest.mark.parametrize(
    "text",
    [
        "ref 2026-13-40, order 12026-11-22-7",
        "2026-02-30 is not a day",
        "no dates here",
        "",
    ],
)
def test_what_isnt_a_date_is_left_alone(text: str) -> None:
    assert said(text) == text
