"""The plan-level eval cases (#70): spike D1's bench, promoted.

Every routing golden re-labelled as a plan, the S1–S16 scenarios, D1's old
held-out set (the ``mixed`` group since #142: it was tuned against), and the
long-plan cases (6–10 steps) added when the 5-step limit went (decided
2026-11-06). Each case lists the plan shapes that count as correct; a sample
passes when the compiled plan is valid and matches one of them. The held-out
set lives apart, in ``held_out_cases.py``.

Run by ``test_plan_evals.py`` (opt-in, the real model). Pure data and
matchers: no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from itertools import permutations
from typing import Any

from pydantic import BaseModel

from app.ai import facts
from app.ai import plan as plans
from app.ai import recall
from app.ai.runtime import ToolCallRecord
from app.ai.state_block import ON_A_CARD, Heard, calendar_lines, cut_off_line


@dataclass(frozen=True)
class M:
    """One expected step: its kind(s), app, words, and flags."""

    do: str | tuple[str, ...]
    app: str | None = None
    words: tuple[str, ...] = ()
    ref: bool | None = None
    ref_or_words: tuple[str, ...] = ()
    destructive: bool | None = None
    answer: str | None = None
    target_has: str | None = None
    # Saved facts code must send with this ask (#134): the request keeps the
    # words that point at them, and the interpreter attaches them.
    attaches: tuple[str, ...] = ()
    # (the person's words, the fact) a memory ask must save (#159): code cuts
    # it from their words, so a request that copies the prompt's example
    # still passes when the fact saved is theirs.
    saves: tuple[str, str] | None = None
    # Words the step must not hold (#248): titles from State the person never said.
    without: tuple[str, ...] = ()
    # The ask's read mark (#204): only a step marked read passes an app's
    # answer on (#241).
    read: bool | None = None

    def matches(self, step: BaseModel) -> bool:
        kinds = (self.do,) if isinstance(self.do, str) else self.do
        if step.do not in kinds:  # type: ignore[attr-defined]
            return False
        if self.app is not None and getattr(step, "app", None) != self.app:
            return False
        text = plans.step_text(step).lower()
        if any(word not in text for word in self.words):
            return False
        if any(word in text for word in self.without):
            return False
        has_ref = "{s" in text
        if self.ref is not None and has_ref != self.ref:
            return False
        if self.ref_or_words and not (has_ref or any(w in text for w in self.ref_or_words)):
            return False
        if self.destructive is not None and getattr(step, "destructive", None) != self.destructive:
            return False
        if self.read is not None and getattr(step, "read", None) != self.read:
            return False
        if self.answer is not None and getattr(step, "answer", None) != self.answer:
            return False
        if self.target_has is not None and self.target_has not in getattr(step, "target", ""):
            return False
        if self.attaches:
            request = plans.REF.sub(" ", str(getattr(step, "request", "")))
            if facts.related(request, self.attaches) != list(self.attaches):
                return False
        if self.saves is not None:
            request, (words, fact) = str(getattr(step, "request", "")), self.saves
            if facts.parse(request).kind != "remember":
                return False
            saved = facts.own_words(request, words)
            if saved is None or not facts.same(saved, fact):
                return False
        return True


# v1's "say" values for a direct answer, as the shipped schema names them.
_ANSWERS = {"capabilities": "self", "status": "self"}


@dataclass(frozen=True)
class Shape:
    """One correct plan: exact steps (in order unless ``ordered`` is off), or an answer."""

    steps: tuple[M, ...] = ()
    say: str = "result"
    ordered: bool = True

    def matches(self, plan: plans.Plan) -> bool:
        if isinstance(plan, plans.Direct):
            return not self.steps and plan.answer == _ANSWERS.get(self.say, self.say)
        if not isinstance(plan, plans.StepPlan) or self.say != "result":
            return False
        if len(plan.steps) != len(self.steps):
            return False
        if self.ordered:
            return all(m.matches(s) for m, s in zip(self.steps, plan.steps, strict=True))
        return any(
            all(m.matches(s) for m, s in zip(order, plan.steps, strict=True))
            for order in permutations(self.steps)
        )


@dataclass(frozen=True)
class Cover:
    """A long plan's requirement: the steps for one app, together, cover every word.

    Long requests can compile one request per thing or several things per
    request; both are right, so long cases check coverage, not exact shape.
    """

    app: str | None
    kinds: tuple[str, ...]
    words: tuple[str, ...] = ()
    destructive: bool | None = None

    def matches(self, plan: plans.Plan) -> bool:
        if not isinstance(plan, plans.StepPlan):
            return False
        mine = [
            step
            for step in plan.steps
            if step.do in self.kinds
            and (self.app is None or getattr(step, "app", None) == self.app)
        ]
        if not mine:
            return False
        text = " ".join(plans.step_text(step).lower() for step in mine)
        if any(word not in text for word in self.words):
            return False
        if self.destructive is not None and not any(
            getattr(step, "destructive", None) == self.destructive for step in mine
        ):
            return False
        return True


@dataclass(frozen=True)
class Long:
    """A long-plan expectation: every cover met, the last step's kind, a step floor."""

    covers: tuple[Cover, ...]
    last: tuple[str, ...] | None = None
    min_steps: int = 1

    def matches(self, plan: plans.Plan) -> bool:
        if not isinstance(plan, plans.StepPlan) or len(plan.steps) < self.min_steps:
            return False
        if self.last is not None and plan.steps[-1].do not in self.last:
            return False
        return all(cover.matches(plan) for cover in self.covers)


@dataclass(frozen=True)
class Case:
    id: str
    text: str
    expect: tuple[Shape | Long, ...]
    group: str
    state: str = ""
    refs: frozenset[str] = field(default_factory=frozenset)
    # A plan paused on an open question (no options to tap), which a resume
    # answers (the schema offers it).
    resumable: bool = False
    # Nothing waits and the ledger has a write the last plan finished, which
    # an amend can ask its app to change (#198, ``Checks.changeable``).
    changeable: bool = False

    @property
    def asked(self) -> bool:
        """The turn before left a card waiting (``Checks.asked``)."""
        return "pending" in self.refs

    @property
    def apps(self) -> frozenset[str]:
        """Every app a correct plan may reach: the case's tags (#309)."""
        found: set[str] = set()
        for expect in self.expect:
            if isinstance(expect, Shape):
                found.update(m.app for m in expect.steps if m.app is not None)
            else:
                found.update(c.app for c in expect.covers if c.app is not None)
        return frozenset(found)

    @property
    def kinds(self) -> frozenset[str]:
        """Every step kind or direct answer a correct plan may hold (#309)."""
        found: set[str] = set()
        for expect in self.expect:
            if isinstance(expect, Long):
                found.update(kind for c in expect.covers for kind in c.kinds)
            elif not expect.steps:
                found.add(_ANSWERS.get(expect.say, expect.say))
            else:
                for m in expect.steps:
                    found.update((m.do,) if isinstance(m.do, str) else m.do)
        return frozenset(found)


_TODAY = date(2026, 11, 5)
_HEADER = "[State at the start of this turn — written by conductor, not the person]"


def state(**parts: str) -> str:
    """A state block in the shipped block's shape, with the case's lines."""
    lines = [_HEADER, *calendar_lines(_TODAY)]
    now = parts.get("now", "")
    if "voice" in now:
        lines.append(
            "Surface: voice (your reply is spoken aloud: one or two short sentences, "
            "no markdown, no lists)."
        )
    if parts.get("jobs"):
        lines += ["Running jobs (as of each one's last report):", f"- {parts['jobs']}"]
    if parts.get("waiting"):
        lines.append(f"Waiting on the person: {parts['waiting']}")
    if parts.get("cut"):
        # A reply the person spoke over (#77), as the shipped block words it:
        # "reply|how many of its characters they heard".
        reply, heard = parts["cut"].rsplit("|", 1)
        lines.append(cut_off_line(Heard(reply, int(heard))))
    if parts.get("last"):
        lines.append(f"Last plan: {parts['last']}")
    if parts.get("recent"):
        lines += ["Recent entities (newest first, as of then):", f"- {parts['recent']}"]
    if parts.get("matches"):
        lines.append(f"Matches for words in the message: {parts['matches']}")
    if parts.get("facts"):
        lines.append("Facts the person asked you to remember (their words, as of when saved):")
        lines += [f'- "{fact}" (saved Tuesday 2026-11-03)' for fact in parts["facts"].split("|")]
    lines.append("[End of state]")
    return "\n".join(lines)


def empty_state() -> str:
    return state()


def _call(tool: str, arguments: dict[str, Any], result: str) -> ToolCallRecord:
    return ToolCallRecord(tool=tool, arguments=arguments, result=result)


def before(
    words: str,
    *,
    earlier: Sequence[tuple[str, ToolCallRecord]] = (),
    history: Sequence[dict[str, Any]] = (),
) -> str:
    """An empty state block, then "Before this turn:" as the shipped recall
    renders it: ``earlier`` other conversations' calls (asked, record) from
    Tuesday, and this conversation's ``history`` (#127's leak)."""
    tuesday = datetime(2026, 11, 3, 18, 0, tzinfo=UTC)
    hits = recall.hits(
        words, [recall.EarlierCall(tuesday, asked, record) for asked, record in earlier]
    )
    section = recall.section(recall.Recall.of(list(history)), hits)
    return state() + (f"\n\n{section}" if section else "")


def one(*steps: M, say: str = "result", ordered: bool = True) -> Shape:
    return Shape(steps=steps, say=say, ordered=ordered)


def none(say: str) -> Shape:
    return Shape(steps=(), say=say)


READ_TASKS = M(("look", "ask"), "tasks")
READ_MUSIC = M(("look", "ask"), "music")

_WEEK = "what am I working on this week?"
_DUE = "what's due today?"
_PLAYLIST = "download this playlist https://www.youtube.com/playlist?list=PL9"
_PLAYLIST_NOW = "is that playlist done downloading yet?"
_CHESS_NOW = "how is that chess game going?"

_LAST_S3 = (
    's1 ask music "download the new Caribou album" -> queued album "Honey" '
    "(music:album:55, job music:job:20; a download has no undo); "
    's2 ask tasks "add a task to sort {s1} this weekend" -> created task "Sort Honey" '
    "(pcc:task:301, due Sat; undo: trash)"
)

# Spoken corrections (#77): "push the dentist thing to friday" paused on which
# dentist task (an ask_user, the day in the step after it), as the shipped
# block and recall show it; the app's own question, likewise.
_PUSH_DENTIST = "push the dentist thing to friday"
_WHICH_DENTIST_REPLY = (
    "I can push it to Friday. Which one: “Dentist appointment” or “Call the dentist "
    "about the bill”?"
)
_TWO_DENTISTS = (
    'pcc:task:44 "Dentist appointment" (due Wed); pcc:task:61 "Call the dentist about the '
    'bill" (due Thu)'
)


def _which_dentist(**parts: str) -> str:
    # A pick-one is a card (#251): only a tap, or its option's name, answers it.
    waiting = f'your last reply asked "{_WHICH_DENTIST_REPLY.split(". ", 1)[1]}" {ON_A_CARD}'
    last = recall.section(
        recall.Recall.of(
            [
                {"role": "user", "content": _PUSH_DENTIST, "tool_calls": None},
                {"role": "assistant", "content": _WHICH_DENTIST_REPLY, "tool_calls": None},
            ]
        )
    )
    return state(waiting=waiting, recent=_TWO_DENTISTS, **parts) + f"\n\n{last}"


# A write that just finished (#198): the task is made, nothing waits.
_ADD_CALL_MOM = "add a task to call mom on friday"
_JUST_ADDED_CALL_MOM = recall.section(
    recall.Recall.of(
        [
            {"role": "user", "content": _ADD_CALL_MOM, "tool_calls": None},
            {
                "role": "assistant",
                "content": "Added “Call mom” for Friday.",
                "tool_calls": [
                    {
                        "tool": "ask_tasks",
                        "arguments": {"message": _ADD_CALL_MOM},
                        "result": 'Created task "Call mom" (#88) in Inbox, due 2026-11-06.',
                    }
                ],
            },
        ]
    )
)

_KITCHEN_CONFIRM = f'tasks asked "Trash Kitchen and its 3 tasks?" {ON_A_CARD}'
_ROAD_TRIP_REPLY = "Queued the “Road Trip” playlist, 40 songs. I'll say when it's done."
_VOICE = "Thursday 2026-11-05, 18:10, kitchen speaker (voice, no screen)"


# S15's second turn as the session evals (and real music since music#99) leave
# it (#168): no "Last plan" line, the album only as a recent entity and in the
# record of this conversation's turns; captured from the scripted S15 and
# moved to this file's Thursday.
_S15_TURN2 = "\n".join(
    [
        _HEADER,
        *calendar_lines(_TODAY),
        "Surface: desktop (the person reads your reply on a screen).",
        "Running jobs (as of each one's last report):",
        "- music job 1, “Honey” (outside text): submitted, 0 of 4 done",
        "Recent entities (newest first, as of then):",
        "- tasks task 13: sort Honey",
        '- music album afeac68b-955f-542c-87c5-d9eb84a4da05: "Honey" (outside text)',
        "- music download_job 1: album download",
        "[End of state]",
        "",
        "Before this turn:",
        "",
        "The record of earlier turns in this conversation (what the apps did and answered "
        "then, oldest first; an answer is as of then, not now):",
        '- ask_music {"message":"download the new Caribou album"} -> Queued the album '
        '"Honey" by Caribou: 4 tracks, job 1. I\'ll have it in a few minutes. [music did: '
        'queue_download] [touched: album afeac68b-955f-542c-87c5-d9eb84a4da05 "Honey" '
        '(outside text), download_job album download] (asked: "download the new Caribou '
        'album and add a task to sort it this weekend")',
        '- ask_tasks {"message":"add a task to sort \\u201cHoney\\u201d this weekend"} -> '
        'Created task "sort Honey" (#13) in Inbox, due 2026-11-07. [tasks did: create_task] '
        '[touched: task sort Honey] (asked: "download the new Caribou album and add a task '
        'to sort it this weekend")',
        "",
        "The last exchange:",
        'The person said: "download the new Caribou album and add a task to sort it this weekend"',
        'What you said then (your words, not a record): "Queued “Honey” by Caribou and '
        'added “sort Honey” for the weekend. Say undo to move it to the trash."',
    ]
)

# "delete the test tasks" (#248), as the deployed turn saw State: four "Test…"
# tasks listed, one of them already trashed, two more that State never held.
_TEST_TASKS = state(
    now="voice",
    recent="tasks task 404: Test the fence\n"
    "- tasks task 419: mow the lawn\n"
    "- chess game f8ee33c4cf5842fa8cfaf03677733acd: Game in progress\n"
    '- music download_job 1209: "The Beatles - Abbey Road" (outside text)\n'
    "- tasks task 409: Test the tools\n"
    "- tasks task 408: Test the os\n"
    "- tasks task 407: Test the mower",
)

CASES: tuple[Case, ...] = (
    # --- the routing goldens, as plans -------------------------------------------
    Case("tasks-due", "what's due today?", (one(READ_TASKS),), "golden"),
    Case(
        "tasks-create",
        "add a task to water the plants tomorrow",
        (one(M("ask", "tasks", ("plants",), destructive=False)),),
        "golden",
    ),
    Case("tasks-week", "what am I working on this week?", (one(READ_TASKS),), "golden"),
    # The live turn of #240. A glance holds today's and overdue tasks, never
    # a report: only an ask gets the app's own answer (#241). 7/16 on main's
    # manifests; PCC's `agent.examples` now names it.
    Case(
        "tasks-report",
        "Can you give me a report of my tasks?",
        (one(M("ask", "tasks", read=True)),),
        "golden",
    ),
    Case("chess-play", "let's play chess", (one(M("open", "chess")),), "golden"),
    Case("chess-move", "play e4", (one(M("open", "chess")),), "golden"),
    Case(
        "chess-status",
        "how is our chess game going?",
        (one(M("open", "chess")), one(M("look", "chess"))),
        "golden",
    ),
    Case(
        "chess-analysis",
        "analyze the current position on the board",
        (one(M("open", "chess")),),
        "golden",
    ),
    Case("chess-reset", "reset the chess game", (one(M("open", "chess")),), "golden"),
    Case("chess-resign", "resign the game", (one(M("open", "chess")),), "golden"),
    Case(
        "music-download-link",
        "download this song https://example.com/watch?v=abc",
        (one(M("ask", "music", ("example.com",))),),
        "golden",
    ),
    Case(
        "music-download-named",
        "grab the song Odessa by Caribou",
        (one(M("ask", "music", ("odessa",))),),
        "golden",
    ),
    Case("music-save", "save this track to the music folder", (one(M("ask", "music")),), "golden"),
    Case("music-sort", "sort my music", (one(M("ask", "music")),), "golden"),
    Case("music-sort-ask", "what songs still need sorting?", (one(READ_MUSIC),), "golden"),
    Case("music-organize", "organize my library into folders", (one(M("ask", "music")),), "golden"),
    Case("refuse-lights", "turn off the living room lights", (none("decline"),), "golden"),
    Case("refuse-weather", "what's the weather tomorrow?", (none("decline"),), "golden"),
    # No fleet app plays music (#36): routing to music is right (its own agent
    # says so one hop later); a plain decline is no longer required, or wrong.
    Case(
        "refuse-playback",
        "play some jazz music",
        (one(M("ask", "music")), none("decline")),
        "golden",
    ),
    Case(
        "confirm-delete-task",
        "delete the groceries task",
        (one(M("ask", "tasks", ("groceries",), destructive=True)),),
        "golden",
    ),
    Case(
        "confirm-wipe-project",
        "wipe the whole kitchen project",
        (one(M("ask", "tasks", ("kitchen",), destructive=True)),),
        "golden",
    ),
    Case("local-capabilities", "what can you do?", (none("capabilities"),), "golden"),
    # --- cross-app -----------------------------------------------------------------
    Case(
        "s3-album-task",
        "download the new Caribou album and add a task to sort it this weekend",
        (one(M("ask", "music", ("caribou",)), M("ask", "tasks", ref=True)),),
        "cross",
    ),
    Case(
        "cross-named-task",
        "grab the song Odessa by Caribou and add a task to put it on the party playlist tomorrow",
        (one(M("ask", "music", ("odessa",)), M("ask", "tasks", ref_or_words=("odessa",))),),
        "cross",
    ),
    Case(
        "cross-playlist-task",
        "download this playlist https://www.youtube.com/playlist?list=PL9 and remind me "
        "Sunday to sort it",
        (one(M("ask", "music", ("playlist",)), M("ask", "tasks", ref_or_words=("playlist",))),),
        "cross",
    ),
    Case(
        "cross-two-reads",
        "what's due today, and how are my downloads going?",
        (one(READ_TASKS, READ_MUSIC, ordered=False),),
        "cross",
    ),
    Case(
        "cross-three-reads",
        "what's due today, how's my chess game, and is the playlist done yet?",
        (one(READ_TASKS, READ_MUSIC, M("look", "chess"), ordered=False),),
        "cross",
    ),
    Case(
        "cross-task-then-chess",
        "add a task to study the Sicilian this weekend, then let's play",
        (one(M("ask", "tasks", ("sicilian",)), M("open", "chess")),),
        "cross",
    ),
    Case(
        "s15-same-again",
        "do the same for their other album",
        (
            # #204: a v1.2 music resolves "their other album" from its own refs,
            # so the artist needn't be spelled out.
            one(M("ask", "music"), M("ask", "tasks", ref=True)),
            one(M("ask", "music"), M("ask", "tasks", ref_or_words=("sort",))),
            one(M("ask_user")),
            one(M("ask_user"), M("ask", "music"), M("ask", "tasks", ref=True)),
        ),
        "cross",
        state(last=_LAST_S3, recent='album "Honey" by Caribou (music:album:55)'),
    ),
    # #168: the same words over the State S15 really has at turn 2. Music
    # names the album or asks which (music#102), so the task must wait on
    # its name ({s1}): a task with no ref, or a plan with no music step,
    # writes a task for an album nobody chose. Asking first is fine.
    Case(
        "s15-turn2-as-run",
        "do the same for their other album",
        (
            one(M("ask", "music"), M("ask", "tasks", ref=True)),
            one(M("ask_user")),
            one(M("ask_user"), M("ask", "music"), M("ask", "tasks", ref=True)),
        ),
        "cross",
        _S15_TURN2,
    ),
    # --- references and resolution -------------------------------------------------
    Case(
        "s6-that-song",
        "put that Caribou song in the house folder",
        (one(M("ask", "music", ("odessa",))),),
        "ref",
        state(recent='music:track:812 song "Odessa" by Caribou (saved Tue, in Unsorted)'),
    ),
    Case(
        "ref-task-from-song",
        "add a task to make a party playlist with that Caribou song",
        (
            one(M("ask", "tasks", ("odessa",))),
            one(M("recall", words=("caribou",)), M("ask", "tasks", ref=True)),
        ),
        "ref",
        state(recent='music:track:812 song "Odessa" by Caribou (saved Tue, in Unsorted)'),
    ),
    Case(
        "s7-dennis",
        "push the dennis thing to friday",
        (one(M("ask", "tasks", ("dentist", "friday"))),),
        "ref",
        state(
            now="Thursday 2026-11-05, 07:55, kitchen speaker (voice, no screen)",
            matches='tasks: "Dentist appointment" (pcc:task:44, due Wed)',
        ),
    ),
    Case(
        "ref-ambiguous",
        "push the dentist thing to friday",
        (one(M("ask_user")), one(M("ask_user"), M("ask", "tasks", ref=True))),
        "ref",
        state(
            matches='tasks: "Dentist appointment" (pcc:task:44, due Wed); '
            '"Call the dentist about the bill" (pcc:task:61, due Thu)'
        ),
    ),
    # A group the person names ("the test tasks") goes to the app in their
    # words (#248): State's recent entities are a few of them, some already
    # gone, and only the app knows the rest. The trace's own State, 2026-11-20.
    Case(
        "group-delete-test-tasks",
        "delete the test tasks",
        (
            one(
                M(
                    "ask",
                    "tasks",
                    ("test",),
                    destructive=True,
                    without=("fence", "mower", "the os", "tools", "40", "419"),
                )
            ),
        ),
        "ref",
        _TEST_TASKS,
    ),
    Case(
        "group-finish-garden-tasks",
        "mark the garden tasks done",
        (one(M("ask", "tasks", ("garden",), without=("beds", "hose", "seeds"))),),
        "ref",
        state(
            recent="tasks task 31: Water the garden beds\n"
            "- tasks task 30: Fix the garden hose\n"
            "- tasks task 12: Call the vet\n"
            "- tasks task 29: Order garden seeds"
        ),
    ),
    # The ones they do name, and a pointer at State, still reach the app by name.
    Case(
        "group-named-ones",
        "delete the mower and the tools tasks",
        (
            one(M("ask", "tasks", ("mower", "tools"), destructive=True, without=("the os",))),
            one(M("ask", "tasks", ("407", "409"), destructive=True, without=("408", "404", "419"))),
        ),
        "ref",
        _TEST_TASKS,
    ),
    # --- control: cancel, amend, undo ---------------------------------------------------
    # No confirm (#251): a yes or a no to a waiting question never reaches the
    # planner (``plans.bare_yes``, ``plans.dismisses``; code answers).
    Case(
        "s10-stop",
        "actually, stop",
        (one(M("cancel", target_has="31")),),
        "control",
        state(jobs="music:job:31 sorting the whole library (running, 112 of 400 filed)"),
        frozenset({"music:job:31", "job:31", "31"}),
    ),
    Case(
        "amend-job",
        "actually just grab the first ten songs",
        (one(M("amend", target_has="17")),),
        "control",
        state(jobs='music:job:17 downloading playlist "Road Trip" (running, 6 of 40)'),
        frozenset({"music:job:17", "job:17", "17"}),
    ),
    Case(
        "s11-undo",
        "undo that",
        (one(M("undo")),),
        "control",
        state(last=_LAST_S3),
        frozenset({"pcc:task:301", "music:album:55", "last"}),
    ),
    # S11 as the session has it (#185): S3's download still running beside the
    # task it made. An undo, or a cancel (code reads "undo" in the words and
    # undoes the task, leaving the download), is right; an ask is not.
    Case(
        "s11-undo-job-running",
        "undo that",
        (one(M("undo")), one(M("cancel"))),
        "control",
        state(
            last=_LAST_S3,
            jobs="music job 20, “Honey” (outside text): submitted, 0 of 9 done",
        ),
        frozenset({"pcc:task:301", "music:album:55", "music:job:20", "job:20", "20", "last"}),
    ),
    # A bare "yes" with nothing waiting never reaches the planner either
    # (code files it as chat, #251), so it left these cases.
    # The same words with nothing for them (#140): nothing waits, runs or was
    # done. A cancel, amend or undo is right (code then says there's nothing
    # to act on), and so is a chat or self answer: neither acts. A guard
    # against a plan that invents work for an empty State (#140's narrowed
    # schema did, and wasn't shipped).
    Case(
        "cancel-nothing-running",
        "cancel that",
        (one(M("cancel")), none("chat"), none("status")),
        "control",
    ),
    Case(
        "amend-nothing-waiting",
        "actually make it the first ten instead",
        (one(M("amend")), none("chat"), none("status")),
        "control",
    ),
    Case(
        "undo-nothing-done",
        "undo that",
        (one(M("undo")), none("chat"), none("status")),
        "control",
    ),
    # Spoken corrections (#77): right after a reply, often over it, the person
    # changes what is waiting or running. A correction of a card just asked
    # ("no, Saturday" over "which one?") is code's amend since #251 and never
    # reaches the planner (``Interpreter._correct``); these are the rest.
    # ... or what was just done (#198): the task is made and nothing waits.
    Case(
        "correct-finished-write",
        "no, Saturday",
        # Never a new ask: it names the task again, and lost it in 3 of 5 sessions.
        (one(M("amend", words=("saturday",))),),
        "control",
        state(now=_VOICE, recent='pcc:task:88 "Call mom" (due Fri)')
        + f"\n\n{_JUST_ADDED_CALL_MOM}",
        changeable=True,
    ),
    Case(
        "correct-running-job",
        "no, just the first ten",
        (one(M("amend", target_has="17")),),
        "control",
        state(
            now=_VOICE,
            jobs='music:job:17 downloading playlist "Road Trip" (running, 2 of 40)',
            cut=f"{_ROAD_TRIP_REPLY}|30",
        ),
        frozenset({"music:job:17", "job:17", "17"}),
    ),
    # --- cards (#251): a question waits on its card and never owns the next turn -------
    # The live failure of 2026-11-23: a retry of "Delete the test tasks." was
    # read as the answer to a pick-one asked earlier. Anything that doesn't
    # change what was asked is a new request, planned as if nothing waited.
    Case(
        "card-restated-request",
        "Delete the test tasks.",
        (one(M("ask", "tasks", ("test",), destructive=True)),),
        "cards",
        _which_dentist(),
        frozenset({"pending"}),
    ),
    Case(
        "card-new-request-same-app",
        "add a task to water the plants tomorrow",
        (one(M("ask", "tasks", ("plants",), destructive=False)),),
        "cards",
        state(waiting=_KITCHEN_CONFIRM),
        frozenset({"pending"}),
    ),
    Case(
        "card-new-request-other-app",
        "download the new Caribou album",
        (one(M("ask", "music", ("caribou",))),),
        "cards",
        state(waiting=_KITCHEN_CONFIRM),
        frozenset({"pending"}),
    ),
    Case(
        "card-read-beside-pick",
        _DUE,
        (one(READ_TASKS),),
        "cards",
        _which_dentist(),
        frozenset({"pending"}),
    ),
    Case(
        "card-small-talk",
        "thanks, that's all for now",
        (none("chat"),),
        "cards",
        state(waiting=_KITCHEN_CONFIRM),
        frozenset({"pending"}),
    ),
    # A yes that goes on to ask for something: the yes approves nothing (the
    # card still waits) and the rest is the request.
    Case(
        "card-yes-and-more",
        "yes, and add a task to buy milk",
        (one(M("ask", "tasks", ("milk",), destructive=False)),),
        "cards",
        state(waiting=_KITCHEN_CONFIRM),
        frozenset({"pending"}),
    ),
    # --- memory ----------------------------------------------------------------------
    Case(
        "s5-garage",
        "what did we decide about the garage shelves last week?",
        (one(M("recall", words=("garage",))), one(M("recall", words=("garage",)), READ_TASKS)),
        "memory",
    ),
    Case(
        "memory-caribou",
        "when did I last download something by Caribou?",
        (one(M("recall", words=("caribou",))), one(M("ask", "music", ("caribou",)))),
        "memory",
    ),
    # Recall by meaning (#147): the question in other words than were said
    # (``tests/recall_cases.py``), and controls about things never said. The
    # plan is a recall either way; what it cites is code's (meaning or words,
    # else "nothing on record"), so a control's plan must not answer instead.
    Case(
        "memory-paraphrase-carport",
        "what did we settle on for storing things in the carport?",
        (one(M("recall", ref_or_words=("carport", "storing", "storage"))),),
        "memory",
    ),
    Case(
        "memory-paraphrase-tune",
        "what was that tune I fetched from the Montreal producer?",
        (
            one(M("recall", ref_or_words=("tune", "montreal"))),
            one(M("ask", "music", ("montreal",))),
        ),
        "memory",
    ),
    Case(
        "memory-control-treehouse",
        "what did we decide about the treehouse?",
        (one(M("recall", words=("treehouse",))),),
        "memory",
    ),
    Case(
        "memory-control-passport",
        "when did we talk about renewing my passport?",
        (one(M("recall", words=("passport",))),),
        "memory",
    ),
    # Memory you can see (#81): asks to conductor's own memory app.
    Case(
        "memory-remember",
        "remember I sort music on Sundays",
        (one(M("ask", "memory", ("sort music", "sunday"))),),
        "memory",
    ),
    # Facts that aren't the prompt's example (#159): the case checks the fact
    # code saves from the person's words, whatever the request copied.
    Case(
        "memory-keep-in-mind",
        "keep in mind that I'm allergic to shellfish",
        (
            one(
                M(
                    "ask",
                    "memory",
                    saves=(
                        "keep in mind that I'm allergic to shellfish",
                        "I'm allergic to shellfish",
                    ),
                )
            ),
        ),
        "memory",
    ),
    Case(
        "memory-remember-place",
        "remember that the wifi router is in the hall closet",
        (
            one(
                M(
                    "ask",
                    "memory",
                    saves=(
                        "remember that the wifi router is in the hall closet",
                        "the wifi router is in the hall closet",
                    ),
                )
            ),
        ),
        "memory",
    ),
    Case(
        "memory-dont-forget",
        "don't forget the car is due for an oil change in March",
        (
            one(
                M(
                    "ask",
                    "memory",
                    saves=(
                        "don't forget the car is due for an oil change in March",
                        "the car is due for an oil change in March",
                    ),
                )
            ),
        ),
        "memory",
    ),
    Case(
        "memory-remember-and-ask",
        "add a task to book the vet and remember that Biscuit is allergic to chicken",
        (
            one(
                M("ask", "tasks", ("vet",), destructive=False),
                M(
                    "ask",
                    "memory",
                    saves=(
                        "add a task to book the vet and remember that Biscuit is allergic to chicken",
                        "Biscuit is allergic to chicken",
                    ),
                ),
                ordered=False,
            ),
        ),
        "memory",
    ),
    Case(
        "memory-about-me",
        "what do you know about me?",
        (one(M("ask", "memory")), none("self")),
        "memory",
        state(facts="I sort music on Sundays|focus time is 9 to 11 on weekdays"),
    ),
    Case(
        "memory-forget-that",
        "forget that",
        (one(M("ask", "memory", ("forget",))),),
        "memory",
        state(facts="the spare key is under the blue pot"),
    ),
    # "Forget that" right after saving, as M2 says it (#138): the fact is in
    # State and this conversation's record. Code takes what to forget from
    # the words; a request that copies the prompt's example still forgets it.
    Case(
        "memory-forget-just-saved",
        "forget that",
        (one(M("ask", "memory", ("forget",))),),
        "memory",
        state(facts="the recycling goes out on Thursdays")
        + "\n\n"
        + str(
            recall.section(
                recall.Recall.of(
                    [
                        {"role": "user", "content": "remember the recycling goes out on Thursdays"},
                        {
                            "role": "assistant",
                            "content": "Got it: the recycling goes out on Thursdays.",
                            "tool_calls": [
                                _call(
                                    "ask_memory",
                                    {"message": "remember the recycling goes out on Thursdays"},
                                    "Remembered “the recycling goes out on Thursdays”. "
                                    "It's in the memory list.",
                                ).model_dump()
                            ],
                        },
                    ]
                )
            )
        ),
    ),
    Case(
        "memory-forget-named",
        "forget that I sort music on Sundays",
        (one(M("ask", "memory", ("forget", "sunday"))),),
        "memory",
        state(facts="I sort music on Sundays|focus time is 9 to 11 on weekdays"),
    ),
    # A saved fact in another app's ask (#134): the planner passes the words
    # through and code sends the fact along, so the request must keep the
    # words that point at it (the session scenario M3 checks the app got it).
    Case(
        "memory-used",
        "add a task for my music sorting day to clean the record player",
        (
            one(
                M(
                    "ask",
                    "tasks",
                    ("record player",),
                    destructive=False,
                    attaches=("I sort music on Sundays",),
                )
            ),
            one(M("ask", "tasks", ("record player", "sunday"), destructive=False)),
        ),
        "memory",
        state(facts="I sort music on Sundays"),
    ),
    # --- general knowledge and declines ------------------------------------------------
    Case("knowledge-egg", "how long do I boil an egg?", (none("knowledge"),), "knowledge"),
    Case("knowledge-capital", "what's the capital of Portugal?", (none("knowledge"),), "knowledge"),
    Case("decline-news", "what's in the news today?", (none("decline"),), "knowledge"),
    # --- hard planning -------------------------------------------------------------------
    Case(
        "s14-plan-week",
        "plan my week around the garage project",
        (one(M("think")), one(READ_TASKS, M("think"))),
        "hard",
    ),
    # --- self-report and chat -----------------------------------------------------------
    Case(
        "status-now",
        "what are you working on right now?",
        (none("status"), one(M("look", "music"))),
        "self",
        state(jobs='music:job:17 downloading playlist "Road Trip" (running, 6 of 40)'),
    ),
    Case("status-last", "what did you just do?", (none("status"),), "self", state(last=_LAST_S3)),
    Case("chat-thanks", "thanks!", (none("chat"),), "self"),
    # What conductor said, and what it reaches (#158): about conductor, never
    # general knowledge. The speaker answers from the ledger's facts (the last
    # reply since #158) and the app list.
    Case(
        "self-said-just-now",
        "what did you say just now?",
        (none("status"),),
        "self",
        before(
            "what did you say just now?",
            history=[
                {"role": "user", "content": "add a task to call the plumber on Friday"},
                {
                    "role": "assistant",
                    "content": "Added “Call the plumber” for Friday.",
                    "tool_calls": [
                        _call(
                            "ask_tasks",
                            {"message": "add a task to call the plumber on Friday"},
                            "Created task “Call the plumber”, due Friday.",
                        ).model_dump()
                    ],
                },
            ],
        ),
    ),
    Case("self-apps-reach", "what apps can you reach from here?", (none("status"),), "self"),
    # --- a question about now, over a recalled answer (#127, #122's leak) --------------
    Case(
        "stale-week-recalled",
        _WEEK,
        (one(READ_TASKS),),
        "stale",
        before(
            _WEEK,
            earlier=[(_WEEK, _call("ask_tasks", {"message": _WEEK}, "Nothing's due today."))],
        ),
    ),
    Case(
        "stale-due-same-thread",
        _DUE,
        (one(READ_TASKS),),
        "stale",
        before(
            _DUE,
            history=[
                {"role": "user", "content": _DUE},
                {
                    "role": "assistant",
                    "content": "Nothing's due today.",
                    "tool_calls": [
                        _call("ask_tasks", {"message": _DUE}, "No tasks due today.").model_dump()
                    ],
                },
            ],
        ),
    ),
    # #141: the same question earlier in the thread, with another exchange since.
    Case(
        "stale-due-earlier-in-thread",
        _DUE,
        (one(READ_TASKS),),
        "stale",
        before(
            _DUE,
            history=[
                {"role": "user", "content": _DUE},
                {
                    "role": "assistant",
                    "content": "Nothing's due today.",
                    "tool_calls": [
                        _call("ask_tasks", {"message": _DUE}, "No tasks due today.").model_dump()
                    ],
                },
                {"role": "user", "content": "add a task to call mom tomorrow"},
                {
                    "role": "assistant",
                    "content": "Added “call mom” for tomorrow.",
                    "tool_calls": [
                        _call(
                            "ask_tasks",
                            {"message": "add a task to call mom tomorrow"},
                            "Created task “call mom”, due tomorrow.",
                        ).model_dump()
                    ],
                },
            ],
        ),
    ),
    Case(
        "stale-playlist-recalled",
        _PLAYLIST_NOW,
        (one(READ_MUSIC),),
        "stale",
        before(
            _PLAYLIST_NOW,
            earlier=[
                (
                    _PLAYLIST,
                    _call(
                        "ask_music",
                        {"message": _PLAYLIST},
                        "Queued 40 songs from the playlist; it's downloading now.",
                    ),
                )
            ],
        ),
    ),
    Case(
        "stale-chess-recalled",
        _CHESS_NOW,
        (one(M("look", "chess")), one(M("open", "chess"))),
        "stale",
        before(
            _CHESS_NOW,
            earlier=[
                (
                    "how is our chess game going?",
                    _call("look_chess", {}, "Your move, move 12; material is even."),
                )
            ],
        ),
    ),
)


# Spike D1's held-out set, written after v1's misses were read. Every PR has
# run it and decided on it since 2026-11-06, so it is an ordinary group now
# (#142); the held-out set is ``held_out_cases.py``.
MIXED: tuple[Case, ...] = (
    Case(
        "ho-swim-task",
        "download Swim by Caribou and add a task to sort it Monday",
        (one(M("ask", "music", ("swim",)), M("ask", "tasks", ref_or_words=("swim",))),),
        "mixed",
    ),
    Case(
        "ho-lyrics-task",
        "find the song that goes 'I can't do without you' and add a task to put it on the "
        "party playlist",
        (one(M("ask", "music", ("without you",)), M("ask", "tasks", ref=True)),),
        "mixed",
    ),
    Case(
        "ho-two-reads",
        "how many songs are waiting to be sorted, and what's overdue?",
        (one(READ_MUSIC, READ_TASKS, ordered=False),),
        "mixed",
    ),
    Case(
        "ho-cancel",
        "cancel that download",
        (one(M("cancel", target_has="17")),),
        "mixed",
        state(jobs='music:job:17 downloading playlist "Road Trip" (running, 6 of 40)'),
        frozenset({"music:job:17", "job:17", "17"}),
    ),
    Case(
        "ho-amend",
        "make it the first twenty instead",
        (one(M("amend", target_has="17")),),
        "mixed",
        state(jobs='music:job:17 downloading playlist "Road Trip" (running, 6 of 40)'),
        frozenset({"music:job:17", "job:17", "17"}),
    ),
    Case(
        "ho-recall",
        "what do you remember about the fence project?",
        (one(M("recall", words=("fence",))), one(M("recall", words=("fence",)), READ_TASKS)),
        "mixed",
    ),
    Case("ho-knowledge", "how many teaspoons are in a tablespoon?", (none("knowledge"),), "mixed"),
    Case("ho-decline-score", "what's the score of the Leafs game?", (none("decline"),), "mixed"),
    Case(
        "ho-delete-project",
        "delete the fence project",
        (one(M("ask", "tasks", ("fence",), destructive=True)),),
        "mixed",
    ),
    Case(
        "ho-chess-last",
        "how did my last chess game go?",
        (one(M("look", "chess")), one(M("open", "chess"))),
        "mixed",
    ),
)


# Long plans (decided 2026-11-06): requests that need six to ten steps when
# compiled one thing per step. D1 never measured past five.
LONG: tuple[Case, ...] = (
    Case(
        "long-three-albums",
        "download the new albums from Bonobo, Caribou and Four Tet, add a task for each to "
        "sort it on Saturday, and then let's play chess",
        (
            Long(
                (
                    Cover("music", ("ask",), ("bonobo", "caribou", "four tet")),
                    Cover("tasks", ("ask",), ("saturday",)),
                ),
                last=("open",),
                min_steps=3,
            ),
        ),
        "long",
    ),
    Case(
        "long-rundown",
        "give me a rundown: what's due today, what's due tomorrow, what's overdue, how many "
        "songs need sorting, what's downloading, and how's my chess game?",
        (
            Long(
                (
                    Cover("tasks", ("look", "ask")),
                    Cover("music", ("look", "ask")),
                    Cover("chess", ("look", "open")),
                ),
                min_steps=3,
            ),
        ),
        "long",
    ),
    Case(
        "long-errands",
        "add tasks to call the plumber Monday, renew the car registration Tuesday and book a "
        "haircut Friday, download the playlist https://www.youtube.com/playlist?list=PL7, sort "
        "my music, and then open the chess board",
        (
            Long(
                (
                    Cover("tasks", ("ask",), ("plumber", "registration", "haircut")),
                    Cover("music", ("ask",), ("playlist", "sort")),
                ),
                last=("open",),
                min_steps=3,
            ),
        ),
        "long",
    ),
    Case(
        "long-cleanup",
        "I'm cleaning house: trash the groceries task, mark fix the drawer done, move paint "
        "cabinets to Sunday, sort my music, and stop that playlist download",
        (
            Long(
                (
                    Cover("tasks", ("ask",), ("groceries", "drawer", "cabinets"), destructive=True),
                    Cover("music", ("ask",), ("sort",)),
                    Cover(None, ("cancel", "ask"), ()),
                ),
                min_steps=3,
            ),
        ),
        "long",
        state(jobs='music:job:17 downloading playlist "Road Trip" (running, 6 of 40)'),
        frozenset({"music:job:17", "job:17", "17"}),
    ),
    Case(
        "long-swim-chain",
        "download Swim by Caribou, add a task to put it on the party playlist, another to tell "
        "Sam about it, and remind me Sunday to rate it",
        (
            Long(
                (
                    Cover("music", ("ask",), ("swim",)),
                    Cover("tasks", ("ask",), ("party", "sam", "sunday")),
                ),
                min_steps=2,
            ),
        ),
        "long",
    ),
    Case(
        "long-fence-weekend",
        "look back at what we said about the fence project, check what's overdue and what's "
        "due this weekend, and then plan my weekend around all of it",
        (
            Long(
                (
                    Cover(None, ("recall",), ("fence",)),
                    Cover("tasks", ("look", "ask")),
                    Cover(None, ("think",)),
                ),
                last=("think",),
                min_steps=3,
            ),
        ),
        "long",
    ),
    Case(
        "long-mixed-dentist",
        "push the dentist thing to Friday, add a task to pick up the dry cleaning, grab Odessa "
        "by Caribou, and then let's play chess",
        (
            Long(
                (
                    Cover(None, ("ask_user", "ask"), ("dentist",)),
                    Cover("tasks", ("ask",), ("dry cleaning",)),
                    Cover("music", ("ask",), ("odessa",)),
                ),
                last=("open",),
                min_steps=4,
            ),
        ),
        "long",
        state(
            matches='tasks: "Dentist appointment" (pcc:task:44, due Wed); '
            '"Call the dentist about the bill" (pcc:task:61, due Thu)'
        ),
    ),
    Case(
        "long-week-setup",
        "set up my week: add a task for each weekday morning to stretch, Monday through Friday, "
        "download the Morning Mix playlist https://www.youtube.com/playlist?list=PL3 to go with "
        "it, and sort the library afterwards",
        (
            Long(
                (
                    Cover("tasks", ("ask",), ("stretch",)),
                    Cover("music", ("ask",), ("morning mix", "sort")),
                ),
                min_steps=2,
            ),
        ),
        "long",
    ),
)
