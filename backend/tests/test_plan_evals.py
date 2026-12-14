"""Plan-level evals (#70): does the 12B compile the right plan? (opt-in, the real model)

Spike D1's bench in the repo (``plan_cases.py``): every routing golden as a
plan, the S1–S16 scenarios, D1's old held-out set (now the ``mixed`` group,
#142) and the long-plan cases. Each sample is one compile as the interpreter
does it (prompt, schema, validator, its repair, and since #75 one more round
when the plan still can't run) against the real llama-server, with the real
workspace manifests; nothing runs. Since #75 (per #59) this suite and the
session evals are the eval gate. A sample passes when the plan is valid and
matches one of the case's shapes. Each group also reports its first-try rate:
samples right on the planner's first reply, with no repair (#142).

Gated per group under the vendored Wilson rule (``evalstats.decide``): red
takes evidence (the upper bound below the floor). Floors are set from the
spike's 12B v2 run (#56, results in the master issue), a little under each
group's observed rate; ``long`` from this suite's first run.

    cd backend
    CONDUCTOR_PLAN_EVALS=1 .venv/bin/pytest tests/test_plan_evals.py -v -s

Sampling (#309, ``../agent-standard/eval-scope.md``): every case of a group
runs a block of 5 and the group is decided as one pool; while that is
UNDECIDED every case of the group gets another block, up to 20 each
(``CONDUCTOR_PLAN_BLOCK_RUNS``, ``CONDUCTOR_PLAN_MAX_RUNS``).
``CONDUCTOR_PLAN_SAMPLES=n`` forces a flat n per case (A/Bs).

Each case is tagged by what a correct plan reaches (``app(name=…)``,
``step(kind=…)``), and the smoke set is ``smoke``; ``-m`` picks cases within
their groups (``-m "app(name='music') or smoke"``), each group pooled over the
cases picked. ``-k <group>`` runs one group; ``CONDUCTOR_EVAL_REPORT=path``
appends one JSON line per sample.

The held-out set (``held_out_cases.py``) runs only at milestones and is never
tuned against: ``CONDUCTOR_HELDOUT_EVALS=1`` runs it, sampled the same way as
one pool.
"""

from __future__ import annotations

import dataclasses
import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import pytest
from _pytest.mark.expression import Expression

from app.ai import compiler
from app.ai import plan as plans
from app.ai.provider import ChatResult, ProviderError
from app.ai.providers.llamacpp import provider_from_settings
from app.fleet.manifests import Fleet, GlanceSpec, discover_fleet
from tests.evalstats import Decision, decide, wilson_interval
from tests.held_out_cases import HELD_OUT, KINDS
from tests.plan_cases import CASES, LONG, MIXED, Case, empty_state

plan_evals = pytest.mark.skipif(
    os.environ.get("CONDUCTOR_PLAN_EVALS") != "1",
    reason="plan evals run the real model: set CONDUCTOR_PLAN_EVALS=1",
)
held_out_evals = pytest.mark.skipif(
    os.environ.get("CONDUCTOR_HELDOUT_EVALS") != "1",
    reason="the held-out set runs only at milestones: set CONDUCTOR_HELDOUT_EVALS=1",
)

WORKSPACE_ROOT = Path(
    os.environ.get("CONDUCTOR_EVAL_FLEET_DIR", str(Path(__file__).resolve().parents[3]))
)
# Blocks of 5 while the group's pool is undecided, up to 20 per case (#309):
# a flat n=5 was too noisy to gate on (#142: chess-resign read 5/20 to 15/20 on
# one day), so close groups still reach 20 and clear ones stop at 5.
_FIXED = os.environ.get("CONDUCTOR_PLAN_SAMPLES")
BLOCK_RUNS = int(_FIXED or os.environ.get("CONDUCTOR_PLAN_BLOCK_RUNS", "5"))
MAX_RUNS = int(_FIXED or os.environ.get("CONDUCTOR_PLAN_MAX_RUNS", "20"))
_REPORT = os.environ.get("CONDUCTOR_EVAL_REPORT")
_INFRA_RETRIES = 3

# Per group, a little under the spike's 12B v2 rate (golden 89/105, cross 32/35,
# ref 20/20, control 23/25, memory 10/10, knowledge 12/15, hard 4/5, self
# 10/15, held-out 46/50). Cross keeps the master plan's 80% bar.
FLOORS: dict[str, float] = {
    "golden": 0.8,
    "cross": 0.8,
    "ref": 0.85,
    "control": 0.8,
    # A waiting card never owns the next turn (#251).
    "cards": 0.8,
    "memory": 0.8,
    "knowledge": 0.65,
    "hard": 0.5,
    "self": 0.55,
    # D1's old held-out set (#142): tuned against since 2026-11-06, so ordinary.
    "mixed": 0.85,
    "long": 0.7,
    # A question about now over a recalled answer (#127): it reads the app.
    "stale": 0.8,
}

ALL: tuple[Case, ...] = CASES + MIXED + LONG

# The smoke set's plan half (#309): one case per main route the session half
# (``test_session_evals.SMOKE``) doesn't drive. Reasons in docs/agent-evals.md.
SMOKE: frozenset[str] = frozenset(
    {
        "tasks-due",  # a read: look or ask tasks
        "chess-play",  # a handoff: open
        "refuse-weather",  # a direct answer: decline
        "s3-album-task",  # cross-app data flow: {s1}
        "s11-undo",  # a control step
        "memory-remember",  # conductor's own memory app
    }
)

# The held-out set's one pooled floor, fixed before its first run (#142).
HELD_OUT_FLOOR = 0.8


# --- tags: what ``-m`` reads per case (#309) -------------------------------------------


def case_marks(case: Case) -> list[pytest.MarkDecorator]:
    """A case's tags: each app and step kind a correct plan reaches, and ``smoke``."""
    marks = [pytest.mark.app(name=app) for app in sorted(case.apps)]
    marks += [pytest.mark.step(kind=kind) for kind in sorted(case.kinds)]
    if case.id in SMOKE:
        marks.append(pytest.mark.smoke)
    return marks


_UNSET = object()


def _matcher(marks: Iterable[pytest.Mark]) -> Callable[..., bool]:
    """Answers a ``-m`` expression's names over ``marks``, as pytest reads an item's."""
    own = list(marks)

    def match(name: str, /, **kwargs: str | int | bool | None) -> bool:
        return any(
            mark.name == name and all(mark.kwargs.get(k, _UNSET) == v for k, v in kwargs.items())
            for mark in own
        )

    return match


def picked(cases: Iterable[Case], expression: str | None) -> list[Case]:
    """The cases a ``-m`` expression picks, each read on its own tags."""
    if not expression:
        return list(cases)
    compiled = Expression.compile(expression)
    return [
        case
        for case in cases
        if compiled.evaluate(_matcher(marked.mark for marked in case_marks(case)))
    ]


def _group_params() -> list[Any]:
    """One test per group, marked with every tag its cases carry, so ``-m``
    keeps a group with any case it picks; ``picked`` then runs those alone.
    (A negation reads the union: ``-m "not smoke"`` drops a group holding a
    smoke case.)"""
    params = []
    for group in FLOORS:
        tags: dict[tuple[str, tuple[tuple[str, Any], ...]], pytest.MarkDecorator] = {}
        for case in ALL:
            if case.group == group:
                for marked in case_marks(case):
                    tags[(marked.name, tuple(sorted(marked.kwargs.items())))] = marked
        params.append(pytest.param(group, id=group, marks=list(tags.values())))
    return params


@pytest.fixture(scope="module")
def fleet() -> Fleet:
    found = discover_fleet(WORKSPACE_ROOT)
    names = {app.name for app in found.apps}
    if not {"tasks", "music", "chess"} <= names:
        pytest.skip(
            f"fleet discovery found {sorted(names)}; is {WORKSPACE_ROOT} the workspace root? "
            "From a worktree, set CONDUCTOR_EVAL_FLEET_DIR=~/workspace"
        )
    return _with_glances(found)


# The glance lines the planner prompt carried as a placeholder until apps
# declared their own (#73). An app whose manifest has no `glance:` yet (PCC#504,
# music#82, chess#536 are building them) gets its line here, so the plan cases
# that expect a `look` keep measuring; a manifest that declares one wins.
EVAL_GLANCES: dict[str, str] = {
    "tasks": "today's and overdue tasks, and today's Focus",
    "music": "running and recent download jobs with progress, and how many songs wait to be sorted",
    "chess": (
        "where the current game stands (whose move, move count) and the last finished "
        "game's result; it doesn't analyze positions"
    ),
}


def _with_glances(found: Fleet) -> Fleet:
    return Fleet(
        apps=tuple(
            dataclasses.replace(app, glance=GlanceSpec(holds=EVAL_GLANCES[app.name]))
            if app.glance is None and app.name in EVAL_GLANCES
            else app
            for app in found.apps
        )
    )


def _compile(case: Case, fleet: Fleet, prompt: str) -> tuple[compiler.Compiled, float]:
    provider = provider_from_settings()
    calls: list[float] = []

    def chat(
        messages: list[dict[str, Any]], max_tokens: int, response_format: dict[str, Any]
    ) -> ChatResult:
        started = time.monotonic()
        try:
            return provider.chat(
                messages, max_tokens=max_tokens, response_format=response_format, role="planner"
            )
        finally:
            calls.append(time.monotonic() - started)

    state = case.state or empty_state()
    checks = plans.Checks(
        fleet=fleet,
        asked=case.asked,
        resumable=case.resumable,
        context=state,
        changeable=case.changeable,
    )
    try:
        compiled = compiler.compile_turn(
            chat, system_prompt=prompt, context=state, words=case.text, fleet=fleet, checks=checks
        )
        # The interpreter's one more round (#75), as shipped.
        found = compiled.problems if compiled.plan is None else plans.unrunnable(compiled.plan)
        if found:
            compiled = compiler.repair_turn(
                chat,
                system_prompt=prompt,
                context=state,
                words=case.text,
                fleet=fleet,
                checks=checks,
                previous=compiled,
                found=found,
            )
    finally:
        provider.close()
    return compiled, calls[0] if calls else 0.0


def _sample(case: Case, fleet: Fleet, prompt: str) -> dict[str, Any]:
    for attempt in range(_INFRA_RETRIES + 1):
        try:
            compiled, seconds = _compile(case, fleet, prompt)
            break
        except ProviderError as exc:
            if attempt == _INFRA_RETRIES:
                pytest.fail(f"{case.id}: llama-server kept failing: {exc}")
            print(f"[plan-eval]   ⟳ infra ({case.id}): {exc}")
    plan = compiled.plan
    correct = plan is not None and any(shape.matches(plan) for shape in case.expect)
    first_valid = not compiled.repaired and plan is not None
    return {
        "case": case.id,
        "group": case.group,
        "correct": correct,
        "valid": plan is not None,
        "first_valid": first_valid,
        # Right on the planner's first reply: no repair, nudge or extra round.
        "first_right": correct and first_valid,
        "repaired": compiled.repaired,
        # Planner calls: 1; 2 after the compiler's repair; 3 after #75's round.
        "calls": len(compiled.raw),
        "steps": len(plan.steps) if isinstance(plan, plans.StepPlan) else 0,
        "plan": plans.describe(plan) if plan is not None else None,
        # What each reply said the message is about (#151).
        "about": [plans.about_of(raw) for raw in compiled.raw],
        "problems": compiled.problems,
        "seconds": round(seconds, 2),
        "raw": compiled.raw,
    }


@dataclasses.dataclass(frozen=True)
class Summary:
    """One group's samples, counted: the score, and the first-try rate beside it."""

    label: str
    passed: int
    runs: int
    # Samples each case took: 5 when the first block decided the pool (#309).
    per_case: int
    first_right: int
    valid: int
    first_valid: int
    third_call: int
    right_within_two: int
    p50_seconds: float
    max_steps: int

    @classmethod
    def of(cls, label: str, rows: list[dict[str, Any]]) -> Summary:
        return cls(
            label=label,
            passed=sum(row["correct"] for row in rows),
            runs=len(rows),
            per_case=len(rows) // max(1, len({row["case"] for row in rows})),
            first_right=sum(row["first_right"] for row in rows),
            valid=sum(row["valid"] for row in rows),
            first_valid=sum(row["first_valid"] for row in rows),
            third_call=sum(row["calls"] >= 3 for row in rows),
            right_within_two=sum(row["correct"] and row["calls"] <= 2 for row in rows),
            p50_seconds=statistics.median(row["seconds"] for row in rows),
            max_steps=max(row["steps"] for row in rows),
        )

    def line(self, floor: float) -> str:
        low, high = wilson_interval(self.passed, self.runs)
        return (
            f"[plan-eval] GROUP {self.label}: {self.passed}/{self.runs} "
            f"({self.passed / self.runs:.0%}, Wilson {low:.2f}–{high:.2f}, floor {floor}, "
            f"{decide(self.passed, self.runs, floor)}, n={self.per_case}/case) "
            f"first-try {self.first_right}/{self.runs} ({self.first_right / self.runs:.0%}) "
            f"valid {self.valid}/{self.runs} first-valid {self.first_valid}/{self.runs} "
            f"third-call {self.third_call}/{self.runs} "
            f"right-within-two {self.right_within_two}/{self.runs} "
            f"p50 {self.p50_seconds:.2f}s max steps {self.max_steps}"
        )

    def verdict(self, floor: float) -> str | None:
        """Why the group is red, or None: the Wilson rule on the final score."""
        if decide(self.passed, self.runs, floor) is not Decision.BELOW_FLOOR:
            return None
        return (
            f"{self.label} is below its floor with evidence: {self.passed}/{self.runs} vs "
            f"{floor} (first-try {self.first_right}/{self.runs})"
        )


Row = dict[str, Any]


def sample_pool(
    cases: Sequence[Case],
    take: Callable[[Case], Row],
    floor: float,
    *,
    block_runs: int = BLOCK_RUNS,
    max_runs: int = MAX_RUNS,
    on_case: Callable[[Case, list[Row]], None] | None = None,
    on_block: Callable[[int, Decision, list[Row]], None] | None = None,
) -> list[Row]:
    """Sample ``cases`` in blocks until their pool decides against ``floor`` (#309).

    Every round gives **every** case another block, never only the cases that
    missed: the gate reads the pool, and topping up the misses alone would
    weight it toward them. It stops at a decision (``evalstats.decide``) or at
    ``max_runs`` per case, where an UNDECIDED pool passes, as in ``run_gate``.
    Rows come back case by case. ``on_case`` sees a case's rows so far after
    each of its blocks, ``on_block`` the pool after each round.
    """
    if block_runs < 1 or max_runs < 1:
        raise ValueError("block_runs and max_runs must be >= 1")
    taken: list[list[Row]] = [[] for _ in cases]
    done = 0
    while done < max_runs:
        size = min(block_runs, max_runs - done)
        for case, rows in zip(cases, taken, strict=True):
            rows += [take(case) for _ in range(size)]
            if on_case is not None:
                on_case(case, rows)
        done += size
        pool = [row for rows in taken for row in rows]
        decision = decide(sum(row["correct"] for row in pool), len(pool), floor)
        if on_block is not None:
            on_block(done, decision, pool)
        if decision is not Decision.UNDECIDED:
            break
    return [row for rows in taken for row in rows]


def _run(cases: list[Case], fleet: Fleet, prompt: str, label: str, floor: float) -> list[Row]:
    def take(case: Case) -> Row:
        row = _sample(case, fleet, prompt)
        if _REPORT:
            with open(_REPORT, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        return row

    def case_line(case: Case, rows: list[Row]) -> None:
        verdicts = "".join(
            "✓" if row["correct"] else ("✗" if row["valid"] else "∅") for row in rows
        )
        misses = Counter(row["plan"] or "invalid" for row in rows if not row["correct"])
        miss = f"  misses: {dict(misses)}" if misses else ""
        print(f"[plan-eval] {label} {case.id}: {verdicts}{miss}")

    def block_line(done: int, decision: Decision, pool: list[Row]) -> None:
        passed = sum(row["correct"] for row in pool)
        print(f"[plan-eval] {label} at {done}/case: {passed}/{len(pool)} {decision}")

    return sample_pool(cases, take, floor, on_case=case_line, on_block=block_line)


@plan_evals
@pytest.mark.parametrize("group", _group_params())
def test_plan_group(group: str, fleet: Fleet, request: pytest.FixtureRequest) -> None:
    cases = [case for case in ALL if case.group == group]
    assert cases, group
    cases = picked(cases, request.config.getoption("markexpr"))
    if not cases:
        pytest.skip(f"-m picks no {group} case")
    prompt = compiler.planner_prompt(fleet)
    summary = Summary.of(group, _run(cases, fleet, prompt, group, FLOORS[group]))
    print(summary.line(FLOORS[group]))
    red = summary.verdict(FLOORS[group])
    assert red is None, red


@held_out_evals
def test_held_out(fleet: Fleet) -> None:
    """Milestones only; never tuned against (#142). Read per kind, gated and
    sampled as one pool."""
    prompt = compiler.planner_prompt(fleet)
    cases = [case for kind in KINDS for case in HELD_OUT if case.group == kind]
    rows = _run(cases, fleet, prompt, "held-out", HELD_OUT_FLOOR)
    for kind in KINDS:
        kind_rows = [row for row in rows if row["group"] == kind]
        print(Summary.of(f"held-out {kind}", kind_rows).line(HELD_OUT_FLOOR))
    summary = Summary.of("held-out", rows)
    print(summary.line(HELD_OUT_FLOOR))
    red = summary.verdict(HELD_OUT_FLOOR)
    assert red is None, red


# --- the summary itself (no model: runs in the ordinary suite) -----------------------------


def _row(
    *, correct: bool, valid: bool = True, repaired: bool = False, calls: int = 1, case: str = "c"
) -> dict[str, Any]:
    first_valid = valid and not repaired
    return {
        "case": case,
        "correct": correct,
        "valid": valid,
        "first_valid": first_valid,
        "first_right": correct and first_valid,
        "repaired": repaired,
        "calls": calls,
        "seconds": 0.5,
        "steps": 1,
    }


def test_a_repaired_plan_counts_in_the_score_but_not_the_first_try_rate() -> None:
    rows = [
        _row(correct=True),
        _row(correct=True, repaired=True, calls=2),
        _row(correct=True, repaired=True, calls=3),
        _row(correct=False),
        _row(correct=False, valid=False, repaired=True, calls=3),
    ]
    summary = Summary.of("self", rows)
    assert (summary.passed, summary.first_right, summary.runs) == (3, 1, 5)
    assert (summary.valid, summary.first_valid) == (4, 2)
    assert (summary.third_call, summary.right_within_two) == (2, 2)
    line = summary.line(0.55)
    assert "GROUP self: 3/5" in line
    assert "first-try 1/5 (20%)" in line


def test_the_gate_reads_the_final_score_and_names_the_first_try_rate() -> None:
    nudged = [_row(correct=True, repaired=True, calls=2)] * 20
    assert Summary.of("self", nudged).verdict(0.55) is None
    missed = [_row(correct=False)] * 20
    red = Summary.of("self", missed).verdict(0.55)
    assert red is not None and "first-try 0/20" in red


# --- the sampling (#309): blocks of 5 over the pool, no model ------------------------------


def _cases(*ids: str) -> list[Case]:
    return [Case(case_id, "words", (), "golden") for case_id in ids]


def _taker(outcomes: dict[str, list[bool]]) -> Callable[[Case], Row]:
    """Each case's outcomes in order, then passes."""
    left = {case: list(seq) for case, seq in outcomes.items()}

    def take(case: Case) -> Row:
        seq = left.setdefault(case.id, [])
        return _row(correct=seq.pop(0) if seq else True, case=case.id)

    return take


def _per_case(rows: list[Row]) -> dict[str, int]:
    return dict(Counter(row["case"] for row in rows))


def test_a_clear_pool_stops_after_one_block() -> None:
    rows = sample_pool(_cases("a", "b", "c"), _taker({}), 0.8, block_runs=5, max_runs=20)
    assert _per_case(rows) == {"a": 5, "b": 5, "c": 5}


def test_an_undecided_pool_gives_every_case_another_block() -> None:
    # 7/10 at floor 0.8 is UNDECIDED; "a" never missed and still gets its block.
    assert decide(7, 10, 0.8) is Decision.UNDECIDED
    seen: list[tuple[int, Decision]] = []
    rows = sample_pool(
        _cases("a", "b"),
        _taker({"b": [True, False, True, False, False]}),
        0.8,
        block_runs=5,
        max_runs=20,
        on_block=lambda done, decision, pool: seen.append((done, decision)),
    )
    assert _per_case(rows) == {"a": 10, "b": 10}
    assert seen == [(5, Decision.UNDECIDED), (10, Decision.ABOVE_FLOOR)]
    # Case by case, each in the order taken.
    assert [row["case"] for row in rows] == ["a"] * 10 + ["b"] * 10
    assert Summary.of("golden", rows).per_case == 10


def test_a_pool_red_with_evidence_stops_there() -> None:
    misses = [True, True, True, False, False] * 4
    rows = sample_pool(
        _cases("a", "b"), _taker({"a": misses, "b": misses}), 0.8, block_runs=5, max_runs=20
    )
    assert _per_case(rows) == {"a": 10, "b": 10}
    assert decide(12, 20, 0.8) is Decision.BELOW_FLOOR


def test_a_pool_still_undecided_stops_at_the_cap() -> None:
    misses = [True, True, True, False, False] * 4
    assert decide(12, 20, 0.7) is Decision.UNDECIDED
    rows = sample_pool(_cases("a"), _taker({"a": misses}), 0.7, block_runs=5, max_runs=20)
    assert _per_case(rows) == {"a": 20}


def test_a_fixed_n_samples_every_case_n_times() -> None:
    # CONDUCTOR_PLAN_SAMPLES=n is one block of n: a clear pool still takes n.
    rows = sample_pool(_cases("a", "b"), _taker({}), 0.8, block_runs=20, max_runs=20)
    assert _per_case(rows) == {"a": 20, "b": 20}
    # A cap that isn't a multiple of the block ends on a short block.
    assert decide(3, 5, 0.8) is Decision.UNDECIDED
    rows = sample_pool(_cases("a"), _taker({"a": [False] * 2}), 0.8, block_runs=5, max_runs=7)
    assert _per_case(rows) == {"a": 7}


# --- the tags (#309) -----------------------------------------------------------------------


def test_every_case_is_tagged_and_every_smoke_case_exists() -> None:
    ids = {case.id for case in ALL}
    assert len(ids) == len(ALL)
    assert SMOKE <= ids
    for case in ALL + HELD_OUT:
        assert case.kinds, case.id


def test_a_manifest_level_one_picks_that_apps_cases_and_the_smoke_set() -> None:
    chosen = {case.id for case in picked(ALL, "app(name='music') or smoke")}
    music = {case.id for case in ALL if "music" in case.apps}
    assert chosen == music | SMOKE
    assert {"music-sort", "s3-album-task", "long-three-albums", "chess-play"} <= chosen
    assert "chess-move" not in chosen and "knowledge-egg" not in chosen
    assert {case.id for case in picked(ALL, "step(kind='open') and app(name='chess')")} >= {
        "chess-play",
        "stale-chess-recalled",
    }
    assert picked(ALL, "") == list(ALL)


def test_a_group_carries_its_cases_tags() -> None:
    params = {param.id: param for param in _group_params()}
    assert list(params) == list(FLOORS)
    golden = {(mark.name, tuple(mark.kwargs.items())) for mark in params["golden"].marks}
    assert ("app", (("name", "chess"),)) in golden
    assert ("step", (("kind", "decline"),)) in golden
    assert ("smoke", ()) in golden
    assert ("smoke", ()) not in {
        (mark.name, tuple(mark.kwargs.items())) for mark in params["knowledge"].marks
    }
