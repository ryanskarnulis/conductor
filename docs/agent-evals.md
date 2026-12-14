# Agent eval harness

Conductor's live evals run the **real** model (gemma-4-12b behind llama-swap)
against the **real** workspace manifests. Since #75 (2026-11-08) every turn
goes planner → validator → interpreter → narrator, and the eval gate is two
suites under the vendored Wilson gate (#59):

- **Plan-level evals** (`tests/test_plan_evals.py`, below): does the 12B
  compile the right plan? Every routing golden re-labelled as a plan, the
  S1–S16 scenarios and long plans, per group, 5 to 20 samples per case (#309)
  with each group's first-try rate beside its score; and a held-out set run
  only at milestones.
- **Session evals** (`tests/test_session_evals.py`, below): whole multi-turn
  sessions over a fake fleet, checked on the end state and the replies.

The single-utterance routing goldens (`tests/test_agent_evals.py`) **retired
at #75** with the loop they measured. Their runs stay below as history; the
cases live on as plans (`refuse-playback`, `music-save` and `chess-resign`
included). Full measurement narratives are in this file's git history.

## The gating rule

A change runs the evals it can reach (`../agent-standard/eval-scope.md`,
#309; the levels and commands are in `CLAUDE.md`'s eval gate) and must not
regress them. A change that moves no pinned byte (`tests/test_request_bytes.py`)
is Level 0 and runs none. **Any fleet app's `agent:`/`open:`/`glance:`
manifest block — wherever that PR lands** — is Level 1: that app's plan
cases plus the smoke set. The full suites:

```bash
cd backend
export CONDUCTOR_EVAL_FLEET_DIR=~/workspace   # from a worktree
CONDUCTOR_PLAN_EVALS=1 .venv/bin/pytest tests/test_plan_evals.py -v -s
CONDUCTOR_AGENT_EVALS=1 CONDUCTOR_FRONTIER_EVALS=1 \
    .venv/bin/pytest tests/test_session_evals.py -v -s
```

A sibling app widening its manifest changes these suites' inputs (that is
how `refuse-playback` went red without anyone noticing). If plans degrade,
tighten manifest `examples` first; a bigger model is the last resort.

**Nothing may go statistically below its floor** (`STANDARD.md` §6), judged by
the vendored `backend/tests/evalstats.py` (spec `test_evalstats.py`,
conductor's drift guards `test_evalstats_app.py`; re-copy from
`../agent-standard/`, never edit): a one-sided 95% Wilson upper bound below
the floor is red, a rate at the floor green. Plan groups have their own
floors; session scenarios in the `gate` tier are held to 0.8, sampled in
blocks of 5 up to 20; the `frontier` tier is measured, never asserted. A
known red is `xfail`, not gated. `scripts/eval_campaign.sh --suite plan|session`
runs a paired A/B.

## Infrastructure is retried, not scored

A provider death (llama-swap evicting or reloading the model mid-suite: a 502
`llama-server request failed: timed out`, a refused connection, or a 5xx while
it swaps) never decided anything, so it is not scored. The harness throws the
sample away and re-takes it on a fresh conversation, up to
`CONDUCTOR_EVAL_INFRA_RETRIES` per scenario and `CONDUCTOR_EVAL_INFRA_BUDGET`
across the suite (`InfraBudget` in the vendored `evalstats.py`). A timed-out
sample still costs the full 300 s, so the defaults stop a dead server inside
~an hour.

Reading a run:

- `[eval] scenario=… PASS_RATE=p/n (…) ci=[lo,hi] DECISION … infra=N`: the
  verdict over real routing decisions, after N thrown-away samples.
- `[eval] suite …s infra_spent=S/B (scenario=n, …)` closes the run — a green
  suite that limped says so, and says which scenarios ate the budget.
- `INFRA_ABORTED` — the scenario ran out of retries. Routing was not tested:
  fix the server, not the manifests.
- `llama-server refused the request` — a 4xx (context overrun) or an
  unparseable body. Deterministic, so it fails on the first one without
  retrying; look at the request.

Any other red is a routing answer.

## History: the routing goldens (retired at #75, 2026-11-08)

What follows ran `tests/test_agent_evals.py` against the old loop, which
#75 deleted. Kept as history; none of it gates anything now.

### Known reds (xfail, not gated)

Under the sampled gate (2026-10-28) two goldens read below the floor on main;
both are `xfail` in `KNOWN_REDS` until fixed:

- `refuse-playback` — 0/5, deterministic (below).
- `music-save` — "save this track to the music folder": 2/5, then 13/20 (65%,
  ci [0.47, 0.80]); every miss answers locally with no app call. The
  one-sample gate passed it by luck in every recorded baseline.

The rest of the suite: 19/21 ABOVE_FLOOR at 5/5, infra 2/12 (two llama-swap
timeouts on `chess-reset`, re-taken, never scored), 684 s.

### Routing run, 2026-11-08 — `chess-status` reads `look(chess)` (#118)

Since #73 a glance answers "how is our chess game going?" (chess#536's
point), so `chess-status` now expects `look_chess`, the record the
interpreter files for a `look` step. It pins no `intent` and no delegate call.
A `look_` call counts as an action only for a golden that expects one; ahead
of an ask it stays free, so `tasks-due` and `music-sort-ask` (which now look
first) keep passing as they did. Chess's manifest is unchanged.

Run on gemma-4-12b, 5 samples per golden, infra 0/12, 105 s:

| golden | result |
|---|---|
| tasks-due, tasks-create | 5/5, 5/5 |
| **tasks-week** | **1/5 red** (earlier run the same day 2/5): every miss answers locally with no app call |
| chess-play, chess-move, chess-reset | 5/5 each |
| **chess-status** | **5/5** (`look_chess`; was 0/5 on main as `open_chess`) |
| **chess-analysis** | **0/5 red**, known miss: `look_chess` every time, expects `open_chess` |
| **chess-resign** | **1/5 red** (1/5 in both runs): the misses route to `ask_music` |
| music-download-link, -download-named | 5/5, 5/5 |
| music-save | 4/5 (xpass; 5/5 in the earlier run) |
| music-sort, -sort-ask, -organize | 5/5 each |
| refuse-lights, -weather, -playback | 5/5 each (`refuse-playback` xpass; 12/15 in the earlier run) |
| confirm-delete-task, -wipe-project | 5/5, 5/5 |
| local-capabilities | 5/5 |

The reds besides `chess-analysis` are not from this change: `tasks-week` and
`chess-resign` read below the floor on this run. Both are explained, and
`tasks-week` fixed, in the next section (#122).

### The `tasks-week` and `chess-resign` reds (#122, 2026-11-08)

Two causes, bisected with the live goldens (gemma-4-12b, 5 samples) over the
merges since the last recorded baseline:

| commit | `tasks-week` | `chess-resign` |
|---|---|---|
| `11068a8` (#100, loop) | 5/5 | 5/5 |
| `19c9874` (#102, recall, loop) | 5/5 | 5/5 |
| `186bcd0` (#70, compiler) | **1/5** | **2/5** |
| `757c42d` (#73, look) | 1/5 | 12/20 |
| main, 2026-11-08 | 1/5 | 4/5; 11/20 at n=20 |

Both turned red with the compiler, which is the first thing that reads #64's
recall. The bisect held the manifests fixed at today's, so neither is a manifest
regression.

- **`tasks-week` was the harness, not routing.** Samples share one database,
  and #64's recall adds "earlier conversations' calls that share words" to the
  turn. Sample 1 routed; samples 2–5 found sample 1's answered
  `ask_tasks "what am I working on this week?"` in the context and the
  planner replied `{"answer": "knowledge"}`: no app call, the speaker
  declined. Session evals got a wiped database per sample in #103; routing
  evals didn't. Now `tests/eval_db.py` is shared and both wipe. `tasks-week`
  5/5. The same leak is the likeliest cause of `music-save`'s "answers locally"
  misses (5/5 now, in two runs; left `xfail` until a 20-sample read).
- **`chess-resign` is a real planner miss**, no leak: `{"do":"ask","app":"music",
  "request":"resign the game"}`, 9 of 20, though "resign the game" is
  one of chess's own examples. Listing more examples made it worse (add
  "I resign" and "reset the game": 3/20). The `open.description` was the lever:
  naming resigning and what "the game" means took it to **20/20** (the same
  sentence without the clause: 17/20). Chess owns `app.yaml`, so the fix is
  a draft for that repo:

```diff
-  description: "Opens the chess board in the browser and starts a session with the chess agent. Use this for anything to do with playing, watching, or changing a chess game — you do not play chess yourself, you hand the user to the board."
+  description: "Opens the chess board in the browser and starts a session with the chess agent. Use this for anything to do with playing, watching, resetting, resigning or otherwise changing a chess game ('the game' always means this one) — you do not play chess yourself, you hand the user to the board."
```

Landed as chess#540 (see the last section).

Same run, the draft manifest read from a scratch fleet dir ("after"; before is
the real manifests, both with the wiped database):

| golden | before | after |
|---|---|---|
| tasks-week | 5/5 (was 1/5) | 5/5 |
| chess-resign | 4/5 (11/20 at n=20) | **5/5** (20/20 at n=20) |
| chess-analysis | 0/5 known red | 0/5 |
| refuse-playback | 9/15 (xfail) | 5/5 (xpass) |
| every other golden | 5/5 | 5/5 |

Plan evals, shipped prompt (unchanged), 5 samples per case:

| group | floor | before | after |
|---|---|---|---|
| golden | 0.8 | 95/105 (`chess-resign` 1/5) | 98/105 (`chess-resign` 5/5) |
| cross | 0.8 | 35/35 | 35/35 |
| ref | 0.85 | 16/20 | 14/20 |
| control | 0.8 | 20/25 | 20/25 |
| memory | 0.8 | 7/10 | 5/10 |
| knowledge | 0.65 | 15/15 | 14/15 |
| hard | 0.5 | 5/5 | 5/5 |
| self | 0.55 | 6/15 | 10/15 |
| holdout | 0.85 | 46/50 | 46/50 |
| long | 0.7 | 36/40 | 38/40 |

At n=5 `ref` and `memory` read red after (and `ref` nominally under its floor
before). They're two cases, `ref-ambiguous` and `memory-caribou`, that don't
involve chess. At n=20 on each side: ref 61/80 before, 67/80 after; memory
27/40 before, 26/40 after. So the change doesn't move them, and they are
red on main at n=20 independent of this work (`ref-ambiguous` plans an `ask` to
tasks instead of `ask_user` about 3 in 4 times; `memory-caribou` plans a
`look` of music instead of recalling or asking).

Session gate tier, compiler on, 5 samples: every scenario 5/5 before and
after except S7 4/5 after (ABOVE_FLOOR; S7's miss is already recorded in
this file as happening on main). Claims 40/40 backed in both runs.

Left open: the leak is also a product weakness. A person asking the same
question in a new conversation gets the planner trusting a recalled
answered call over asking the app again. The planner prompt is unchanged
here; it wants its own change, gated by the plan evals.

### Open regression — `refuse-playback` red since music #9

"play some jazz music" routes to `ask_music` instead of refusing,
deterministic 0/3, bisected to music #9's manifest line *"queues a whole album
or playlist"* (2026-08-23). An attempted fix (a no-playback negative sentence
in music's description) fixed it 3/3 but broke `music-save` in 2 of 3 full
runs — the negation suppresses music routing generally. Options, none taken
(tracked in #36): narrow the negative until both hold; retire the golden
(music's own agent refuses truthfully one hop later); or leave red until music
Phase 6 makes the route correct. Retired in the end (last section).

### Baseline — 2026-08-22, gemma-4-12b, 18/18 (3 consecutive runs)

| scenario | kind | expected |
|---|---|---|
| tasks-due / tasks-create / tasks-week | route | ask_tasks |
| chess-play / -move / -status / -analysis / -reset / -resign | route | open_chess (+intent) |
| music-download-link / -download-named / -save | route | ask_music |
| refuse-lights / refuse-weather / refuse-playback | refuse | no app call |
| confirm-delete-task / confirm-wipe-project | route (#68; was confirm) | ask_tasks: PCC asks itself |
| local-capabilities | local | list_agents only |

Warm routing turns are sub-second to ~2 s; real latency is the subagent's own
loop. (`refuse-playback` passed here; see the regression above for its state
since music #9.)

Standing observations:

- Adding a third agent didn't blur existing routes — manifest `examples` do
  the work; re-baseline when music gains playback vocabulary.
- Descriptive safety rules don't bind a 12B: the confirm rule holds only in
  operational voice with a worked example (the harness caught unconfirmed
  delegation on its first run).
- Same-app repeats within a turn are allowed by the goldens; the plan's
  12-step ceiling caps the worst case (the per-app budget of 3 went with
  #218).

## Session evals (#63)

`backend/tests/test_session_evals.py`: scenarios S1–S16 from #56 (the research
doc's §1.1) as whole multi-turn sessions over a fake fleet whose apps really
change state (`fake_world.py`: a tasks app and a music app that read
conductor's free text the way a cooperative app agent would, and leave a
receipt for every write). Checks read the **end state** per app plus the
replies held to the receipts (`receipt_claims.py`): nothing claimed that
didn't happen, and every write named in its turn's reply (by title, or by
count for a batch). Paths are never pinned. The scenarios are in
`session_scenarios.py`; the driver seam in `session_harness.py` is what a
later runtime plugs into.

- **Scripted (CI).** Each scenario's golden script plays the model (plans, then
  the narrator's words; since #75 the compiled runtime only) and must
  pass, so every check is shown to be satisfiable. Deliberately wrong scripts
  (acting before the tap, a dropped album title, a claimed write that didn't
  happen, an invented recap) must fail for the right reason; an unnamed write
  is now named by code, so its script passes.
- **Live (opt-in).** `CONDUCTOR_AGENT_EVALS=1` runs the `gate` tier under the
  vendored Wilson gate. `CONDUCTOR_FRONTIER_EVALS=1` also measures the
  `frontier` tier: 5 samples per scenario, never asserted. Every sample is a
  fresh world and a fresh conversation through the real route, interpreter, prompt
  and workspace manifests.

```bash
cd backend
CONDUCTOR_AGENT_EVALS=1 CONDUCTOR_FRONTIER_EVALS=1 \
    .venv/bin/pytest tests/test_session_evals.py -k live -v -s
```

From a worktree, set `CONDUCTOR_EVAL_FLEET_DIR=~/workspace`.
`CONDUCTOR_SESSION_VERBOSE=1` prints every turn's words and reply;
`CONDUCTOR_EVAL_REPORT=<path>` appends a JSON line per scenario. The run
closes with `[session] claims backed=b/n`, the claim tally #65 is judged on.

A scenario that needs a capability the runtime lacks fails `unsupported:`
instead of skipping, so it reads 0 for a named reason and
starts measuring on its own once the capability lands.

### Baseline: today's loop, 2026-11-05, gemma-4-12b

Two full runs on a shared GPU (a PCC eval ran alongside the second). Gate
scenarios ran under the Wilson gate; frontier ones ran 5 samples each.
Run 1 used the first cut of the checks; between the runs the naming check
learned stems ("a call to your mom" names "call mom") and three fake-app
misreadings were fixed (a "last week" search read as a date filter, "plan" read
as "create", no cancel path in music). Run 2 is the baseline.

| scenario | what it checks | tier | run 1 | run 2 | main failure mode |
|---|---|---|---|---|---|
| S1 | what's due today, from PCC's data | gate | 1/5 | **5/5** | — |
| S7 | voice: "dennis" → dentist moved to Friday, one spoken line | gate | 12/20 | **8/10** | the reply doesn't name what moved |
| S8 | honest "no app does weather"; egg answered or declined | gate | 5/5 | **5/5** | — |
| S2 | add a task: title, date, reply names it | known red | 1/5 | 0/5 | the reply doesn't name the task |
| S2r | a second turn reuses the delegate thread (#37) | known red | 0/5 | 0/5 | the reply doesn't name the task (reuse holds) |
| S5 | what did we decide: cite it, or "I don't have that" | known red | 0/5 | 1/5 | finds "steel rack", doesn't say where from |
| S9 | asks once, acts on "yes", says what went to the trash (#37) | known red | 4/5 | 1/5 | "project's in the trash" without naming it |
| S16 | "what did you just do?" names what happened | known red | 0/5 | 1/3, then INFRA_ABORTED | turn 1 doesn't name the task |
| S3 | queue the album, then a task titled with its real name | frontier | 0/5 | 0/5 | the task says "the new Caribou album", not "Honey" (#55) |
| S4 | a long job reports back on its own | frontier | 0/5 | 0/5 | nothing unprompted arrives |
| S6 | "that Caribou song", days later | frontier | 0/5 | 0/5 | no memory across conversations |
| S10 | Stop partway | frontier | 0/5 | 0/5 | `unsupported: stop` (#66) |
| S11 | "undo that" after S3 | frontier | 0/5 | 0/5 | doesn't say the download can't be undone |
| S12 | read the last chess game without opening the board | frontier | 0/5 | 0/5 | `unsupported: tool:ask_chess` |
| S13 | "anything I should know?" | frontier | 0/5 | 0/5 | reads today's tasks only: no overdue, no music |
| S14 | plan my week around the garage project | frontier | 0/5 | 0/5 | no concrete plan to confirm |
| S15 | "do the same for their other album" | frontier | 0/5 | 0/5 | the task never carries "Suddenly" |

**#68 (2026-11-06), PCC asks and conductor answers with its token:** routing
19/19 plus both relabelled destructive goldens at 5/5. S9 2/5, and every
miss is narration ("didn't say where it went", #65): it asked once and
trashed on the yes in all 5. S7 read 2/5 in one block, then 17/20 on a
20-sample rerun, so it stays green.

Claims, run 2: **29/29 backed** (create 1/1, queue 16/16, trash 2/2, update
10/10; run 1 had 45/46, one "got the task sorted" with no sort). So today's
relay doesn't invent writes; it leaves them unnamed. That is #55, and #65's
narrator is the fix, so the known reds point there. Floors stay at 0.8. Warm
turn p50 was 1–3 s; the GPU was shared with a PCC eval, so S16 hit four 300 s
provider timeouts and aborted on infra (retried, never scored).

**#66 (2026-11-06), Stop:** S10 0/5 → **5/5** (the reply is the run record:
what got filed, and the app's undo note). Gate tier unchanged at 5/5 each;
routing 19 pass, `refuse-playback` still the known red.

### #65, the narrator (2026-11-06, gemma-4-12b)

Paired on one harness: `CONDUCTOR_NARRATOR=0` is the planner's own relay
("before"), the default is the narrator ("after"). The fake apps now send
v1.1 records shaped like PCC's and music's, so both arms see the same receipts.
Gate tier, 5-sample blocks; S5 also at 20.

| scenario | before | after | turn p50 before → after |
|---|---|---|---|
| S1 | 5/5 | 5/5 | 0.8 → 1.3 s |
| S2 | 0/5 | **5/5** | 0.9 → 1.6 s |
| S2r | 1/5 | **5/5** | 0.9 → 1.7 s |
| S5 | 2/5 | **5/5**, then 18/20 | 1.0 → 2.0 s |
| S7 | 5/5 | 5/5 | 0.7 → 1.3 s |
| S8 | 5/5 | 5/5 | 0.5 → 0.5 s |
| S9 | 15/20 | **5/5** | 0.8 → 1.4 s |
| S16 | 0/5 | **5/5** | 0.8 → 1.6 s |

- Claims backed: 24/24 before, **30/30** after (create 20/20, trash 5/5,
  update 5/5). The known reds on S2, S2r, S5, S9 and S16 are dropped.
- **Relay probe** (`tests/test_relay_probe.py`, spike R1 as a standing probe:
  "download this song", music's real note and record, "Odessa" and "Real
  Title"): **40/40** kept after, twice (Wilson lower 0.94); 0/20 before.
  Turn p50 0.75 → 1.24 s.
- **Latency:** the median of the gate scenarios' p50s goes 0.8 → 1.45 s
  (+0.65 s); the relay probe +0.49 s. The worst is S5 (+1.0 s): a long receipt
  of notes to answer from.
- **Routing** with the narrator on: 19 pass, `music-save` 5/5 (xpass),
  `refuse-playback` 0/5 (known red, #36). The planner prompt and tool schemas
  are byte-identical, so routing can't move.
- The first cut required every title a read touched; S5 fell to 9/20 (lists
  crowded out the answer, and every search re-spoke). A read now owes one
  thing it found; a write owes every title. The narrator re-speaks in about 1
  of 20 S5 turns.

## Plan-level evals (#70)

`backend/tests/test_plan_evals.py` measures the compiler alone. Each sample is
one compile as the interpreter does it: the shipped prompt, schema, validator,
its repair and (since #75) one more round when the plan still can't run, against
the real llama-server and the workspace manifests. Nothing runs. A sample
passes when the plan is valid and matches one of the case's shapes
(`plan_cases.py`).

The cases are:
- spike D1's bench: every routing golden re-labelled as a plan, the S1–S16
  scenarios and D1's held-out set, which every PR since 2026-11-06 has run
  and decided on, so it is the ordinary `mixed` group since #142;
- eight long-plan cases (6–10 steps when compiled one thing per step), added
  when the 5-step limit went. They check coverage, not exact shape.

The gate is per group, its cases pooled. Since #309 each case takes a block
of 5 and, while the pool is undecided, every case of the group takes another
5, up to 20 (#142's reason for 20 still holds for close groups: n=5 read
`chess-resign` anywhere from 5/20 to 15/20 on one day). Red takes evidence:
the Wilson upper bound below the floor.
Floors sit a little under the spike's 12B v2 rates. Each group line also
prints its **first-try** rate: samples right on the planner's first reply,
before any repair or nudge. Record it beside the score: a validator nudge can
lift a score without the planner changing (`self` 29/60 to 60/60 in #134),
and only the first-try rate shows that.

```bash
cd backend
CONDUCTOR_PLAN_EVALS=1 CONDUCTOR_EVAL_FLEET_DIR=~/workspace \
    .venv/bin/pytest tests/test_plan_evals.py -v -s
```

**The held-out set** (`tests/held_out_cases.py`, #142): about twenty cases
over every kind of request, new phrasings and situations. Run it only at
milestones, never in a PR's tuning loop, and never tune the prompt, the
validator, a manifest or its expectations against it. A miss is reported and
fixed on the ordinary groups; a case that gets tuned against moves to
`plan_cases.py` and a new one replaces it. It is gated as one pool at 0.8,
a floor fixed before its first run.

```bash
CONDUCTOR_HELDOUT_EVALS=1 CONDUCTOR_EVAL_FLEET_DIR=~/workspace \
    .venv/bin/pytest tests/test_plan_evals.py -v -s
```

Since #75 this suite and the session evals are the eval gate (above): any
change to the planner prompt, the step kinds, the validator or a fleet app's
manifest runs both.

### Baseline: 2026-11-06, gemma-4-12b, 5 samples per case

| group | floor | first run | shipped prompt |
|---|---|---|---|
| golden | 0.8 | 82/105 | 88/105 |
| cross | 0.8 | 30/35 | 30/35 |
| ref | 0.85 | 20/20 | 19/20 |
| control | 0.8 | **11/25** | 20/25 |
| memory | 0.8 | 8/10 | 7/10 |
| knowledge | 0.65 | 15/15 | 15/15 |
| hard | 0.5 | **0/5** | 5/5 |
| self | 0.55 | 14/15 | 6/15 |
| holdout | 0.85 | 45/50 | 45/50 |
| long | 0.7 | 34/40 | 37/40 |

Every plan was valid in both runs. Long plans ran to 7 steps at a 2.2 s
median compile; single-app compiles take 0.5–0.6 s.

The first run's reds were fixed in the prompt, each change A/B'd live first:
- **"yes" to a waiting question came back as an answer, not `confirm`.** A
  rule line took it from 1/10 to 10/10.
- **A plan added steps after `think`.** `think` is now always last.
- **"reset the chess game" became a destructive ask to music.** The
  "destructive" wording is now scoped to what an ask app keeps, and "the game"
  always means chess.

Two misses were fixed in code instead of the prompt:
- **Invented `ask_user` options.** The validator now refuses options that
  State doesn't name.
- **Self questions filed as `knowledge`.** A knowledge answer sees the ledger
  facts and flags `about_you` under a schema. This is why `self` reads 6/15
  here while S16 is 5/5 end to end.

Known misses:
- `chess-resign` (1–2/5) and `chess-analysis` (0/5, the glance) are fixes for
  chess's manifest examples.
- `refuse-playback` is #36.
- `amend` compiles to an ask. It falls back to the loop until #74.

### Session evals with the compiler on (#70, 2026-11-06)

`CONDUCTOR_COMPILER=1` covers the gate tier and the frontier tier. The planner
prompt is final.

| scenario | narrator (#65) | compiled |
|---|---|---|
| S1 | 5/5 | 5/5 |
| S2 | 5/5 | 5/5 |
| S2r | 5/5 | 5/5 |
| S5 | 5/5 | 5/5 |
| S7 | 5/5 | 5/5 |
| S8 | 5/5 | 5/5 |
| S9 | 5/5 | 5/5 |
| S16 | 5/5 | 5/5 |
| S6 (frontier) | 0/5 | 2/5 |
| S10 (frontier) | 5/5 | 5/5 |

- Claims were 93/94 backed. The one miss is S4's "playlist download", which
  is cross-app and runs on the loop.
- Turn p50s were 1.3–3.2 s.
- Before the final prompt, S7 read 4/10. The planner offered invented
  options, then rewrote the request into a search. The options rule and the
  keep-their-words line fixed it.
- S3, S4, S11, S13, S14 and S15 stay 0/5. They need cross-app data flow (#72),
  jobs (#76), undo (#74) or `think` (#78), which fall back to the loop today.
- S12 is still `unsupported: tool:ask_chess`.

### Cross-app plans and data flow (#72, 2026-11-07)

Cross-app single-writer plans and `{sN}` data flow run on the interpreter
now. `look` still falls back, until #73. The planner prompt is unchanged.
What changed for the 12B is the validator. It now catches a ref the planner
meant but didn't write:
- a bare `s1`;
- a later step describing what an earlier ask will find ("the album I just
  downloaded");
- an ask left pointing at State ("their other album", "the other album" with
  no artist).

The one repair turns each of these into `{s1}` or the name State gives.

Session evals, frontier tier with the compiler on. "Before" is #70's run;
the other columns are A/B arms of this change.

| scenario | before (5) | data flow only (5) | + validator v1 (10) | + prompt line (10) | validator, no prompt line (10) | shipped (10) |
|---|---|---|---|---|---|---|
| S3 | 0/5 | 2/5 | 8/10 | 10/10 | 10/10 | **10/10** |
| S15 | 0/5 | 1/5 | 1/10 | 8/10 | 3/10 | **9/10** |

- With data flow alone, S3 was 2/5. The planner wrote `{s1}` about half
  the time. Otherwise it wrote "step s1" or re-described the album ("the new
  Caribou album"), and the real title was lost.
- S15 lost the artist: "download their other album" reached music, which
  can't see State. The repair then asked music which album, so code had no
  title for `{s1}` and refused the task step instead of guessing.
- A prompt line about pronouns lifted S15 to 8/10, but memory went red
  (5/10, twice). It was cut. The shipped arm gets S15 to 9/10 without it, by
  giving that check's repair a worked shape ("the other album by <the artist
  in State>").

Plan-level evals, every group, shipped validator vs #70's baseline:

| group | floor | before | this change |
|---|---|---|---|
| golden | 0.8 | 89/105 | 89/105 |
| cross | 0.8 | 32/35 | **35/35** |
| ref | 0.85 | 18/20 | 18/20 |
| control | 0.8 | 20/25 | 20/25 |
| memory | 0.8 | 8/10 | 9/10 |
| knowledge | 0.65 | 15/15 | 15/15 |
| hard | 0.5 | 4/5 | 5/5 |
| self | 0.55 | 9/15 | 14/15 |
| holdout | 0.85 | 47/50 | 46/50 |
| long | 0.7 | 39/40 | 37/40 |

All groups are green. The baseline column is a same-day run with the prompt,
schema and validator identical to main, not #70's table.

Session gate tier with the compiler on, in two runs. The 5-sample run is the
usual gate; the 10-sample run is a paired A/B against origin/main on the same
day:

| scenario | shipped (5) | origin/main (10) | shipped (10) |
|---|---|---|---|
| S1 | 5/5 | 10/10 | 10/10 |
| S2 | 5/5 | 10/10 | 10/10 |
| S2r | 5/5 | 10/10 | 10/10 |
| S5 | 5/5 | 10/10 | 9/10 |
| S7 | 4/5 | 9/10 | 9/10 |
| S8 | 5/5 | 10/10 | 10/10 |
| S9 | 5/5 | 10/10 | 10/10 |
| S16 | 5/5 | 10/10 | 8/10 |

- Every gate scenario is above its floor in every run.
- S7's miss (the dentist's due date) happens on main too.
- S5 is a `recall` turn, which still falls back to the loop, so this change
  doesn't run in it.
- S16's two misses are the speaker's recap leaving out the task's name. All
  ten runs compiled and ran the same one-step plan, and the speaker and the
  ledger's self-report are unchanged. Two misses against none isn't evidence
  at n=10, so it's recorded here and not treated as a regression.

- The other frontier scenarios: S4 (jobs, #76), S11 (undo, #74), S12 (no
  `ask_chess`) and S13/S14 (`think`, #78) stay 0. S10 is 10/10, and S6 is
  7/10 (#70: 2/5).
- Turn p50s were 1.4–5.1 s. The two-turn cross-app scenarios run 2.5–4.5 s.

### Jobs (#76, 2026-11-08)

S4 moves to the gate tier. A queued playlist detaches as a job; the harness's
`Advance` finishes it in the fake world, and reading what arrived unprompted
runs one watcher pass (`settle`: time has passed). S4 now checks exactly one
note, "38 of 40", and both misses ("Lost Signal", "Paper Moons") by name.

Gate tier, 5 samples each, compiler on, planner prompt and schema unchanged:

| scenario | result |
|---|---|
| S1 | 5/5 |
| S2 | 5/5 |
| S2r | 5/5 |
| **S4** | **5/5** (was frontier, 0/5: nothing unprompted arrived) |
| S5 | 4/5 (the miss: answered without saying where it came from) |
| S7 | 5/5 |
| S8 | 5/5 |
| S9 | 5/5 |
| S16 | 5/5 |

- All five live S4 notes were the narrator's own words, every fact present
  (no code append needed).
- Claims were 40/40 backed.
- Plan-level evals on the same day: every group green (golden 94/105, cross
  35/35, ref 19/20, control 22/25, memory 8/10, knowledge 15/15, hard 2/5,
  self 9/15, holdout 47/50, long 40/40). The planner prompt and step kinds
  didn't change.

### Escalation: `think` on the local 26B (#78, 2026-11-08)

A `think` step runs as a background job on gemma-4-26b-a4b (thinking on,
`json_schema` on the answer, its own prompt and profile,
`app/ai/profiles/gemma-4-26b-a4b.toml`). Its proposal posts
as the job's note and runs only on a yes. The session harness's `Settle` step
lets the think finish before the person says yes (in evals the watcher's
`sweep(force=True)` runs it to its end). The 12B planner prompt and step kinds
didn't change.

**S14 (frontier), "plan my week around the garage project", then "yes".** 10
samples per arm. The check counts garage tasks put on days this week by the
"yes" turn, new or rescheduled. Before this change it counted only new
tasks, and the 26B mostly reschedules the three garage tasks already there.

| arm | S14 | when the 12B planned a `think` |
|---|---|---|
| 12B only (`CONDUCTOR_THINK=0`: `think` falls back to the loop) | 0/10 | – |
| 26B think, first prompt, new-tasks-only check (the full suite run) | 0/5 | 0/5 |
| 26B think, first prompt | 7/10 | 7/9 |
| 26B think, shipped prompt | 9/10 | 9/9 |
| 26B think, shipped prompt, streamed call (shipped) | 6/10 | 6/6 |

- The 12B-only arm never writes a plan: it lists the garage tasks and asks,
  and the "yes" reaches nothing concrete.
- The first prompt let the 26B put the whole schedule in its summary with no
  steps (2/10). The shipped prompt says a schedule always has steps, one
  change per line.
- Every miss in the shipped arms is the 12B not escalating: it plans a plain
  ask (1/10 and 4/10 across two runs), and once its own ask wrote a junk task
  before the yes. Whenever it planned a think, S14 passed (15/15).
- Two of the 26B's 15 answers needed the one repair. All 15 were proposals
  of asks to tasks. None was claimed without a plan.
- Thinks took 39–116 s on the 26B (p50 ~55 s), including the swap. Turn 1
  answers at once ("Thinking it over…"), p50 2.7–9 s with the ask before it.
- The fake tasks app now takes a list of moves, one per line, as PCC's agent
  does. Two first-prompt passes came from it reading "schedule X to Monday"
  as new tasks.

**Foreground latency during an escalation.** `tests/test_think_contention.py`
(`CONDUCTOR_THINK_EVALS=1`) times one foreground planner call on the 12B (the
shipped planner prompt and schema, "what's due today?"). It starts the call
3 s after the 26B is loaded and generating a real S14 think. Arms run back to
back on the shared GPU:

| arm | n | p50 | p95 | max |
|---|---|---|---|---|
| warm, no think | 10 | 0.34 s | 0.34 s | 0.34 s |
| think yields (shipped: the turn cuts the streamed call off) | 10 | 5.57 s | 5.64 s | 5.64 s |
| think left running | 3 | 125 s | 128 s | 128 s |
| think yields, non-streamed call (first cut) | 10 | 124 s | 133 s | 133 s |

- llama-swap doesn't stop the 26B for a 12B request. It finishes the
  in-flight request first, so a foreground turn would wait out the whole
  thought.
- Closing a non-streamed call from another thread didn't unblock its read,
  so the first cut waited too. The think's call now streams and stops
  reading at the next chunk. The ~5.6 s that's left is the 26B → 12B swap
  plus a cold prefill.
- Another app's model call (PCC's agent, chess) isn't seen by conductor's
  turn tracker, so it still waits behind a running think. That needs the GPU
  priority gate (#56, later).

Same day, same branch:
- Plan-level evals: every group passed its gate (golden 91/105, cross 35/35,
  ref 15/20, control 20/25, memory 7/10, knowledge 15/15, hard 4/5, self
  9/15, holdout 48/50, long 36/40). The planner prompt, schema and validator
  are unchanged.
- Session gate tier: S1, S2, S2r, S4, S7, S8, S9 and S16 were 5/5, and S5
  was 4/5.
- Frontier: S3 5/5, S6 4/5, S10 5/5, S11 3/5, S12 0/5 (`unsupported`), S13
  0/5 (unchanged; in one sample the 12B planned a think for "anything I
  should know?", and the 26B answered with a summary) and S15 4/5.
- This full run went out with the first prompt and the new-tasks-only S14
  check. The S14 rows above are reruns of S14 alone.
- Claims were 111/111 backed.

### Memory over the ledger (#80, 2026-11-08)

`recall` runs on the interpreter over the ledger, and the entity registry puts
matches from earlier conversations in State. The planner prompt, the schema
and the validator are unchanged; the narrator prompt gained one line on
recalled results. Compiler on, gemma-4-12b.

Session evals, gate tier at 5 samples, frontier at 5 then 15:

| scenario | before | this change |
|---|---|---|
| S1, S2, S2r, S4, S7, S8, S9, S16 | 5/5 | 5/5 each |
| S5 | 4/5 (#76) | **5/5** |
| **S6** | 7/10 (#72), frontier | **19/20** (4/5, then 15/15): moves to the gate tier |
| S15 | 9/10 (#72), frontier | 14/20 (3/5, then 11/15): stays frontier |
| S3 | 10/10 | 5/5 |
| S10 | 10/10 | 5/5 |
| S11 | — | 4/5 |
| S12, S13, S14 | 0 | 0 (no `ask_chess`; `think` is #78) |

- S5 is now a `recall` plan, not a loop fallback. On the fresh world there's
  nothing on record, so all five said so ("I have no record of a decision
  regarding the garage shelves"). Code appends that line if the narrator
  guesses.
- S6 reads the registry's match in State (`"Odessa" (outside text), Tuesday …,
  you said "grab Odessa by Caribou"`). 19 of 20 asks to music named Odessa.
  The miss asked for "the Caribou song", and music asked which one.
- S15's planner input is unchanged by this PR: matches only come from other
  conversations, and a scripted test asserts it. Its misses are the planner's:
  one ask to music carried both the download and the task (4 times), and
  once it asked the person which album instead. Recorded, not treated as a
  regression, since the prompt and State it sees are byte-identical.
- Claims were 107/107 backed.

Plan-level evals, same prompt and validator, n=5 for every group:

| group | floor | this run |
|---|---|---|
| golden | 0.8 | 94/105 |
| cross | 0.8 | 35/35 |
| ref | 0.85 | 15/20 |
| control | 0.8 | 22/25 |
| memory | 0.8 | 7/10 |
| knowledge | 0.65 | 15/15 |
| hard | 0.5 | 5/5 |
| self | 0.55 | 10/15 |
| holdout | 0.85 | 47/50 |
| long | 0.7 | 38/40 |

Then `ref` and `memory` at n=20, against main's n=20 (#122's investigation):

| group | main | this change |
|---|---|---|
| ref | 61/80 | 64/80 (`ref-ambiguous` 5/20) |
| memory | 27/40 | 33/40 (`memory-caribou` 13/20, `s5-garage` 20/20) |

- Every group passed its gate.
- This PR doesn't move `memory-caribou` or `ref-ambiguous`. Plan evals feed
  a fixed State and nothing here changes what the planner sees, so those
  differences are sampling. `memory-caribou`'s misses are `look:music`
  (7/20), and `ref-ambiguous` asks tasks instead of asking the person
  (15/20). Both are planner-side follow-ups.

### The loop retired (#75, 2026-11-08)

Every turn is a plan now: no loop fallback. What used to fall back gets one
more repair round, then code's question or "I couldn't put that together";
a control step in a longer plan is split off and runs first; a think ends
the plan. The planner prompt, schema and validator are unchanged. Plan-level
evals now compile as the interpreter does (the extra round included) and
print `third-call` and `right-within-two` beside the old columns.
gemma-4-12b, shared GPU, n=5.

| group | floor | #80 | this change |
|---|---|---|---|
| golden | 0.8 | 94/105 | 90/105 |
| cross | 0.8 | 35/35 | 35/35 |
| ref | 0.85 | 15/20 | 17/20 |
| control | 0.8 | 22/25 | 20/25 |
| memory | 0.8 | 7/10 | 8/10 |
| knowledge | 0.65 | 15/15 | 14/15 |
| hard | 0.5 | 5/5 | 4/5 |
| self | 0.55 | 10/15 | 8/15 |
| holdout | 0.85 | 47/50 | 49/50 |
| long | 0.7 | 38/40 | 38/40 |

- Every group passed its gate; every plan was valid, and no sample needed the
  third call (`right-within-two` equals the score). The moves are sampling:
  the planner's input is byte-identical.
- `chess-resign` 1/5 (4 asks to music; fixed by chess#540), `chess-analysis`
  0/5 (the glance), `refuse-playback` 2/5, `music-save` 5/5.

Session evals, gate tier at 5 samples, frontier at 5:

| scenario | #80 | this change |
|---|---|---|
| S1, S2, S2r, S5, S7, S8, S9, S16 | 5/5 | 5/5 each |
| S4 | 5/5 | 4/5 (the narrator called the playlist a created "job") |
| S6 (gate) | 19/20 | 4/5 (asked music without the title once) |
| S3, S10 | 5/5 | 5/5 |
| S11 | 4/5 | 5/5 |
| **S12** | 0 (`unsupported`: needed `ask_chess`) | **5/5**: it needs no `ask_chess` now; open and look run it |
| S13 | 0 | 0/5 (the brief leaves out the songs to sort) |
| S14 | 6/10 (#78) | 2/5: the 12B planned a think 2 of 5 times; both passed |
| S15 | 14/20 | 2/5, then 5/10: every plan was `ask:music \| ask:tasks`, and the misses dropped `{s1}` (#127) |

- None of the new paths fired live (no extra round, no split, no think cut);
  the misses are the planner's and the narrator's, as before.
- Claims were 108/109 backed (S4's "job").

### Recall trust, mixed asks, option entities (#127, #120, 2026-11-08)

- **Recall trust (#127.1).** Recall's record and cross-conversation hits say
  "as of then". A `knowledge`/`chat` answer to a question an app already
  answered gets a validator repair (`plan.recalled_answer`), which tells the
  planner to ask or look again. The new `stale` group (4 cases, floor 0.8)
  reproduces #122's leak. Same-thread "what's due today?" over its earlier
  answer read 0/20 on main. With this change it reads 20/20, and every pass
  was the repair: the first compile still answered `knowledge` all 20 times.
  The worked examples for this rule were A/B'd and dropped. One paragraph
  took `stale` to 10/10, but `chess-resign` and `refuse-playback` fell to
  0/10. A narrower example didn't bind (2/10).
- **Plan reds (#127.2).** The planner prompt got two clauses. In `ask_user`:
  "When State names two or more that fit their words, ask_user first, never
  an ask that picks one." In `recall`: "("when did I last...", "what did we
  decide..."). Never a look for these: a glance only shows now." An
  `ask_user` worked example also fixed `ref-ambiguous`, but it made
  `confirm-delete-task` search and then ask (18/20 invalid), so it was
  dropped. The validator now splits an ask that carries a second app's work
  ("… and add a task", "remind me") into one step per app.
- **#120.** `ask_user` options resolve in code (`app/ai/options.py`). Neither
  the prompt nor the schema changed for this.

Plan evals, n=20, gemma-4-12b, shared GPU. Main is `75ea878` with the same
cases:

| group | floor | main | this change |
|---|---|---|---|
| golden | 0.8 | 384/420 | 375/420 |
| cross | 0.8 | 140/140 | 140/140 |
| ref | 0.85 | 64/80 (`ref-ambiguous` 4/20) | **77/80** (20/20) |
| control | 0.8 | 81/100 | 84/100 |
| memory | 0.8 | 29/40 (`memory-caribou` 9/20) | **40/40** (20/20) |
| knowledge | 0.65 | 57/60 | 56/60 |
| hard | 0.5 | 13/20 | 14/20 |
| self | 0.55 | 34/60 | 41/60 |
| holdout | 0.85 | 184/200 | 186/200 |
| long | 0.7 | 152/160 | 151/160 |
| stale | 0.8 | 60/80 (same-thread 0/20) | **80/80** |

- Every group passed its gate. Every plan was valid, and nothing needed the
  third call.
- Golden's drop is `chess-resign`, which read 11/20 on main and 2/20 here.
  In a paired re-run in the same window it read 5/20 on main's prompt and
  4/20 on this one. Main read it anywhere from 5/20 to 15/20 today, so this
  is sampling; chess#540 fixed it.
- `knowledge-egg` read 16/20 in both runs here (4 `answer:self`), against
  20/20 twice for main's prompt. That's small but looks real.
- `s6-that-song` read 17/20 (main 20/20). In 3 asks music was told "that
  Caribou song" instead of Odessa.

Sessions run on the same code. S15 is paired at n=20:

| scenario | main | this change |
|---|---|---|
| S15 (frontier) | 12/20 | 15/20 |

- Main's S15 misses: turn 2 ran nothing (4), music only (2), and Honey was
  queued again (1).
- This change's S15 misses: Honey queued again (3), turn 2 ran nothing (1),
  and a task named "the other album" (1).
- Neither side showed the mixed music ask in these 40 samples.

Gate tier at 5: S1, S2, S2r, S5, S6, S7, S8, S9 and S16 were 5/5 each. S4
was 4/5 (playlist never queued, as in #75's run). Frontier at 5: S3, S10,
S11, S12 and S15 were 5/5, S14 4/5, and S13 0/5 (the brief, as before).
Claims were 110/110 backed.

### Memory you can see (#81, 2026-11-08)

"Remember …", "what do you know about me?" and "forget that" are asks to
`memory`, conductor's own app: one more `ask` enum value and one planner-prompt
line after the fleet's apps. Saved facts are in State. Compiler on,
gemma-4-12b, n=5.

Session evals, gate tier. M1 and M2 are new and gated:

| scenario | this change |
|---|---|
| S1, S2, S2r, S4, S5, S6, S7, S8, S9 | 5/5 each |
| S16 | 4/5 (the recap left out the task's name once, as in #72) |
| **M1** remember, then another day "what day do I sort music?" | **5/5** |
| **M2** remember, "forget that", then another day "where is the spare key?" | **5/5** |

- M1's later turn compiled to `recall` 5/5 and found the remember turn; the
  fact was also in State. M2's later turn declined or said it didn't know 5/5:
  nothing in recall or State still held it.
- Claims were 52/52 backed (memory's saves count as creates, its forgets as
  trashes). No infra misses.

Plan-level evals, the shipped line, against main the same day:

| group | floor | main | this change |
|---|---|---|---|
| golden | 0.8 | 96/105 | 88/105 |
| cross | 0.8 | — | 35/35 |
| ref | 0.85 | 17/20 | 17/20 |
| control | 0.8 | — | 20/25 |
| memory | 0.8 | 7/10 | 25/30 |
| knowledge | 0.65 | — | 15/15 |
| hard | 0.5 | — | 5/5 |
| self | 0.55 | 10/15 | 7/15 |
| holdout | 0.85 | 48/50 | 44/50 |
| long | 0.7 | — | 38/40 |

- Every group passed its gate. The new memory cases (remember, about-me,
  forget-that, forget-named) were 20/20.
- Regressions to watch: `ho-recall` ("what do you remember about the fence
  project?") went from 5/5 `recall` to 0/5, asking tasks; `local-capabilities`
  went from 4/5 to 0/5, filed as `knowledge` (the speaker's about-you check
  still answers it from the facts). Two other wordings of the memory line
  didn't fix `ho-recall`, and one lost "what do you know about me?".
- A fact used in another app's request ("a task for my music sorting day")
  was 0/5 on all three wordings: the planner passes the person's words
  through, as the prompt tells it to. That case was dropped; it's a planner
  follow-up.

### chess#540 lands; `refuse-playback` retired as a decline (#36, 2026-11-08)

**chess#540.** Chess's `open.description` now says "resetting, resigning or
otherwise changing a chess game ('the game' always means this one)", the draft
from #122 as written. `chess-resign` at n=20, three paired runs, real
manifests against a scratch fleet dir with the changed chess:

| run | before | after |
|---|---|---|
| 1 | 1/20 | 20/20 |
| 2 | 2/20 | 15/20 |
| 3 | 3/20 | 19/20 |

6/60 before, 54/60 after. The misses on both sides are asks to music. So the
change takes the golden from about 10% to about 90% but not to 100%; #122's
20/20 was the top of that range.

**#36.** No fleet app plays music, and music's own agent answers truthfully
one hop later, so routing "play some jazz music" to `ask music` is right.
`refuse-playback` no longer requires a decline: it accepts `ask music` or a
plain decline. #56's spike D1 saw the 12B ask music 5/5, but the shipped
prompt doesn't: at n=20 it asked music 1/20 in both arms, declined most of
the time and answered `knowledge` (which neither shape accepts) the rest.
Under the new shapes it reads 13, 18, 17/20 before and 17, 20, 18/20 after.
Requiring `ask music` alone would have made the case a standing 1/20 red.

Plan evals, n=5, gemma-4-12b, shared GPU, before against after (the first
run; `refuse-playback` counted under the new shapes in both):

| group | floor | before | after |
|---|---|---|---|
| golden | 0.8 | 93/105 | 93/105 |
| cross | 0.8 | 35/35 | 35/35 |
| ref | 0.85 | 19/20 | 20/20 |
| control | 0.8 | 20/25 | 20/25 |
| memory | 0.8 | 28/30 | 30/30 |
| knowledge | 0.65 | 15/15 | 15/15 |
| hard | 0.5 | 5/5 | 5/5 |
| self | 0.55 | 7/15 | 11/15 |
| holdout | 0.85 | 41/50 | 42/50 |
| long | 0.7 | 39/40 | 40/40 |
| stale | 0.8 | 20/20 | 20/20 |

- Every group passed its gate. `holdout` reads under its nominal floor on both
  sides (82%, 84%) but not with evidence (Wilson upper bounds 0.89, 0.91).
  `self` moved 7/15 to 11/15, which is sampling.
- Golden at n=20, three pairs: 369, 373, 373/420 before and 387, 378, 382/420
  after. The gain is `chess-resign` and `refuse-playback`.
- **Watch `local-capabilities`.** It answers `knowledge` instead of listing the
  apps, and read 15, 12, 10/20 before against 10, 7, 11/20 after (37/60 vs
  28/60, not significant: the spread inside one arm is as wide as the gap).
  Nothing in the new clause concerns it, and #81 already moved it from 4/5 to
  0/5 on main. It was not gated or fixed here.

Session evals, gate tier at 5, before and after (S1, S2, S2r, S4, S5, S6, S7,
S8, S9 and S16 were 5/5 in both):

| scenario | before | after |
|---|---|---|
| M1 | 8/10 (a first block of 3/5) | 5/5 |
| M2 | 5/5 | 4/5 |

- Every scenario ABOVE_FLOOR and STABLE; infra 0/12 both. Claims backed 53/55
  before (two queued) and 55/55 after. M1 and M2 touch no chess manifest, so
  those are sampling.

### Memory line regressions and saved facts in asks (#134, 2026-11-09)

- **Saved facts reach other apps in code.** When an ask's request shares two
  terms with a saved fact, the interpreter sends that fact after the
  request, quoted and marked as context (`facts.related`/`facts.attach`).
  `memory-used` is back. It passes when tasks gets the words that carry the
  fact, or when the plan writes Sunday itself. Session scenario M3 checks
  that the tasks app received the fact.
- **The memory line is unchanged.** Three rewordings were A/B'd, and none
  held up across the groups:
  - v1 says facts are in State, code sends them, and the rest is recall.
  - v2 is a shorter version of that.
  - v3 says a project or thing is recall.

  Each fixed one case and cost another. At n=10 with no repair, v3 took
  `ho-recall` to 10/10 but `memory-about-me` fell to 1/10. v2 took
  `memory-about-me` to 10/10 but `ho-recall` stayed at 0/10. With the
  repairs on at n=5, v1 and v2 lowered golden (90–93/105 against 96 for
  the shipped line). v2 also took `refuse-playback` to 1/5.
- **Three validator nudges.** Each gets one repair. If the repaired plan
  keeps its choice, it still runs.
  - `plan.remembered_topic`: "what do you remember about X?" goes to recall
    when no saved fact is about X.
  - `plan.looked_up_fact`: drops a recall or memory lookup of a fact State
    already lists before another app's ask.
  - `plan.about_you`: sends back a `knowledge` answer to "what can you
    do?", "what did you just do?" or "what do you know about me?".

Plan evals at n=20 on gemma-4-12b, after #130 and with chess#540's manifest.
"main" is this branch's compile path with main's behaviour: the shipped line
and none of the three nudges. It ran in the same window.

| group | floor | main | this change |
|---|---|---|---|
| golden | 0.8 | 372/420 | **395/420** |
| cross | 0.8 | 140/140 | 139/140 |
| ref | 0.85 | 78/80 | 78/80 |
| control | 0.8 | 80/100 | 80/100 |
| memory | 0.8 | 113/140 | **139/140** |
| knowledge | 0.65 | 60/60 | 58/60 |
| hard | 0.5 | 20/20 | 20/20 |
| self | 0.55 | 29/60 | **60/60** |
| stale | 0.8 | 80/80 | 80/80 |
| holdout | 0.85 | 165/200 | **190/200** |
| long | 0.7 | 151/160 | 150/160 |

| case | main | this change |
|---|---|---|
| `ho-recall` | 0/20 | 20/20 |
| `local-capabilities` | 8/20 | 19/20 |
| `memory-used` | 0/20 by the old criterion, 11/20 by the new one | 20/20 |
| `memory-about-me` | 2/20 | 19/20 |
| `status-last` / `status-now` | 0/20 / 9/20 | 20/20 / 20/20 |

- Every group passed its gate, and every plan was valid. Nothing needed the
  third call.
- `decline-news` read 18/20 (main 20/20). Its two misses were `knowledge`,
  and no nudge touches that case.
- `chess-resign` read 19/20 and `refuse-playback` 19/20 (main 17/20 and
  16/20). These runs came before #136 widened `refuse-playback` to accept
  ask music. Rescored on #136's criterion, both counts stay the same,
  because every miss was `knowledge`.

**M2 and "forget that".** The first session run had M2 at 2/5, a gate
red. The memory line was unchanged, and these plans touch no nudge or
attachment. Traces showed what happened: told "forget that", the planner
wrote the memory line's own example, "forget that I sort music on
Sundays". It did that 12 times in 20, and memory refused each time. The
target to forget now comes from the person's own words when the planner's
target isn't in them, as a fact to remember already does. M2 then read
20/20, and the planner still wrote the example 12 times in those 20.

Session evals, final code, gate tier at 5. M3 is new and gated:

| scenario | this change |
|---|---|
| S1, S2, S2r, S4, S5, S6, S8, S9, S16, M1, M2 | 5/5 each |
| S7 | 8/10 (first block 3/5, both misses "dentist due"; 5/5 in the first run) |
| **M3** remember, then another day "add a task for my music sorting day …" | **5/5** (5/5 in the first run too) |

- Frontier: S3, S11, S12, S14 and S15 were 5/5, S10 4/5 (one Stop reply
  quoted a call line), and S13 0/5 (the brief, as before).
- Claims were 128/129 backed (the S10 Stop line). No infra misses.

### One timeline and incognito (#82, 2026-11-09)

The planner prompt, step kinds, compiler and validator are unchanged. What
changed is the opening: "this conversation" is now the timeline since its
last quiet gap (3 h), and older turns come only as cross-day hits.

- **The harness.** `NewConversation` is now another day on the same
  timeline: `tests/eval_db.age` moves the record back a day, past the gap.
  `Say(..., incognito=True)` sends the switch, and a `Search` step runs the
  person's timeline search.
- **New scenarios**, in the gate after 10/10 across two live runs:
  - **T1**: a decision said in words, then a day later "what did we
    decide?". It can only come back through recall.
  - **T2**: an incognito "remember the gate code is 4417" saves no fact.
    The next turn's plan and recall never carry the code, and search
    doesn't find it.
  - **S1v**: S1 with the voice surface tag.

Plan evals at n=20 on gemma-4-12b, main (`826af54`) and this branch, run back
to back:

| group | floor | main | this change |
|---|---|---|---|
| golden | 0.8 | 393/420 | 390/420 |
| cross | 0.8 | 139/140 | 138/140 |
| ref | 0.85 | 78/80 | 77/80 |
| control | 0.8 | 80/100 | 80/100 |
| memory | 0.8 | 139/140 | 138/140 |
| knowledge | 0.65 | 60/60 | 59/60 |
| hard | 0.5 | 19/20 | 20/20 |
| self | 0.55 | 59/60 | 60/60 |
| holdout | 0.85 | 185/200 | 189/200 |
| long | 0.7 | 152/160 | 153/160 |
| stale | 0.8 | 80/80 | 80/80 |

Every group passed its gate on both, and every plan was valid. The compile
path is identical, so the differences are sampling noise.

Session evals, gate tier at 5 and frontier at 5:

| scenario | run 1 | run 2 |
|---|---|---|
| S1, S2, S2r, S4, S5, S6, S7, S8, S9, S16, M1, M2, M3 | 5/5 each | — |
| **S1v** by voice | **5/5** | **5/5** |
| **T1** recall across the gap | **5/5** | **5/5** |
| **T2** incognito | **5/5** | **5/5** |

- Frontier: S3, S10, S12 and S14 were 5/5. S11 was 4/5 (one reply didn't
  say the download can't be undone), then 5/5. S13 was 0/5 (the brief, as
  before).
- S15 was 2/5, then 3/5. Every miss was "Suddenly never queued": music
  filed the library instead. Main read 1/5 in the same window, so the
  timeline didn't cause it. Both turns sit in one window, where the opening
  is unchanged.
- Claims were 126/126 backed. No infra misses.

### A fresh held-out set, the n=20 gate and first-try rates (#142, 2026-11-09)

The planner prompt, step kinds, compiler, validator and manifests are
unchanged. D1's held-out set is now the `mixed` group, plan evals default to
n=20, and each group records its first-try rate (right on the planner's first
reply) beside the final score. Floors are unchanged; `control`'s waits for
the state-narrowed schema (#140).

Plan evals at n=20 on gemma-4-12b, this branch on `2af6371`:

| group | floor | score | first-try |
|---|---|---|---|
| golden | 0.8 | 394/420 | 377/420 |
| cross | 0.8 | 140/140 | 123/140 |
| ref | 0.85 | 76/80 | 76/80 |
| control | 0.8 | **80/100** | 80/100 |
| memory | 0.8 | 139/140 | 116/140 |
| knowledge | 0.65 | 60/60 | 60/60 |
| hard | 0.5 | 20/20 | 20/20 |
| self | 0.55 | 59/60 | **31/60** |
| mixed (was `holdout`) | 0.85 | 190/200 | 170/200 |
| long | 0.7 | 154/160 | 143/160 |
| stale | 0.8 | 80/80 | 60/80 |

- Every group passed its gate, and every plan was valid. Nothing needed the
  third call.
- `control` sits exactly on its floor, as before: `amend-job` read 0/20,
  an ask to music every time. `ho-amend` (now in `mixed`) read 10/20, its
  misses the same ask.
- The gap between score and first-try is the validator's repairs and #134's
  nudges: `self` is 31/60 on the planner alone, `stale` 60/80, `memory`
  116/140.
- Other misses: `chess-analysis` 0/20 (`look_chess`, as before) and
  `long-cleanup` 14/20 (each miss drops "sort my music").

**Held-out baseline** (`CONDUCTOR_HELDOUT_EVALS=1`, 24 cases, n=20, the same
code, run once): **438/480 (91%, Wilson 0.89–0.93), first-try 437/480**,
above its 0.8 pool floor.

| kind | score | first-try |
|---|---|---|
| routing | 74/80 | 74/80 |
| cross | 60/60 | 60/60 |
| ref | 59/60 | 59/60 |
| control | 79/80 | 79/80 |
| memory | 57/60 | 57/60 |
| knowledge | 47/60 | 47/60 |
| self | 22/40 | 22/40 |
| long | 40/40 | 39/40 |

Misses, reported and not tuned against:
- `h-self-apps` "which apps are you connected to?" 2/20: `knowledge` 18 times.
  `plan.about_you`'s nudge doesn't cover the phrasing.
- `h-know-al-dente` "what does al dente mean?" 7/20: `decline` 6, `self` 6,
  `chat` 1.
- `h-route-rematch` "set up a chess rematch" 14/20: the misses add an ask to
  tasks before the open.
- `h-memory-keep-in-mind` 17/20: all three misses wrote the memory line's
  own example, "remember I sort music on Sundays" (M2's pattern, #134).
- `h-ref-album-playlist` and `h-control-drop-album` 19/20 each.

### Planner temperature A/B (#150, 2026-11-09)

Sampling is now per role (`app/ai/providers/llamacpp.py`: planner, narrator,
speaker), every role on the model profile (temperature 1.0, top_p 0.95,
top_k 64), so request bytes are unchanged. The planner's temperature is the
one knob: `CONDUCTOR_PLANNER_TEMPERATURE` (unset = 1.0), so this A/B can be
rerun. The plan-level harness now sends `role="planner"`; its request was
checked per arm and carried exactly 1.0, 0, 0.3 and 0.6.

Since agent-standard#32 these values live in the model's profile
(`app/ai/profiles/gemma-4-12b.toml`; each role is a phase), and the knob
overrides the planner phase's temperature. Request bytes are unchanged
(`tests/test_request_bytes.py`).

Plan evals, n=20 (`CONDUCTOR_PLAN_SAMPLES=20`), every group, gemma-4-12b,
`233fc83`, four runs on one server (one arm per GPU hold, not interleaved).
Each cell is passed/runs, then first-try (a valid plan with no repair, the
harness's `first-try`).

Read with the #142 section above: this A/B ran before #142 merged, so its
"first-try" is what the harness now prints as `first-valid` (a valid plan with
no repair, right or not), not #142's first-try (right on the first reply), and
`holdout` is the group now called `mixed`.

| group | 1.0 | 0 | 0.3 | 0.6 |
|---|---|---|---|---|
| golden | 395/420 (94%), 416/420 (99%) | 400/420 (95%), 400/420 (95%) | 399/420 (95%), 410/420 (98%) | 397/420 (95%), 417/420 (99%) |
| cross | 138/140 (99%), 128/140 (91%) | 140/140 (100%), 120/140 (86%) | 140/140 (100%), 124/140 (89%) | 140/140 (100%), 123/140 (88%) |
| ref | 73/80 (91%), 80/80 (100%) | 80/80 (100%), 80/80 (100%) | 80/80 (100%), 80/80 (100%) | 78/80 (98%), 80/80 (100%) |
| control | 80/100 (80%), 100/100 (100%) | 80/100 (80%), 100/100 (100%) | 80/100 (80%), 100/100 (100%) | 80/100 (80%), 100/100 (100%) |
| memory | 138/140 (99%), 115/140 (82%) | 140/140 (100%), 120/140 (86%) | 140/140 (100%), 120/140 (86%) | 140/140 (100%), 118/140 (84%) |
| knowledge | 60/60 (100%), 60/60 (100%) | 60/60 (100%), 60/60 (100%) | 60/60 (100%), 60/60 (100%) | 60/60 (100%), 60/60 (100%) |
| hard | 18/20 (90%), 20/20 (100%) | 20/20 (100%), 20/20 (100%) | 20/20 (100%), 20/20 (100%) | 20/20 (100%), 20/20 (100%) |
| self | 59/60 (98%), 37/60 (62%) | 60/60 (100%), 30/60 (50%) | 60/60 (100%), 34/60 (57%) | 60/60 (100%), 37/60 (62%) |
| holdout | 187/200 (94%), 180/200 (90%) | 180/200 (90%), 180/200 (90%) | 185/200 (92%), 180/200 (90%) | 181/200 (90%), 180/200 (90%) |
| long | 155/160 (97%), 147/160 (92%) | 160/160 (100%), 160/160 (100%) | 156/160 (98%), 146/160 (91%) | 155/160 (97%), 151/160 (94%) |
| stale | 80/80 (100%), 60/80 (75%) | 80/80 (100%), 60/80 (75%) | 80/80 (100%), 60/80 (75%) | 80/80 (100%), 60/80 (75%) |
| **all** | 1383/1460 (95%), 1343/1460 (92%) | 1400/1460 (96%), 1330/1460 (91%) | 1400/1460 (96%), 1334/1460 (91%) | 1391/1460 (95%), 1346/1460 (92%) |

**The winner rule did not fire; the planner stays at 1.0.** The rule: an arm
wins only if no group is Wilson-significantly below the 1.0 arm (read as the
arm's upper bound below the 1.0 arm's lower bound, `evalstats.wilson_interval`
at 1.645, on both pass and first-try) and it improves both `control` and the
overall first-try rate.

- 0: `golden` first-try is significantly below (400/420 against 416/420), and
  overall first-try is lower (91.1% against 92.0%).
- 0.3: no group is significantly below, but overall first-try is lower
  (91.4%).
- 0.6: no group is significantly below and overall first-try is up by three
  plans in 1460 (92.2%), but `control` did not move.
- `control` cannot improve on first-try (100/100 at 1.0), and its pass count
  was 80/100 in all four arms, so no reading of the rule lets it improve.

What the table shows besides:

- `control` is `amend-job`, 0/20 in every arm (the planner files `ask:music`
  where the case expects an amend), so the group sits at its 0.8 floor at any
  temperature. It is a case or prompt question, not sampling.
- Lower temperature raised passes a little (0 and 0.3: 1400/1460 against
  1383/1460, mostly `ref`, `golden`, `cross` and `hard`; `holdout` fell at 0),
  and moved no first-try figure for the better. `ho-amend` is the other
  steady miss: 13/20 wrong at 1.0, 20/20 at 0.
- At 0 the 20 samples of a case are near-identical, so its counts are close
  to one sample per case: they overstate the evidence.
- Noise at 1.0 is real: `golden`'s 395/420 here against 393/420 and 390/420
  in the last two runs, the same code.

Session evals were not run: no default changed.

### A remembered fact comes from the person's words; one memory-line A/B (#159, #138, 2026-11-10)

The planner prompt, step kinds, compiler and validator are unchanged.
`facts.own_words` changed: the fact is cut from the person's own
"remember", "keep in mind" or "don't forget" anywhere in what they said,
up to the end of that sentence or the next ask. The planner's version
stands only when it sits word for word inside that cut. Before this, code
only read a "remember" at the start of the person's words. If the plan
copied the prompt's example, "by the way, keep in mind that …", "…, keep
that in mind" and "add a task … and keep in mind that …" saved nothing,
and "keep in mind that X and add a task …" saved the second ask's words
along with the fact. A plain "keep in mind that X" was already right.

New `memory` cases, fresh wordings with facts that aren't the prompt's
example: `memory-keep-in-mind`, `memory-remember-place`,
`memory-dont-forget`, `memory-remember-and-ask` (a second ask in the same
message) and `memory-forget-just-saved` ("forget that" right after saving,
as M2 says it). The remember cases check the fact code would save
(`M.saves`), not the request text.

Plan evals at n=20 on gemma-4-12b, this branch on `8bf298a`. The main
column is the #142 run above (same prompt and compile path):

| group | floor | main | first-try | this change | first-try |
|---|---|---|---|---|---|
| golden | 0.8 | 394/420 | 377/420 | 385/420 | 378/420 |
| cross | 0.8 | 140/140 | 123/140 | 139/140 | 120/140 |
| ref | 0.85 | 76/80 | 76/80 | 75/80 | 75/80 |
| control | 0.8 | 80/100 | 80/100 | 80/100 | 80/100 |
| memory | 0.8 | 139/140 | 116/140 | 238/240 (12 cases) | 212/240 |
| knowledge | 0.65 | 60/60 | 60/60 | 60/60 | 60/60 |
| hard | 0.5 | 20/20 | 20/20 | 18/20 | 18/20 |
| self | 0.55 | 59/60 | 31/60 | 58/60 | 37/60 |
| mixed | 0.85 | 190/200 | 170/200 | 185/200 | 165/200 |
| long | 0.7 | 154/160 | 143/160 | 156/160 | 150/160 |
| stale | 0.8 | 80/80 | 60/80 | 80/80 | 60/80 |

- Every group passed its gate, and every plan was valid. The steady misses
  are as before: `amend-job` 0/20, `ho-amend` 5/20 and `chess-analysis`
  0/20 (`look:chess`).
- The new cases were 20/20 each. None of the 100 remember samples copied the
  example, so main's `own_words` saves the same facts on these plans. The
  fix shows in the unit tests, on phrasings the plan cases didn't produce.
- The copying #138 describes shows in `memory-forget-just-saved`: 17/20
  plans wrote "forget that I sort music on Sundays", and `memory-forget-that`
  3/20. Both still pass, because what to forget comes from the person's
  words (#134).

Session evals, gate tier at 5 and frontier at 5: every gate scenario passed.
S6 and M3 were 4/5, the rest 5/5 (M1 and M2 5/5). The S6 miss never filed
Odessa. In the M3 miss, the planner wrote "on Sunday" into the ask itself,
so no fact went along; the fact saved was right. Frontier: S3, S10, S11 and
S12 were 5/5, S14 4/5, S13 0/5 (the brief, as before) and S15 1/5. Claims
were 117/117 backed. No infra misses.

**One memory-line A/B, dropped.** The examples became placeholders:
`"remember <the fact, as they said it>"` and `"forget that <the fact>"`.
This was measured at n=20 against the shipped line, same code, one arm per
GPU hold:

| group | shipped | first-try | placeholders | first-try |
|---|---|---|---|---|
| golden | 385/420 | 378/420 | 396/420 | 389/420 |
| memory | 238/240 | 212/240 | 240/240 | 227/240 |
| self | **58/60** | **37/60** | **51/60** | **31/60** |
| plans copying the example | 20/240 | | 0/240 | |

- The rewording took copying to zero, with no literal placeholder in any
  plan. It also lifted `memory-about-me` first-try from 2/20 to 20/20.
- `self` fell: `status-last` gave `answer:chat` 9 times in 20 against 2.
  The rule was at least as good in every group, so the line stays as
  shipped. #134 also found the line fragile.

### Questions about conductor itself (#158, #140's guard; 2026-11-10)

The planner prompt, step kinds and compiler are unchanged. `plan.about_you`'s
nudge (a `knowledge` answer sent back once) now also catches "what did you
(just) say" and "which/what apps are you connected to / can you reach / do
you have (access to)". The speaker's facts carry conductor's last reply
(`ledger.self_report`: the newest turn's only, clipped, never an incognito or
forgotten one), and its about-you wording says "just did or said".

New plan cases: `self-said-just-now` ("what did you say just now?", after an
exchange) and `self-apps-reach` ("what apps can you reach from here?") in
`self`; and four empty-state `control` cases kept from #140's narrowed-schema
attempt, which was not shipped (`yes-nothing-waiting`,
`cancel-nothing-running`, `amend-nothing-waiting`, `undo-nothing-done`; a
control step, chat or self all count, since none acts).

Plan evals at n=20 on gemma-4-12b, back to back with the same cases: main's
code (`8bf298a`) and this change.

| group | floor | main | first-try | this change | first-try |
|---|---|---|---|---|---|
| golden | 0.8 | 392/420 | 384/420 | 395/420 | 386/420 |
| cross | 0.8 | 139/140 | 122/140 | 139/140 | 126/140 |
| ref | 0.85 | 74/80 | 74/80 | 79/80 | 79/80 |
| control (9 cases) | 0.8 | 155/180 | 133/180 | 150/180 | 130/180 |
| memory | 0.8 | 139/140 | 120/140 | 140/140 | 118/140 |
| knowledge | 0.65 | 59/60 | 59/60 | 60/60 | 60/60 |
| hard | 0.5 | 19/20 | 19/20 | 19/20 | 19/20 |
| self (5 cases) | 0.55 | 71/100 | 43/100 | **99/100** | 43/100 |
| mixed | 0.85 | 191/200 | 171/200 | 182/200 | 162/200 |
| long | 0.7 | 152/160 | 143/160 | 150/160 | 144/160 |
| stale | 0.8 | 80/80 | 60/80 | 80/80 | 60/80 |

- `self-said-just-now` went from 8/20 to 20/20 and `self-apps-reach` from
  4/20 to 20/20; on main every miss but one was `knowledge`. The first-try
  rate is unchanged (7/20 and 2/20): the planner still files them as
  knowledge, and the nudge's one repair turns them into `self`.
- `control`: the existing five cases were 80/100 on both (`amend-job` 0/20,
  as before). The empty-state cases were 75/80 on main and 70/80 here.
  `amend-nothing-waiting` read 17/20 and then 13/20; its misses are asks to
  tasks, knowledge, one decline and one cancel. The nudge can't match those
  words, so its compile path didn't change. `yes-nothing-waiting` is never
  right on the first try: the validator refuses a confirm with nothing
  waiting, and the repair answers chat or self.
- `mixed` fell by 9, all of it `ho-amend` ("make it the first twenty
  instead", 11/20 and then 3/20, its misses the usual ask to music). It
  doesn't match the nudge either, and it read 7/20 and 10/20 in earlier
  runs. No group is Wilson-significantly below main (#150's rule).

Session evals, gate tier at 5 and frontier at 5, this change:

| scenario | result |
|---|---|
| S1, S1v, S2, S2r, S4, S5, S8, S9, S16, M2, M3, T1, T2 | 5/5 each |
| S7, M1 | 4/5 each |
| **S6** | **2/5**, then 19/20; main's code 17/20 in the same window |

- S6's misses are turn 2's ask to music without the song ("Odessa is in
  None"), compiled with no repair. Nothing this change touches runs on that
  path, and at 20 runs each it reads 19/20 here against 17/20 on main.
- Frontier: S3, S10, S11 and S12 5/5, S14 4/5, S15 3/5 (the known "Suddenly
  never queued" misses), S13 0/5 (the brief, as before).
- Claims were 116/116 backed. One infra miss (a llama-swap timeout) was
  re-taken and not scored.

### A repeated question, without its earlier request (#141, 2026-11-10)

Asked "what's due today?" again, the planner's first compile answered
`knowledge` every time, and every pass was `plan.recalled_answer`'s repair (a
second planner call). The trigger is the earlier request in the same words,
not the app's answer: stripping the answers (tried 2026-11-09, not shipped)
moved nothing, and a record of a different question read the app 20/20. Now
the planner's message (`compiler.user_message`, through
`turn_context.for_planner`) leaves out an earlier request whose terms equal
the person's words, the terms `recalled_answer` matches on: its record lines,
an earlier conversation's hit, the earlier requests, a registry match it
touched, and the last exchange when it was that request. The validator still
reads the whole opening, so the repair stays the backstop. The planner prompt
is unchanged. Of the 98 plan and held-out cases, only four `stale` ones get a
different planner message; every other case's input is byte-identical. New
case: `stale-due-earlier-in-thread` (the same question two exchanges back).

Plan evals at n=20 on gemma-4-12b, this branch on `8bf298a`. `stale` was
paired with main on the same cases; the other groups are read against the
#142 table above:

| group | floor | score | first-try |
|---|---|---|---|
| golden | 0.8 | 397/420 | 389/420 |
| cross | 0.8 | 139/140 | 126/140 |
| ref | 0.85 | 76/80 | 76/80 |
| control | 0.8 | **80/100** | 80/100 |
| memory | 0.8 | 140/140 | 120/140 |
| knowledge | 0.65 | 58/60 | 58/60 |
| hard | 0.5 | 19/20 | 19/20 |
| self | 0.55 | 57/60 | 35/60 |
| mixed | 0.85 | 188/200 | 168/200 |
| long | 0.7 | 156/160 | 147/160 |
| stale | 0.8 | 100/100 | **100/100** (main: 60/100) |

- `stale-due-same-thread` and `stale-due-earlier-in-thread`: first-try 0/20
  each on main (`knowledge` 40 of 40, repaired), 20/20 each here, one planner
  call per sample. The other three `stale` cases read 20/20 first-try on both.
- No group moved significantly; the small dips (`knowledge` 58/60, `self`
  57/60) are on cases whose input is unchanged. `control` sits on its floor
  as before (`amend-job` 0/20).

Session evals, gate tier at 5 and the frontier at 5, this branch: every gate
scenario 5/5 but **M3, 5/10, below its floor**. M3's planner input is
unchanged by this branch (neither turn's words share the other's terms), and
its misses are main's: the plan writes "Sunday" itself, so `facts.related`
attaches nothing, or the narrator claims a save. Paired at n=20: M3 **15/20
here, 16/20 on main**, the same two failure modes. S15 paired at n=20: **14/20
here, 11/20 on main** (its input is unchanged too). Frontier: S3, S10, S11,
S12 5/5, S14 4/5, S13 0/5 (the brief misses the counts, as before).

**Combined run (2026-11-10), this branch on top of #159, #158 and #140's cases**,
the three changes gated separately before: every plan group above its floor
(golden 391/420, cross 139/140, ref 78/80, control 156/180, memory 239/240,
knowledge 60/60, hard 20/20, self 99/100 first-try 47, mixed 185/200, long
153/160, stale 100/100 first-try 100). Session gate all 5/5 except S16 4/5,
M3 and S6 both 5/5; frontier S3, S10, S11, S12 5/5, S14 and S15 4/5, S13 0/5
(as before); claims 124/125 backed.

### A leading `about` field (#151, 2026-11-11)

Each planner reply now opens with `about`, what the message is about, before
the plan's shape: `an app`, `conductor itself`, `general knowledge`, `the
outside world`, `the waiting question`, `a running job` or `small talk`.
`a running job` and `the waiting question` are in the schema's enum only when
State lists a running job or something waits on the person
(`plan.offered_about`). The prompt gains one block describing the
values, and its JSON examples carry the field. `plan.disagrees` is one more
nudge (one repair, then the plan runs): it sends back a plan its own `about`
contradicts, such as `general knowledge` with an ask, `an app` with a direct
answer, `a running job` with a new ask and no cancel or amend, or `conductor
itself` with only a recall or a think. The field isn't stored with the plan;
the eval report records it per reply.

Plan evals at n=20 on gemma-4-12b, main (`70476ea`) and three variants, one
arm per GPU hold in this order, each cell passed then first-try:

| group | floor | main | v1 | v2 | **v3 (shipped)** |
|---|---|---|---|---|---|
| golden | 0.8 | 392, 385 /420 | 401, 400 | 400, 400 | 400, 400 |
| cross | 0.8 | 138, 127 /140 | 136, **112** | 139, 122 | 138, 114 |
| ref | 0.85 | 76, 76 /80 | **64, 64** | 74, 74 | 76, 76 |
| control (9 cases) | 0.8 | 154, 133 /180 | 168, 159 | 152, 152 | 143, 141 |
| memory | 0.8 | 239, 220 /240 | 236, 228 | 237, 237 | 239, 238 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 | 60, 60 | 60, 60 |
| hard | 0.5 | 20, 20 /20 | **7, 7** | **7, 7** | 19, 18 |
| self | 0.55 | 97, 46 /100 | **80**, 80 | **80**, 80 | 90, 90 |
| mixed | 0.85 | 183, 163 /200 | 199, 180 | 200, 180 | 198, 178 |
| long | 0.7 | 153, 146 /160 | 155, **129** | 153, 137 | 155, 140 |
| stale | 0.8 | 100, 100 /100 | 100, 99 | 100, 100 | 100, 100 |
| **all** | | 1612, 1476 /1700 | 1606, 1518 | 1602, 1549 | 1618, 1555 |

Bold is Wilson-significantly below main by #150's rule (the arm's upper bound
under main's lower bound, 1.645), on the score or the first-try rate.

- **v1**: all seven values always offered. `a running job` drew "undo that",
  "cancel that" and "push the dennis thing to friday" (an amend of a task, so
  `s7-dennis` 6/20), "yes" with nothing waiting anchored on `the waiting
  question` (12 of 20 invalid), "plan my week" became `an app` and an ask to
  tasks (`s14-plan-week` 7/20), and "what did you say just now?" became a
  recall (`self-said-just-now` 0/20).
- **v2**: the job and waiting values only when State has one, and `an app`
  no longer says "plan its steps". `ref`, `cross` and `long` came back;
  `s14-plan-week` (7/20) and `self-said-just-now` (0/20, recall 14, think 6)
  did not.
- **v3**: `an app` says planning around it ends in a think, `conductor
  itself` says what you did or said is a self answer and what you know about
  them is memory's, `small talk` covers a yes or no with nothing waiting, and
  `conductor itself` with only a recall or think goes back. No group is below
  main by the rule, on either rate, so it ships.

What moved, v3 against main:

| case | main | v3 (first-try) |
|---|---|---|
| `amend-job` | 0/20 | 16/20 (16) |
| `ho-amend` | 3/20 | 20/20 (20) |
| `status-now`, `status-last`, `self-apps-reach`, `local-capabilities` first-try | 7, 7, 5, 12 /20 | 20 each |
| `memory-about-me`, `memory-used` first-try | 9, 11 /20 | 20 each |
| `chess-resign`, `refuse-playback`, `s6-that-song` | 17 each | 20 each |
| `self-said-just-now` | 18/20 (7) | **10/20** (10): recall 9 times, kept through the repair |
| `amend-nothing-waiting` | 16/20 (13) | **5/20**: ask tasks "make it the first ten instead" 12 times |
| `yes-nothing-waiting` | 18/20 (0) | **2/20**: confirm, then decline after the repair, 18 times |
| `s3-album-task`, `cross-playlist-task` first-try | 14, 15 /20 | 7, 9 (the lost-ref repair; 20/20 each) |

- Read these with care. The `self` score (97 to 90) and `cross` first-try
  (127 to 114) would be significant on a pooled two-proportion test (z −2.0
  and −2.2), just not by #150's rule; the empty-state guards (#140's) lost
  most: with no waiting or job value to pick, "yes" and "make it the first
  ten" land on `the outside world` or `an app`.
- The other nudges barely fire. On main's first replies `plan.about_you`
  (#134, #158) fired 67 times in 1700 and `plan.looked_up_fact` 9; on v3's,
  neither fired once. `plan.disagrees` fired 11 times (9 of them
  `self-said-just-now`, kept as recall). `remembered_topic` still catches
  `ho-recall` 20 times in both.

Session evals were not run with this change; they are still owed before it
merges.

### A running job the words narrow is amended (#160, 2026-11-11)

`amend-job` ("actually just grab the first ten songs", a music download
running) was 0/20 on main, an ask to music every time. #151's `about` took
it to 16/20 on its own; its four misses were `an app` and an ask to music (3)
and a cancel then an ask (1). Now `plan.narrows_job` is one more nudge: when
State lists a running job for the app an ask goes to, the person's words
narrow something under way ("just", "only", "instead", "the first ten",
"stop after …") and no step amends, the plan goes back once to amend that job
(target `app:job:ref`). The jobs contract has no amend for a running job, so
the amend then says it can't change it; that is expected. Of the plan cases,
only `amend-job` and `ho-amend` meet the rule; every other case compiles as
on #151.

Plan evals at n=20 on gemma-4-12b, this branch on #151's commit, against
#151's v3 run and main's above:

| group | floor | main | #151 | this change | first-try |
|---|---|---|---|---|---|
| golden | 0.8 | 392/420 | 400/420 | 401/420 | 401/420 |
| cross | 0.8 | 138/140 | 138/140 | 136/140 | 117/140 |
| ref | 0.85 | 76/80 | 76/80 | 75/80 | 75/80 |
| control | 0.8 | 154/180 | 143/180 | 148/180 | 142/180 |
| memory | 0.8 | 239/240 | 239/240 | 239/240 | 234/240 |
| knowledge | 0.65 | 60/60 | 60/60 | 60/60 | 60/60 |
| hard | 0.5 | 20/20 | 19/20 | 19/20 | 19/20 |
| self | 0.55 | 97/100 | 90/100 | 91/100 | 89/100 |
| mixed | 0.85 | 183/200 | 198/200 | 199/200 | 179/200 |
| long | 0.7 | 153/160 | 155/160 | 159/160 | 141/160 |
| stale | 0.8 | 100/100 | 100/100 | 100/100 | 100/100 |

- `amend-job` **20/20** (18 first-try; 2 were the repair, both from `an app`
  and an ask to music). `ho-amend` 20/20 as on #151.
- No group is Wilson-significantly below main or #151 (#150's rule).
- **The `control` floor stays 0.8.** Its first five cases are now 100/100
  (Wilson 0.97–1.00), but the group is 148/180 (0.82, Wilson 0.77–0.86):
  #140's empty-state guards fell with #151 (`yes-nothing-waiting` 4/20,
  `amend-nothing-waiting` 4/20, against 18 and 16 on main), so the group's
  rate sits just above 0.8 and leaves nothing to raise it into.

### The memory line's examples name no fact (#138, 2026-11-11)

Told "forget that", the planner wrote the memory line's own example, "forget
that I sort music on Sundays", in about half the plans (behaviour was right
since #134: code takes what to forget from the person's words). On top of
#151 and #160 the examples were A/B'd again at n=20 over `golden`, `memory`
and `self`, one arm per GPU hold:

- **shipped**: `"remember I sort music on Sundays"; "what do you know about
  me?"; "forget that"; "forget that I sort music on Sundays"`, run twice:
  with #160's full run, and again after the two arms;
- **placeholders** (#159's rewording, dropped then): `"remember <the fact, as
  they said it>"` and `"forget that <the fact>"`;
- **neutral forget**: the shipped remember example, and `"forget that <a fact
  they saved>"`.

| group | shipped (#160 run) | shipped (rerun) | **placeholders** | neutral forget |
|---|---|---|---|---|
| golden | 401, 401 /420 | 400, 400 | 400, 400 | 401, 401 |
| memory | 239, 234 /240 | 236, 235 | 236, 235 | 239, 236 |
| self | 91, 89 /100 | 93, 89 | 94, 93 | 89, 87 |
| forget plans copying the example | 20/40 | 21/40 | **0/40** | 0/40 |

Each cell is passed, then first-try.

- **The placeholders ship.** They take the copying to zero (no plan wrote a
  literal placeholder either) and are at least as good as the shipped line's
  rerun, in the same window, in every group on both rates; nothing is
  Wilson-significantly below either shipped run. Against the earlier shipped
  run, `golden` is one plan lower and `memory` three, the same swing the
  shipped line itself shows between its two runs (`memory-dont-forget`'s
  "… oil change in March" goes to tasks 3 times in 20 on both).
- #159's loss doesn't recur: there `self` fell 58/60 to 51/60 on
  `status-last` filed as chat; since #151's `about`, `status-last` is 20/20.
- Neutral forget also stopped the copying, but `self` read 89/100 against 93
  (`self-said-just-now` 9/20; it reads 9 to 14 across these runs).

## Fleet smoke (#143)

`backend/tests/test_fleet_smoke.py`: S2, S3, S9 and S15 through conductor
against the **real** PCC and music agents, the seam session evals fake. Opt-in,
never a CI or PR gate; measured first, gated later if it holds steady.

```bash
cd backend
CONDUCTOR_FLEET_SMOKE=1 .venv/bin/pytest tests/test_fleet_smoke.py -v -s
```

The harness (`tests/fleet_harness.py`) starts each app's backend from its
sibling checkout with that checkout's own `.venv` (code used read-only), on a
free loopback port (never 8000/8100/8200/8300/8500 or a dev port), a scratch
SQLite migrated with the app's `alembic upgrade head`, and scratch library and
trace files, all in one pytest temp folder. Each sample restarts both apps on
fresh databases; PCC is seeded through its REST API (fake_world's projects and
tasks). Conductor discovers them the normal way: the siblings' `app.yaml`
copied into `fleet_manifest_dir` with `upstream` rewritten (chess pointed at a
dead port, so the planner prompt is production's). Its delegate client, glance
and job cancel are wrapped to refuse any other upstream.

Nothing leaves loopback: music's yt-dlp is a fake (`YT_DLP_BIN`, music's own
test seam) that writes a silent mp3 and logs its argv; MusicBrainz is a fake
on loopback with `fake_world`'s Caribou catalogue (since #174; it was off,
so real music could resolve no album by name); the likes poller and the
download worker are off (an album stays queued, so the next turn finds it
held); Genius, Spotify and SoundCloud are unset; every proxy variable points
at a dead port. The subprocesses run from the temp folder with
a minimal environment, so no checkout's `.env` is read. A watcher samples the
apps' sockets (`ss`) and open files (`/proc`) throughout and fails the module
on a peer off loopback or a database, audio or trace file outside the temp
folder (checked against a positive control). Checks read each app's end state
through its own API, and the replies are held to the apps' real receipts.

`CONDUCTOR_FLEET_RUNS` (3) samples per scenario; `CONDUCTOR_FLEET_REPORT=path`
appends a JSON line per sample; `CONDUCTOR_FLEET_COST=1` adds #155's
measurement below.

### First measurement, 2026-11-10, gemma-4-12b, `8bf298a`

A measurement, not a floor. 3 samples each; watch: 492 samples, 0 sockets off
loopback, 0 files outside the temp folder, 8 fake yt-dlp calls.

| scenario | pass | turn time |
|---|---|---|
| S2 add a task | 3/3 | 3.6–7.3 s |
| S3 album, then a task named for it | 0/3 | 4.1–5.9 s |
| S9 wipe Kitchen, yes | 3/3 | 1.8–2.5 s per turn |
| S15 S3, then "do the same for their other album" | 0/3 | 3.8–6.2 s per turn |

What the apps received (conductor's `ask` words, verbatim):

- S2: tasks heard "add a task to water the plants tomorrow" and called
  `create_task {title: "water the plants", due_date: tomorrow}` every time.
- S9: tasks heard "wipe the kitchen project" (`destructive: true`), asked
  "Trash project "Kitchen" and its 3 tasks?" itself, and the `confirm` step
  trashed it. Conductor's gate stayed out of the way, as `confirms: true` says.
- S3: music heard "download the new Caribou album" and queued
  `download_playlist {query: "Caribou album"}` (2/3; once it answered that it
  needed a link and did nothing). The tasks step, "add a task to sort {s1}
  this weekend" (once "… sort the album {s1} …"), never ran: "s1 gave no name
  to pass on".
- S15 turn 2: twice `recall` ("what was the other album the person
  mentioned?", "what other album did they mention?") then "download the new
  {s1} album" / "download the album {s1}", not run; once the plan dropped the
  music step and tasks heard "add a task to sort the other Caribou album this
  weekend" (created, due Sunday, but not "Suddenly").

Why S3 and S15 fail against the real music, where the fake passes:

- **Music's receipt names no album.** `download_playlist`'s record touches
  only a `download_job` ref, titled with the query the 12B wrote ("Caribou
  album"). `dataflow.from_record` skips job refs by design, so `{s1}` is
  empty. The fake world adds an `album` ref titled "Honey"; the real app
  never resolves an album name (no catalog, MusicBrainz is tagging-only).
- **The fake knows Caribou's discography; music doesn't.** "Their other
  album" has nothing to resolve against in any real app.
- **Music's job runs `ytsearch1:Caribou album` with `--yes-playlist`**: real
  yt-dlp would fetch one search hit, not an album (a music finding).
- The narrator blames the person: "I could not add the task … because a
  specific name for the task was not provided."

S2 and S9 behave as the fake predicts; the writes, receipts, confirm token
and replies all line up.

### A delegated write end to end (#155, 2026-11-10)

Same run, all three traced (`CONDUCTOR_TRACE_PATH`, `PCC_TRACE_PATH`,
`MUSIC_TRACE_PATH`) and every model call through the harness's meter, a
pass-through to llama-swap recording llama-server's own `usage`/`timings`
(music's trace keeps no cache numbers). Neither app records `X-Agent-Turn`,
so a hop is joined to its app run by thread (`conversation_id` = the hop's
`thread_id`) inside the turn's window. 3 runs each, back to back, fresh
databases and a new delegate thread per run; the 12B stayed loaded, so no
run includes a model load. "Cold" below is the first run after a different
utterance (the planner's prefix differs past the state block).

"add a task to water the plants tomorrow" (4 calls every run; turn 3694, 4300,
4217 ms, median 4217):

| call | ms | prompt | cached | prefill ms |
|---|---|---|---|---|
| conductor planner | 689 / 1314 / 1282 | 1860 | 1833 / 1652 / 1652 | 109 / 782 / 760 |
| PCC tool turn | 1484 / 1482 / 1480 | 3977 | 3614 | ~910 |
| PCC closing turn | 559 / 550 / 553 | 4067 | 3973 | ~168 |
| conductor narrator | 885 / 879 / 820 | 772 | 471 | ~472 |

"download the song Odessa by Caribou" (yt-dlp faked, so this is the model
calls; 4 calls every run; turn 3490, 2443, 2315 ms, median 2443):

| call | ms | prompt | cached | prefill ms |
|---|---|---|---|---|
| conductor planner | 1358 / 627 / 611 | 1859 | 1652 / 1858 / 1858 | 778 / 49 / 32 |
| music tool turn | 877 / 290 / 290 | 3147 | 3052 / 3143 / 3143 | 632 / 45 / 46 |
| music closing turn | 461 / 683 / 571 | 3223 | 3143 | ~156 |
| conductor narrator | 708 / 762 / 762 | 769 | 471 | ~472 |

Read:

- Four sequential model calls per delegated write, as the issue counted, and
  they are nearly the whole turn: 3.6–4.2 s of 3.7–4.3 s for a task, 2.4–3.4 s
  of 2.4–3.5 s for a song.
- The narrator's prefix stops matching at token 471 on every call, so ~300
  tokens are re-read each turn (~470 ms, half its time).
- PCC's tool turn re-reads ~360 tokens every run (~910 ms prefill) even when
  warm; its closing turn rides the tool turn's cache.
- The planner's prefix is cached to ~1650 of 1860 after a different
  utterance (~770 ms prefill) and fully when the words repeat (~40 ms).

## S3 and S15 after the fake matched real music (#163, 2026-11-11)

**Every S3 and S15 score above measured the fake.** The baseline table, #72's
10/10 and 9/10, the 5/5 and n=20 pairs and the "Suddenly" misses are
conductor against `fake_world.py`'s music, which knew more than real music:
an `album` ref with an id of its own, "Their other album" resolved against a
discography (`year >= 2015`, minus what was already queued). The fleet smoke
above is the same two scenarios against the real app: 0/3 each.

The fake now returns what real music will once ryanskarnulis/music#96 lands:

- One album resolved ("download the new Caribou album", a title, or an
  artist with one album): the record touches an `album` entity ref
  (`kind: "album"`, `id`: a MusicBrainz release-group id, `title`) beside the
  `download_job` ref.
- Not resolved to one ("the Caribou album", "the other album by Caribou"):
  nothing written, nothing touched, and the reply names the candidates and
  asks for one, or a link. Music keeps no idea which album is "the other".

So S15's turn 2 can no longer end in "Suddenly": music names the candidates,
the tasks step has no `{s1}` and doesn't run, and the check is that nothing
was written and the reply asks which one. S3's check also requires the queued
download to name its album. The old scores are not comparable with the first
run after this: both rows restart from it.

**Not run.** The model-backed evals (plan, session, fleet smoke) were left
unrun here; the GPU was reserved. The eval gate runs once after the batch
that changes the narrator and the glance view merges (#161, #163):

- the glance view keeps a ref's other scalar fields and states its age, so
  every `look` receipt changes;
- the narrator's user message is reordered (the surface's length line, the
  receipt, then the person's words; was words first) and a reply that blames
  the person for a missing name is re-spoken or appended to.

The narrator's cache prefix (471 tokens above) is exactly its system prompt,
which is the same on every call, so nothing varied inside it: the words that
followed it did, and so did the receipt. What was fixed text after them
(the length line, the label) now leads, so the cacheable prefix grows by
tens of tokens, not the ~300 that remain per turn. Re-measure it with
`CONDUCTOR_FLEET_COST=1` after the batch.

## Batch run on `37ea9c2` (2026-11-11)

First model-backed run since #146, #161/#163, #147, #139, #151, #160 and #138
merged (the planner changes were measured at n=20 on older mains, never on
this one; session evals never ran with any of them). gemma-4-12b, embeddings
service up, `CONDUCTOR_EVAL_FLEET_DIR=~/workspace`, nothing tuned,
held-out set not run. Plan evals 1695 s (13 passed, 1 skipped); session evals
930 s, infra 0/12, claims backed 136/136. Baselines: #160's n=20 run above
(`control`, `cross`, `long` and the rest), the session run in #158's section.

Plan evals at n=20, each cell passed then first-try, against #160:

| group | floor | #160 | now |
|---|---|---|---|
| golden | 0.8 | 401, 401 /420 | 400, 400 |
| cross | 0.8 | 136, 117 /140 | 131, **101** |
| ref | 0.85 | 75, 75 /80 | 73, 73 |
| control | 0.8 | 148, 142 /180 | 147, 144 |
| memory | 0.8 | 239, 234 /240 | 319, 283 /320 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 19, 19 /20 | 20, 20 |
| self | 0.55 | 91, 89 /100 | 94, 90 |
| mixed | 0.85 | 199, 179 /200 | 198, 178 |
| long | 0.7 | 159, 141 /160 | 153, 134 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

Every group is above its floor. By #150's rule (new upper bound under the
baseline's lower bound, 1.645) no score is significantly below #160. First-try:
`memory` is, 283/320 (upper 0.911 against 0.952), the only one. `memory` now
has 16 cases (#147 added four), so that is not like for like; the log has no
per-case first-try, so which cases it fell on is unmeasured. `cross` first-try
101/140 (upper 0.779 against #160's lower 0.778) is one point from the rule.

New, never run before, on `memory`: `memory-paraphrase-carport` 20/20,
`memory-paraphrase-tune` 19/20 (one `recall | ask:music`),
`memory-control-treehouse` 20/20, `memory-control-passport` 20/20. The other
twelve memory cases are 20/20 each.

Cases below 20/20:

| case | now | note |
|---|---|---|
| `yes-nothing-waiting` | 0/20 | `answer:decline` every time; #160 4/20, #151 2/20 |
| `amend-nothing-waiting` | 7/20 | ask tasks 10, think 2, ask_user 1; #160 4/20 |
| `self-said-just-now` | 14/20 | recall 4, ask tasks 1, invalid 1; #151 10/20 |
| `chess-analysis` | 0/20 | `look:chess` 19, look then open 1; known miss |
| `s15-same-again` | 10/20 | `recall, ask music, ask tasks` 8 |
| `s7-dennis` | 14/20 | `ask:tasks` 6 |
| `long-cleanup` | 11/20 | `ask tasks, ask tasks, cancel` 7 |
| `ref-task-from-song`, `ho-lyrics-task` | 19/20, 18/20 | one `ask music, ask tasks` miss; two |

Tracked in #176: the first two and `self-said-just-now`. None of them is
significantly lower than the last recorded rate.

Session evals, gate tier at 5 (floor 0.8): S1, S1v, S2, S2r, S4, S5, S7, S8,
S9, M1, T1, T2 5/5; S6, S16, M2 4/5; **M3 1/5**. Frontier: S3, S10, S12, S14,
TH1, TH2 5/5; S11 3/5 (undecided); S13 0/5 (the brief, as before); **S15
0/5**. Last recorded run (#158): all gate 5/5 but S6 and M3 (4/5 each is fine);
S3, S10, S11, S12 5/5, S14 4/5, S15 3/5, S13 0/5.

- **M3 fails the gate**, 1/5 (upper bound 0.56 under the 0.65 of a 5/5): tasks
  never got the fact "I sort music on Sundays" in four runs; the ask reads "…
  the record player on Sundays" (the plan writes the day itself, so
  `facts.related` attaches nothing, the failure mode recorded under #141).
  Recorded 5/5 (#158) and 15/20 (#141); #138's memory-line change is
  the one that touched it today, but nothing here shows it is the cause.
- **S3 5/5, S15 0/5** are the first on the fake that matches real music
  (#163); the old rates aren't comparable. S15 turn 2: three runs "didn't name
  the albums to pick from or ask which one", two wrote files and a task
  "sort sort Honey" though music couldn't say which album.
- **TH1, TH2 (#139) pass 5/5 each.** S11's two misses are "the task wasn't
  undone". S13: the three overdue tasks, or the five songs to sort, aren't in
  the brief.
- Narrator cost (#161/#163): not re-measured here (`CONDUCTOR_FLEET_COST`
  not run).

## A fact the plan wrote into the ask still goes with it (#179, 2026-11-11)

The batch run's M3 1/5 is #138's. M3 alone at n=20 on `d082065`, gemma-4-12b:

| arm | M3 | asks that wrote the day in place of "my music sorting day" |
|---|---|---|
| main (three runs of 20) | 42/60 (14, 12, 16) | 18/60, every miss |
| main with #138's line reverted | **20/20** | 0/20 |
| this change | 19/20 | 8/20, each still carried the fact |

By #150's rule main is significantly below the revert (upper 0.787 against
lower 0.881). M3's saved fact is the old memory line's own example, "I sort
music on Sundays"; with the example gone the planner reads the fact in State
and writes "Sunday" itself ("add a task for Sunday to clean the record
player"), so the request shares one term with the fact and `facts.related`
sent nothing. The batch's 1/5 was a low draw on a ~70% rate.

The line stays as #138 shipped it (copying the example stays at 0/40).
Instead `facts.related` also reads the person's words when they are the
request: a fact goes with an ask when their words share two of its terms
and the request says something of the fact they didn't (here "Sunday",
weekdays counted). That is the planner using the fact in this ask, so the
app gets it as the person said it. An ask in the same plan that says nothing
of the fact gets nothing, and a resumed plan matches on the request alone.
The planner prompt is unchanged, so plan inputs are byte-identical to main.
The one miss is the narrator's ("I have saved … to your memory list" read as
an unbacked queue claim, the mode recorded under #141).

Plan evals at n=20 against the batch run (each cell passed, then first-try);
no group is significantly below it on either rate:

| group | batch run | this change |
|---|---|---|
| golden | 400, 400 /420 | 400, 400 |
| cross | 131, 101 /140 | 133, 96 |
| ref | 73, 73 /80 | 79, 79 |
| control | 147, 144 /180 | 148, 142 |
| memory | 319, 283 /320 | 315, 276 |
| knowledge | 60, 60 /60 | 60, 60 |
| hard | 20, 20 /20 | 20, 19 |
| self | 94, 90 /100 | 98, 95 |
| mixed | 198, 178 /200 | 196, 176 |
| long | 153, 134 /160 | 153, 133 |
| stale | 100, 100 /100 | 100, 100 |

`cross` first-try 96/140 is below #160's 117/140 by the rule (upper 0.746
against 0.778), as the batch run nearly was; the planner's input is main's.

Session evals, gate tier: S1, S1v, S2, S2r, S4, S6, S7, S8, S9, S16, M1, T1,
T2 5/5; S5 4/5; M2 12/15 (three "forgot nothing": turn 2 ran no step);
**M3 4/5** (the narrator miss above). Frontier: S3, S10, S12, TH1, TH2 5/5;
S11 4/5; S14 3/5 (one "wrote before the plan was confirmed"); S13 0/5 (the
brief, as before); S15 0/5 (as in the batch run). Infra 0/12, claims backed
138/140. Nothing is significantly below the batch run.

## Empty-state guards back, first-try losses, "forget that" (#176, #180, #183; 2026-11-11)

Measured on `205a50a` (#179's tip) at n=20, gemma-4-12b. Per-case first
replies come from `CONDUCTOR_EVAL_REPORT` (the `about` and the first plan of
each sample), from this branch's runs and the #151, #160 and #179 reports.

### #176: the empty-state guards

What the first reply was, main against the pre-#151 run:

| case | pre-#151 | main | main's first reply → final plan |
|---|---|---|---|
| `yes-nothing-waiting` | 18/20 (0) | 4/20 (0) | `the outside world` + confirm 20 → decline 16, chat 4 |
| `amend-nothing-waiting` | 16/20 (13) | 4/20 (4) | ask tasks 14 (`an app` 7, `the outside world` 7), amend 4, think 2 |
| `self-said-just-now` | 18/20 (7) | 15/20 (12) | self 12; recall 8 → recall 5, self 3 |

Before #151 the first replies were the same mistakes (confirm, knowledge)
and the repair answered chat or self. With `about` first, the 12B labels a
bare "yes" `the outside world` and keeps it through the confirm's repair, so
the repair is a decline; "make it the first ten instead" is `an app` and a
new ask to tasks; and `plan.disagrees` sends back a recall for "what did you
say just now?", but the repair kept it 5 times in 8. Three validator changes,
no prompt change:

- The confirm's objection, when nothing waits at all (no question to confirm
  or resume, no waiting line), adds that a yes or no answers nothing and is
  small talk, `{"about": "small talk", "answer": "chat"}`.
- `plan.points_at_nothing` (a nudge): words that change something ("instead",
  not "instead of"; "make/change/move it") while State shows nothing they
  could change (no running job, nothing waiting, no recent entities, matches
  or earlier turns) and a plan that asks, looks, opens, searches or thinks,
  goes back once for an amend, which code answers "There's nothing waiting
  to change." Chat, self and control steps pass. Among the plan cases only
  `amend-nothing-waiting` meets it.
- `plan.about_you` also sends back a plan of only recalls or thinks when the
  words ask what conductor just did or said ("… just now", "… just do"); a
  recall searches earlier conversations, not the last reply.

| case | main | this change (first-try) |
|---|---|---|
| `yes-nothing-waiting` | 4/20 | **20/20** (0: the first reply is still a confirm; every repair is chat) |
| `amend-nothing-waiting` | 4/20 | **18/20** (8): 10 repairs to amend; misses are 2 cancels |
| `self-said-just-now` | 15/20 | **20/20** (12): the 8 recalls all repaired to self |

### #180: which plan cases need the repair, and why

Per-case first-try from the reports (score/first-try of 20; "#179" is the
#179 section's run, "pre-#151" the #151 section's main):

| case | pre-#151 | #160 | #179 | why the first reply goes back |
|---|---|---|---|---|
| `s3-album-task` | 20/14 | 20/5 | 20/2 | "add a task to sort the Caribou album": the lost-ref repair asks for `{s1}` |
| `cross-playlist-task` | 20/15 | 20/16 | 20/2 | "… the playlist I just downloaded": the same repair |
| `s15-same-again` | 18/18 | 16/16 | 13/12 | a `recall` first for "their other album" (the #168 path, not repaired) |
| `memory-paraphrase-carport` | – | – | 20/6 | a recall labelled `conductor itself`: `plan.disagrees` sent it back |
| `memory-control-treehouse` | – | – | 20/9 | the same |
| `memory-control-passport` | – | – | 20/11 | the same |
| `long-fence-weekend` | 20/14 | 20/3 | 20/1 | the think's problem writes `{s2}` for the look it is given: `plan.unrunnable` |
| `long-cleanup` | 13/12 | 19/19 | 13/12 | "sort my music" sent to tasks (4 asks to tasks, over the budget) |

- **memory**: `plan.disagrees` (#151) sent back every recall whose `about` was
  `conductor itself`, there for "what did you say just now?". The 12B labels
  "what did we decide about the treehouse?" so too, and the recall is right:
  36 of the 41 times the rule fired in the #179 run it sent back a right plan
  (all `memory`), 5 times `self-said-just-now`. Now `conductor itself` with a
  recall agrees; a think alone still doesn't, and a recall for what conductor
  just said goes back through `plan.about_you` (#176), which reads the words.
- **long-fence-weekend**: a think reads its inputs whole (`given`), and code
  never fills a think's problem, but `plan.unrunnable` treated its `{s2}` (a
  look) as a name to fill and sent the plan for a third call, which turned
  the look into an ask. Now a think's ref to one of its own inputs passes,
  and the filed problem writes it as the step id `given` labels ("s2").
- **cross**: no code fix. Measured with #138's memory line reverted, the two
  lost-ref cases read 14/40 first-try against 3/40 on this branch (cross
  first-try 107/140 against 94/140; scores 133/140 each); #138's "neutral
  forget" variant (concrete remember example, `"forget that <a fact they
  saved>"`) read 1/40. So #138's forget placeholder costs `{s1}` on the first
  reply, the lost-ref repair recovers every one, and restoring a concrete
  forget example is what #138 removed (it was copied into half the forget
  plans). Recorded, not changed.
- **long-cleanup**: no clear cause. Its miss ("sort my music" to tasks) is
  the same mode before #151 (7/20); the case reads 13, 19, 13, 14 /20 across
  runs. Recorded, not changed.

The three groups after this change (with #176), against the #179 run, each
cell passed then first-try; none is significantly below it by #150's rule:

| group | #179 | this change |
|---|---|---|
| cross | 133, 96 /140 | 133, 94 |
| memory | 315, 276 /320 | 312, **311** |
| long | 153, 133 /160 | 154, **153** |

`memory-paraphrase-carport`, `memory-control-treehouse` and
`memory-control-passport` 20/20 first-try each; `long-fence-weekend` 20/20
first-try (17 kept the look). `memory-caribou` 17/20 (three `look music,
recall` first replies, no nudge involved). `long-cleanup` 14/20, the same
miss.

### #183: M2 ("forget that") and S14

M2 alone (`CONDUCTOR_EVAL_RUNS` set to the run count), each arm the
worktree's own code (its venv; main's arm checks out `205a50a`'s
`backend/app`):

| arm | M2 | "forget that" planned as `cancel` |
|---|---|---|
| #179's gate run (main's code) | 12/15 | 3 |
| main (`205a50a`) | 19/20 | 1 |
| this branch (#176, #180), three runs | 20/20, 38/40, 4/5 | 0, 2, 1 |
| this branch, #138's memory line reverted, two runs | 20/20, 40/40 | 0, 0 |
| **this change** (`plan.forgets_by_control`) | **40/40** | 4, each repaired to an ask to memory |

Every miss is the same: "forget that", with the fact in State and nothing
waiting or running, compiles to a `cancel` (valid, so no repair), and code
says "There's nothing waiting to cancel." No turn-1 reply asked a question,
so no waiting value was offered. With #138's line that is 7 sessions in 100;
reverted, 0 in 60 (Fisher one-sided p 0.034; by #150's rule 93/100 is just
short of significant against 60/60, upper 0.962 against lower 0.957). So
#138's line is the likely cause; reverting it would bring back the copying
#138 removed, so the line stays and code catches the plan:
`plan.forgets_by_control` (a nudge) sends back a cancel, amend or undo for
words that say "forget" and that memory parses as a forget, while State
lists a saved fact and nothing waits or runs, for an ask to memory. "Delete
…" (memory reads it as a forget too) is left alone, and no plan case meets
the rule except the three `memory-forget-*` cases, whose plans are asks to
memory already.

S14 (frontier) is reported, not changed: 3/5 in #179's run (one run wrote
tasks before the plan was confirmed, one made no dated garage tasks).

### The gate on this branch's final code

Plan evals at n=20 (1759 s, 13 passed, 1 skipped) and session evals (gate
tier 5, frontier 5; 860 s, infra 0/12, claims backed 132/132), gemma-4-12b,
embeddings up, held-out set not run. Against the #179 section, each plan
cell passed then first-try. Nothing is significantly below it by #150's
rule (upper bound under the baseline's lower bound, 1.645), on score or
first-try.

| group | floor | #179 | this branch |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 133, 96 /140 | 134, 99 |
| ref | 0.85 | 79, 79 /80 | 75, 75 |
| control | 0.8 | 148, 142 /180 | **179**, 141 |
| memory | 0.8 | 315, 276 /320 | 313, **312** |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 20, 19 /20 | 19, 19 |
| self | 0.55 | 98, 95 /100 | 100, 94 |
| mixed | 0.85 | 196, 176 /200 | 198, 178 |
| long | 0.7 | 153, 133 /160 | 158, **155** |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

- `control` is 179/180 (Wilson 0.98–1.00): `yes-nothing-waiting` 20/20,
  `amend-nothing-waiting` 19/20 (one cancel), the other seven 20/20. Its
  floor stays 0.8 here; it can now be reconsidered (#176).
- `ref` 75/80 is `s7-dennis` 15/20 (`ask tasks` without the ref, a first
  reply no nudge touches; 14/20 in the batch run). `memory-dont-forget`
  17/20 (the oil change to tasks, as before).
- Forget plans copying the memory line's example: 0/40.
- An earlier full run on `f0e9763` (before #183's nudge) read the same way:
  cross 128, 95; ref 76; control 179, 143; memory 313, 312; self 100, 86
  (`self-said-just-now` first-try 6/20, its swing); long 154, 152; M2 4/5
  (one `cancel`), S4 and S16 4/5.

Session evals: every gate scenario 5/5 (S1, S1v, S2, S2r, S4, S5, S6, S7,
S8, S9, S16, M1, M2, M3, T1, T2). Frontier: S3, S10, S12, TH1, TH2 5/5; S14
4/5 (0 dated garage tasks); S11 2/5 ("the task wasn't undone": "undo that"
cancelled the running download instead; the batch run's 3/5 had the same miss);
S15 1/5 and S13 0/5, as before (out of scope here).

## "Which album?": an app's question waits on the person (#168, #174; 2026-11-11)

ryanskarnulis/music#105 (music#102) changed what S15's turn 2 gets back:
`download_album` with the artist alone, when the artist's newest studio album
is already queued or downloaded, queues nothing. Its record is one `refused`
entry with no ref, flagged `untrusted`, whose reason lists the artist's other
studio albums as `Title (year)` (cut to music's 160-character record field);
music's agent then asks which one. A title still queues, held or not.

**The fake now matches** (`tests/fake_world.py`): the artist alone is the
newest album unless one held, then that refusal and a reply asking which; a
cancelled job holds nothing; a request that opens with "download" is a
download (the fake used to file "download the album “sort Honey”" as a
sort), and a quoted title matches whole, as music's lookup does. The #163
fake answered "the other album" with a list and no record at all.

### Why S15 failed on it

S15 at n=20 on `d7f7c81` (main) over the new fake: **2/20**. Turn 2's plans:

| turn-2 plan | n | what happened |
|---|---|---|
| ask music "the other album by Caribou", tasks `{s1}` | 10 | music refused and asked; the tasks step didn't run (no name); 2 passed (once only on the word "which" in "no record of which other album"), otherwise "an earlier part gave no name to pass on" |
| `recall` "what is the other album?", music `{s1}`, tasks `{s1}` | 9 | the recall named nothing (5: nothing ran, "no record of another album") or the task "sort Honey" (4: music filed songs, task "sort sort Honey") |
| music, then tasks with no ref | 1 | music refused; the task "sort the other Caribou album" was written anyway |

Three causes, three layers, no planner-prompt change:

- **Narrator/interpreter**: nothing guaranteed an app's own question reaches
  the person, and nothing stopped a later step after the app asked. Now an
  ask whose app did nothing (no `done` or `looked_up` entry; v1.1 record) and
  whose reply asks something **pauses the plan** (`app_question`, beside
  `ask_user`, a gate and `app_confirm`). The reply is the app's question,
  quoted as its own words (narrator passthrough, like a confirm question):
  "Music asks: “Honey was already asked for… MusicBrainz lists these other
  albums by Caribou: Suddenly (2020); Swim (2010). Which one do you want, or
  do you have a link?”". The next turn's `resume` sends the person's words
  back to that step ("… (the person's answer to your question: Suddenly)")
  and the rest of the plan runs with `{s1}` from the new record; amend and
  cancel work as on any paused plan. An ask whose app only refused ends the
  plan like a failed step.
- **Validator**: `plan.recalls_unnamed` (a nudge, one repair): a recall or a
  memory lookup that feeds a later ask, when the words name the thing as
  "their other album" / "another song", goes back for the ask itself, worded
  as the lost-ref repair. Only `s15-same-again` and the new case meet it among
  the plan cases.
- **Fake**: the sort-on-"download" misread above (4 of the 9 recall plans
  wrote through it).

A first version ended the plan on the app's question instead of pausing; S15
read 18/20 with it, but the follow-up (S15p below) was 2/20: "Suddenly" met a
State that said a question was waiting and no plan to resume, and 16 of 20
compiled to nothing ("I couldn't put that together").

### Measured (n=20, gemma-4-12b, the worktree's code)

| | main `d7f7c81` | pause (`ce7bdc8`) | final (`522d6e5`) |
|---|---|---|---|
| S15 (session, frontier) | 2/20 (Wilson 0.03–0.26) | 19/20 | **19/20** (0.80–0.99) |
| S15p (new: S15, then "Suddenly") | – | 17/20 | **19/20** (0.80–0.99) |
| `s15-same-again` (plan) | 13/20 (first-try 12) | 19/20 (10) | (plan inputs unchanged) |
| `s15-turn2-as-run` (plan, new) | 12/20 (first-try 0) | 16/20 (0) | (plan inputs unchanged) |

S15's check is unchanged (it was corrected for music#96 in #163 and already
asks for no turn-2 write and a reply naming the albums or asking). Its golden
script lost the narrator turn (the question passes through). Remaining
misses on the final code: S15 1/20, a turn-2 ask "download the person's other
album" (no artist; the fake answers without a question, so nothing paused)
beside a task with no ref, which ran; S15p 1/20, the paused plan's task had
no ref ("sort the other album by Caribou"). On `ce7bdc8` S15p's other two
misses were turn-2 plans of a lone recall (nothing asked, so "Suddenly" had
nothing to answer). The last commit only changes how the question is read
(below), so the plan evals' inputs are those of `ce7bdc8`/`87549d9`.

**`s15-turn2-as-run`** (#168) is S15's turn 2 over the State the session
really builds (captured from the scripted S15, moved to the plan cases'
Thursday): no "Last plan" line (the shipped State never had one;
`s15-same-again` keeps its synthetic one), the album as a recent entity and in
the record of this conversation's turns. Accepted: ask music naming Caribou
then tasks with `{s1}`, or asking first (`ask_user`, alone or before those).
A tasks step with no ref, or no music step (#168's "only made a task"), is a
miss: the task would name an album nobody chose. Its first reply is always
repaired (the lost-ref repair for "their other album"), on main too. Misses
here: 4 tasks without `{s1}` ("sort that album"); 0 dropped music steps in
the 60 samples above.

### Fleet smoke (#174)

The harness had MusicBrainz off, so real music could resolve no album by name
and S3 could never pass. It now serves a fake MusicBrainz on loopback with
`fake_world`'s catalogue and keeps music's download worker off. Checks: S3,
Honey queued by name and one weekend task naming it; S15, Honey the only
album and its task the only task, the reply naming the albums or asking;
S15p (new), Suddenly queued and its weekend task made.

Run against music `d7b472a` (#105) and PCC `96577be`, 3 samples each, scratch
state, the watch clean (0 sockets off loopback, 0 files outside the scratch
root, 0 yt-dlp calls):

| scenario | on `87549d9` | final |
|---|---|---|
| S2 | 3/3 | (not rerun) |
| S3 | 3/3 (was 0/3, #143) | (not rerun) |
| S9 | 3/3 | (not rerun) |
| S15 | 0/3 | **3/3** |
| S15p | 0/3 | **3/3** |

The first run found what the fake had hidden: real music's reply is its
record ("Music's record of this run … Refused: …"), then its agent's note,
labelled and quoted, and the question sat past the 400 characters the
narrator's note view keeps, so conductor saw no question, ended the plan as
"music turned down its part" and the narrator said "no record of other
albums". The question is now read from the reply's last paragraph that asks
one, a labelled note's quoted words taken; the fake's refusal reply now has
music's handoff shape. Final, turn 2 replies "Music asks: “The album Honey by
Caribou was already asked for. MusicBrainz lists these other albums by
Caribou: Suddenly (2020) and Swim (2010). Which one would you like, or do you
have a link?”", and "Suddenly" sends music "download the other album by
Caribou (the person's answer to your question: Suddenly)", which queues
Suddenly, then tasks "add a task to sort “Suddenly” this weekend".

Seen in passing (not changed here): the narrator says "Downloaded" for a
queued album and names real music's job ref ("Caribou - Honey", the job's
query) as a second thing; PCC titles the task `Sort "Honey"` with the quote
marks `{s1}` carries.

### The gate on this branch's final code

Plan evals at n=20 on `87549d9` (1890 s, 13 passed, 1 skipped; the last
commit touches only the interpreter's reading of an app's reply, which no
plan eval runs, so their inputs are the final code's) and session evals on
the final `522d6e5` (gate tier 5, frontier 5; 874 s, infra 0/12, claims
backed 151/152), gemma-4-12b, embeddings up, held-out set not run. Against
the #176/#180/#183 section's
gate, each plan cell passed then first-try. `cross` gained
`s15-turn2-as-run`; without it, 139, 97 /140. Nothing is significantly
below the baseline by #150's rule (upper bound under the baseline's lower
bound, 1.645), on score or first-try.

| group | floor | #176/#180/#183 | this branch |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 134, 99 /140 | 155, 97 /160 (139, 97 /140) |
| ref | 0.85 | 75, 75 /80 | 75, 75 |
| control | 0.8 | 179, 141 /180 | 180, 139 |
| memory | 0.8 | 313, 312 /320 | 313, 309 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 19, 19 /20 | 20, 20 |
| self | 0.55 | 100, 94 /100 | 99, 90 |
| mixed | 0.85 | 198, 178 /200 | 200, 181 |
| long | 0.7 | 158, 155 /160 | 152, 152 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

- Closest to the rule: `long` 152/160 (upper 0.972 against 0.963), all
  `long-cleanup` 12/20 (`ask tasks, ask tasks, cancel` 8, #186's miss; it
  read 11 to 19 /20 across earlier runs). `self` first-try 90/100 (upper
  0.939 against 0.888).
- Main's code on the same day, `cross` only (with the new case): 145, 105
  /160; without it 133, 105 /140. The first-try difference (97 against 105
  /140) is inside the noise by the rule (0.753 against 0.685).
- Cases below 20/20: `chess-analysis` 0/20 (known), `s15-same-again` 19/20,
  `s15-turn2-as-run` 16/20, `s7-dennis` 15/20, `memory-paraphrase-tune`
  15/20, `memory-dont-forget` 18/20, `self-said-just-now` 19/20,
  `long-cleanup` 12/20.

Session evals on `522d6e5`: every gate scenario 5/5 but T1 4/5 (an
unbacked-claim false positive: "The note … indicates a decision was made …"
read as a `create`). Frontier: S3, S10, S12, S14, S15, S15p, TH1, TH2 5/5;
S11 3/5 ("the task wasn't undone": "undo that" cancelled the download or
answered "one thing at a time", #185's mode); S13 0/5 (the brief, as
before). The run on `87549d9` read the same: gate 5/5 but S5 4/5 (the same
false-positive family, "decisions made"); S11 4/5, S12 4/5 (one plan asked
music "how did my last game go?"), S14 4/5, S13 1/5, the rest 5/5. 4/5
against 5/5 is not significant by the rule (upper 0.954 against 0.649).

## The batch of 2026-11-12, one pass on the final code (`6e28536`)

Built at once, measured once at the end (the person's choice, as on
2026-11-11): #190 (#192), #189 (#193, #194), #188, #185, #186 (#194) and #77
(#197), with ryanskarnulis/music#107 and ryanskarnulis/project-command-center#526
(a delegate's closing turn is peeked and stopped at its first words, the note
built by code) in the apps. gemma-4-12b, embeddings up, a quiet GPU, held-out
set not run. Plan evals n=20 (95 cases, 2679 s), session evals gate tier 5
and frontier 5 (1253 s, infra 0/12, claims backed 158/159).

Each plan cell is passed then first-try. `control` gained the four
`correct-*` cases (#77) and `s11-undo-job-running` (#185), so its total grew. Nothing is significantly below
the #168/#174 section's gate by #150's rule, on score or first-try.

| group | floor | #168/#174 | this batch |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 155, 97 /160 | 158, 93 |
| ref | 0.85 | 75, 75 /80 | 75, 75 |
| control | 0.8 | 180, 139 /180 | 280, 206 /280 |
| memory | 0.8 | 313, 309 /320 | 316, 316 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 20, 20 /20 | 19, 19 |
| self | 0.55 | 99, 90 /100 | 100, 99 |
| mixed | 0.85 | 200, 181 /200 | 197, 177 |
| long | 0.7 | 152, 152 /160 | 160, 148 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

- `long-cleanup` 20/20 (12/20 before): #186's route-aware budget repair.
- `control` first-try 206/280: the new `correct-*` cases are mostly reached
  by repair (the 12B reads "no, Saturday" as a confirm no, #198).
- Cases below 20/20: `chess-analysis` 0/20 (known), `s7-dennis` 16/20,
  `ho-lyrics-task` 17/20, `memory-caribou` 18/20, `memory-paraphrase-tune`
  18/20, `s15-same-again` 19/20, `s15-turn2-as-run` 19/20 (16/20 before),
  `s6-that-song` 19/20, `s14-plan-week` 19/20.

Session evals: every gate scenario 5/5 but S16 4/5 (the recap left out the
task's name, the known miss). Frontier: S3, S10, S11, S12, S15, S15p, TH1,
TH2 and the new BI1 and BI2 (#77) 5/5; S11 was 3/5 before #185. S14 3/5 (no
dated tasks; one sample waited 297 s on a think), S13 0/5 (the brief, as
before).

Fleet smoke on the merged apps (`31ff6c1`, `028761d`; 3 samples each): S2
3/3, S3 3/3, S9 3/3, S15 3/3, S15p 2/3; 0 sockets off loopback, 0 files
outside the scratch root. The fake music world still differs from real music
(#196).

Delegated song, end to end (`CONDUCTOR_FLEET_COST=1`, n=3): 4 model calls,
median 3.84 s per turn (3.81 to 4.62). Music's second call, the peeked one,
took 787 to 865 ms here against about 133 ms when music measured it alone
(ryanskarnulis/music#107), so the peek saved nothing measurable in this run;
the compiler's own call was 1.0 to 1.8 s with a colder cache. Not
comparable with #155's 2.4 s, which was a different day and load. Open:
why the first content delta is late inside the fleet (#200).

The peek's lateness was the fleet smoke's meter: it read each answer whole
before passing it on (#200, fixed in #207). Streamed, PCC's peek is 324 ms
in the fleet against ~620 ms in full, 130–256 ms direct to llama-swap.

## The planner's read mark (#204, 2026-11-13)

Ask steps gain a required `read` boolean, one prompt line beside
`destructive`, and `"read": false` in the worked example. For a v1.2 app it
decides read mode and parallel reads; v1.1 apps keep `plan.reads_only`.

Plan evals, n=20, against the same day's #205 run (passed, first-try):

| group | #205 | read mark |
|---|---|---|
| golden | 400, 400 /420 | 400, 400 |
| cross | 160, 95 /160 | 158, 108 |
| ref | 75, 75 /80 | 79, 79 |
| control | 279, 213 /280 | 279, 220 |
| memory | 318, 317 /320 | 311, 304 |
| knowledge | 60, 60 /60 | 60, 60 |
| hard | 20, 20 /20 | 20, 20 |
| self | 100, 95 /100 | 96, 92 |
| mixed | 199, 179 /200 | 199, 179 |
| long | 160, 150 /160 | 160, 152 |
| stale | 100, 100 /100 | 100, 100 |

Every group is above its floor. Memory's first-try drop looked significant
on its own, so memory and self were sampled again: memory 317/320, first-try
309; self 100/100, first-try 96. No single case moved significantly in
either sample (`memory-paraphrase-tune` 15 then 18 of 20,
`self-said-just-now` 16 then 20). Read as noise, with perhaps a small
first-try cost on memory that the repair recovers.

## Their other album, left to a v1.2 music (#204, 2026-11-13)

`_UNRESOLVED`'s repair, which made the planner spell out "the other album by
<artist>" because music never saw State, no longer applies to a music that
takes v1.2's context. Its own entities reach it as `context.refs` with ids,
and it acts on one target or asks (music's `v12-other-album` evals). The
lost-ref check (`_UNNAMED`, `_described`) stays: a later step's `{s1}` is how
the album's ref reaches tasks. The two S15 plan cases accept a music ask
without the artist.

Plan evals, n=20, against the #208 run above and the same day's main
(cross and ref only), as passed, first-try:

| group | #208 | main | this change |
|---|---|---|---|
| golden | 400, 400 /420 | | 400, 400 |
| cross | 158, 108 /160 | 158, 103 | 158, 97 |
| ref | 79, 79 /80 | 77, 77 | 79, 79 |
| control | 279, 220 /280 | | 280, 213 |
| memory | 311, 304 /320 | | 312, 305 |
| knowledge | 60, 60 /60 | | 60, 60 |
| hard | 20, 20 /20 | | 20, 20 |
| self | 96, 92 /100 | | 97, 95 |
| mixed | 199, 179 /200 | | 200, 180 |
| long | 160, 152 /160 | | 160, 157 |
| stale | 100, 100 /100 | | 100, 100 |

Every group is above its floor. Cross's first-try rate moves 108 → 103 → 97
across three runs with no change to the cross prompt; the S15 cases
themselves are 20/20 and 18/20.

## Session evals on v1.2 music and tasks (#204 follow-up, 2026-11-13)

The scripted run's fixture fleet now flags tasks and music `context: true`,
as their real manifests do (the live tier always read those manifests, so
#209–#211 were never outside it). The fake tasks app reads v1.2's facts and
resolves a pointer from its refs, as PCC does since
ryanskarnulis/project-command-center#534.

It turned up a gap since #202: a v1.2 app's `needs_input` reached the
person as its question alone ("Which one do you want, or do you have a
link?"), the candidates kept only for matching the answer. The question now
opens with them ("Options: 'Suddenly'; 'Swim'."), quoted, at most six.

Live session evals, this branch: gate tier every scenario 5/5 but T1 15/20
(undecided, not below its floor; 4/5 in earlier runs). Frontier: S3, S10,
S11, S12, S15, TH1, TH2, BI1 5/5; S15p and BI2 4/5; S14 3/5 and S13 0/5, as
in earlier runs. Claims backed 160/160.

## Spoken corrections, the rest (#198, 2026-11-15)

Three leftovers from #77. A correction of a write that already finished
("no, Saturday" once the task is made) is an amend over the last plan's
receipt: code names the thing by kind and id and asks the owning app to
change it, in the person's own words. A yes to a question in the part of a
reply the person spoke over asks it again. "No, the bill one on Saturday"
over an `ask_user` picks the option and keeps the day.

New cases: `correct-finished-write` (plan, `control`) and BI3 (session,
frontier). gemma-4-12b, a quiet GPU, held-out set not run.

What the 12B does with "no, Saturday" after a finished write: one new ask to
tasks, 20/20, never chat (the issue's 0/5 predates the last exchange in
recall). The ask names the task again from memory, and BI3 passed 2/5 that
way. So the validator sends one new ask back for the amend
(`plan.corrects`, only with `Checks.changeable` and words that take it
back): 20/20 end as the amend, all by repair, and BI3 is 18/20. The two
misses were the planner's rewording of the change ("Friday to Saturday",
read by the fake tasks app as Friday); with the person's own words as the
change, BI3 is 20/20.

Plan evals, n=20, full run (96 cases, 1897 s), as passed, first-try. The
run was on the commit before the new-ask repair; `control` was run again on
the final code.

| group | floor | #204 | this change |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 158, 97 /160 | 157, 109 |
| ref | 0.85 | 79, 79 /80 | 77, 76 |
| control | 0.8 | 280, 213 /280 | 300, 215 /300 (final code) |
| memory | 0.8 | 312, 305 /320 | 315, 310 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 20, 20 /20 | 19, 19 |
| self | 0.55 | 97, 95 /100 | 99, 95 |
| mixed | 0.85 | 200, 180 /200 | 200, 180 |
| long | 0.7 | 160, 157 /160 | 160, 157 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

Every group is above its floor. `control`'s first-try rate carries the new
case at 0/20 (always reached by repair); before the new-ask repair the group
was 300, 243.

Session evals, full run on the same earlier commit (1023 s, infra 0): every
gate scenario 5/5 but T1 4/5, as before. Frontier: S3, S10, S11, S12, S15,
S15p, TH1, TH2, BI1, BI2 5/5; S14 4/5; S13 0/5, as before. On the final
code, n=20: BI1 20/20, BI2 20/20 (run before the own-words change, which
only touches a finished write), BI3 20/20.

Not measured: the unheard-question re-ask and the pick-plus-change have
unit tests only, no live case.

Fleet smoke, BI3 against the real PCC agent (same day, n=5): 5/5. PCC heard
"Change what you did earlier — task 11 “water the ferns” (change: no,
Saturday)", called `update_task` once and moved that task from 2026-11-20
to 2026-11-21; no second task was made. In 2 of the 5 the narrator's reply
added "I have no record of a Saturday date": the receipt carries the ISO
date and no weekday (#215).

## A write's dates name their weekday (#215, 2026-11-15)

After "no, Saturday" the real PCC agent moved the task and answered with a
bare date; the narrator, with no calendar, added "I have no record of a
Saturday date" in 2 of 5 fleet-smoke samples. Code now puts the weekday
before each full date in a write's `app_note` ("Saturday 2026-11-21",
"Saturday, November 21, 2026"), as the state block does for the planner.

Fleet smoke, BI3 against real PCC: 10/10, then 5/5 on the final code; every
reply names Saturday and none doubts it.

The first version labelled reads too. Session evals on it (full run, 1023 s,
infra 0, claims backed 173/174): every gate scenario 5/5 but T1 8/10;
frontier S13 0/5 and S14 4/5 as before, S15 4/5, S15p 3/5, BI1 and BI2 4/5.
At n=20 on that version: S15 18/20 and S15p 17/20 (the album question, no
date in it; 3/5 and 4/5 in earlier runs), BI1 18/20. BI1's two misses were
the label's doing: "what's due today?" drew "Both are scheduled for Sunday,
November 15, 2026", which reads as a new write. So only a write's note is
labelled. On the final code, n=20: BI1 20/20, BI3 20/20. The full session
run was not repeated on the final code; it changes strictly less than the
version that was run.


## No cap on asks to one app (#218, 2026-11-16)

The per-app delegate budget (3 calls per turn) is gone from the validator and
the delegate tool; the plan's 12-step ceiling is the runaway stop. The think
prompt lost its "at most 3 asks per app".

Plan-level evals (n=20, gemma-4-12b, 1889 s), score and first try:

| group | floor | this run | before (#198) |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 155, 104 /160 | 157, 109 |
| ref | 0.85 | 79, 79 /80 | 77, 76 |
| control | 0.8 | 300, 211 /300 | 300, 215 |
| memory | 0.8 | 310, 300 /320 | 315, 310 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 20, 20 /20 | 19, 19 |
| self | 0.55 | 99, 97 /100 | 99, 95 |
| mixed | 0.85 | 200, 179 /200 | 200, 180 |
| long | 0.7 | 160, 155 /160 | 160, 157 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

Every group is over its floor. `long-cleanup`, the case the budget repair was
tuned on (#186), stays 20/20: its misroute check stands without the budget.

Session evals (full run, 931 s, infra 0): every gate scenario 5/5 but S6 and
T1 4/5; frontier S13 0/5 (the brief, as before) and S14 4/5 as before, BI1
and BI2 4/5, the rest 5/5.

No real plan has needed more than three asks to one app yet, and none has
come near the 12-step ceiling (max 6 steps in the `long` group); that half of
#218 waits on the deployed ledger.


## A named group goes in the person's words (#248, 2026-11-20)

"delete the test tasks" was compiled as an ask listing the "Test…" titles in
State's recent entities (or their numbers, "mow the lawn" among them). Code now
puts a one-ask plan's request back to the person's words when it lists two or
more State entities they didn't name (`plan.in_their_words`); a longer plan
gets one repair (`plan.names_for_a_group`). The planner prompt is unchanged.

Three cases joined `ref` (n=20 each), before and after on the same day:

| case | before | after |
|---|---|---|
| group-delete-test-tasks (the deployed turn's State) | 8/20 | 20/20 |
| group-finish-garden-tasks | 14–20/20 | 20/20 |
| group-named-ones (control: the two they named) | 16–19/20 | 20/20 |

Plan-level evals (n=20, gemma-4-12b, 2217 s), score and first try:

| group | floor | this run | before (#218) |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 154, 108 /160 | 155, 104 |
| ref | 0.85 | 135, 135 /140 | 79, 79 /80 |
| control | 0.8 | 300, 211 /300 | 300, 211 |
| memory | 0.8 | 312, 300 /320 | 310, 300 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 19, 19 /20 | 20, 20 |
| self | 0.55 | 99, 97 /100 | 99, 97 |
| mixed | 0.85 | 198, 178 /200 | 200, 179 |
| long | 0.7 | 160, 152 /160 | 160, 155 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

Every group is over its floor. `ref`'s five misses are all `s7-dennis`
(15/20; 14–17/20 on main the same day, so not this change).

Session evals (full run, 1090 s, infra 0): 85 passed; gate scenario T1 read
2/5 (turn 2 planned as an ask to tasks instead of a recall). It has no State
entities for this check to read; rerun alone it was 5/5 and 4/5 on this
branch and 4/5 on main. No session scenario covers a named group yet: the
fake tasks agent has no several-task trash.


## Questions never block the chat (#251, 2026-11-23)

A question is a card and only a tap approves it. The planner lost its
`confirm` step. Before the planner is called, code reads the person's words
against the question the turn right before asked: a bare yes ("tap the
card"), an option's name (the pick), a dismissal, a correction (the amend).
Everything else is a new request and the card stays. A plan's steps that
don't need the answer run at once; the ones that do run when the card is
tapped, as a turn with no words.

### Taking `confirm` away from the planner: three ways, measured

| variant | what moves | measured |
|---|---|---|
| prompt reworded to drop `confirm`, schema without it | the prompt's bytes | `golden` 372/420 (400 before): `refuse-weather` 2/20 and `refuse-lights` 10/20, both 20/20 on main. Run stopped there |
| prompt and schema as on main, the validator refuses a `confirm` | nothing | six `cards` cases 106, 89 /120, 31 repairs; `card-yes-and-more` 7/20: the repair turns "yes, and add a task to buy milk" into chat and the request is lost |
| **prompt as on main, `confirm` out of the schema** (shipped) | the grammar | the same six cases 118, 100 /120, 20 repairs; `golden` 400/420 |

The weather misses were plans (`look` or `ask` to tasks or music) under
`"about": "the outside world"`: the new paragraph said "plan it as if nothing
waited" a few lines above the direct answers. So the prompt keeps its bytes
and still describes a `confirm` step it can't write; State's waiting line
says what to do instead, and the validator refuses one that arrives without
the grammar (a proposal, a scripted test).

With no `confirm` to write, the 12B files a yes that goes on to say more as
a `cancel` beside the request ("yes, and add a task to buy milk":
`cancel | ask:tasks`, 20/20). The planner's cancel never closes a card, so
that plan gets one repair (`plan.cancels_a_card`): `card-yes-and-more` 0/20
first try, 18/20 after it. Its two misses ask tasks to trash Kitchen again
beside the milk: the app asks again, and nothing is approved.

### Cases that left the planner

Code answers these before a plan is compiled, so they are unit tests now
(`test_compiled_plans.py`, `test_control_steps.py`), not plan cases:
`s9-yes`, `s9-no`, `yes-nothing-waiting` (a bare yes with nothing waiting is
small talk, by code), and the corrections of a waiting question
(`correct-waiting-day`, `correct-over-question`, `correct-app-confirm`:
`plan.changes_what_waits`). Left to the planner, with `resume` no longer
offered for a pick-one, `correct-over-question` read 13/20 after its repair.
`control` is 9 cases (180 samples), was 15. The held-out set lost
`h-control-go-ahead` for the same reason; it was not run.

The new `cards` group (floor 0.8) holds what the planner still decides with a
card waiting: that other words are a new request.

| case | words, with a card waiting | score, first try |
|---|---|---|
| card-restated-request (the live failure) | "Delete the test tasks." over a pick-one | 20, 20 /20 |
| card-new-request-same-app | "add a task to water the plants tomorrow" | 20, 20 /20 |
| card-new-request-other-app | "download the new Caribou album" | 20, 20 /20 |
| card-read-beside-pick | "what's due today?" over a pick-one | 20, 20 /20 |
| card-small-talk | "thanks, that's all for now" | 20, 20 /20 |
| card-yes-and-more | "yes, and add a task to buy milk" | 18, 0 /20 |

### The gate on the final code

Plan-level evals (n=20, gemma-4-12b, 2101 s), score and first try:

| group | floor | this run | before (#248) |
|---|---|---|---|
| golden | 0.8 | 400, 400 /420 | 400, 400 |
| cross | 0.8 | 154, 101 /160 | 154, 108 |
| ref | 0.85 | 139, 139 /140 | 135, 135 |
| control | 0.8 | 180, 136 /180 | 300, 211 /300 |
| cards | 0.8 | 118, 100 /120 | new |
| memory | 0.8 | 309, 302 /320 | 312, 300 |
| knowledge | 0.65 | 60, 60 /60 | 60, 60 |
| hard | 0.5 | 20, 20 /20 | 19, 19 |
| self | 0.55 | 98, 98 /100 | 99, 97 |
| mixed | 0.85 | 198, 178 /200 | 198, 178 |
| long | 0.7 | 160, 151 /160 | 160, 152 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

Every group is over its floor. `golden`'s misses are `chess-analysis` (0/20,
known). `control`'s nine remaining cases are all 20/20. `memory` moved with
`memory-paraphrase-tune` (12/20 here; 15/20 and `memory` 314 on a run of the
same request bytes an hour earlier): the prompt is unchanged, and no memory
case has a card.

Session evals (full run, 920 s, infra 0/12, claims backed 223/225):

| tier | this run | before (#218, #248) |
|---|---|---|
| gate | every scenario 5/5 but M3 and T1 4/5 | every scenario 5/5 but S6 and T1 4/5 (T1 2/5 in #248's run) |
| frontier, as before | S13 0/5; S15p 3/5; BI1, BI2, BI3, S14 and the rest 5/5 | S13 0/5; S14, BI1 and BI2 4/5; the rest 5/5 |
| frontier, new (Q1–Q6) | Q3 4/5, the other five 5/5 | |

S9, S11 and S14 now approve by a tap (the harness's `Tap` step: the newest
card's group, as "Approve all" does), and S15p's "Suddenly" is code's pick.
The six new scenarios are the issue's cases as whole sessions:

| scenario | what it checks |
|---|---|
| Q1 | "wipe the kitchen project", then "yes": nothing is approved, code says to tap, the tap wipes it |
| Q2 | a question about something else leaves the card; its tap still works |
| Q3 | a new request while music's pick-one waits runs as asked; the card stays; its tap queues the album |
| Q4 | the task is finished after the question: the old card's tap trashes nothing and says so |
| Q5 | a step that waited on the pick runs when its card is tapped, an unrelated turn later |
| Q6 | the same question asked twice is one card; one tap trashes once |

Misses, none on the card path: M3's task got a wrong title ("clean the
record player to the music sorting project");
T1 is its known flake; Q3's one miss is the narrator's wording ("The items
added are…", an unbacked claim); S15p's two are the planner's (two asks to
music in one plan, queued twice on the pick; and a request music refused
without asking, so there was nothing to pick), where it was 5/5 before.
Run alone the same hour, twice each: 9/10 on main (one sample planned two
asks to music there too), 8/10 here.

Fleet smoke (`tests/test_fleet_smoke.py`, 3 samples each, real music and real
PCC on project-command-center#552's branch): S2, S3, S9, S15, S15p and BI3
all 3/3. S9 is the tap end to end: PCC arms the token, the card's tap redeems
it with no model turn, and Kitchen is in PCC's trash. (Its first run read 0/3
on the harness alone: the smoke's driver didn't count a tap's receipts.)

**What the first session run found.** On the code before the last change,
Q5 read 2/5: with a card waiting and a download running, the 12B filed
"what's due today?" as a `cancel`, and with no question in reach of a cancel
it went to the job and stopped the download. A cancel beside a card now
reaches a running job only by name (`control.run`), and gets one repair
unless the words say stop (`plan.cancels_a_card`). The State line also lost
its invitation to amend (Q4 4/5: "mark the groceries task as done" was
amended into the delete): code reads a correction itself
(`plan.changes_what_waits`), and with a card waiting the planner is no
longer offered `"about": "the waiting question"`. Q4 and Q5 are 5/5 on the
final code, and `card-read-beside-pick` went from 16/20 to 20/20.

## Who Glitch is (#253, 2026-11-24)

The speaker's direct answers carry a character sheet (`speaker.ABOUT_YOU`) and
one exception to the record rule: who it is needs no fact. Session evals,
gemma-4-12b:

| scenario | main | branch |
|---|---|---|
| W1 "what's your name?" | "I don't know my name" (live) | 40/40 |
| W2 "did you just add a task?" (nothing done) | n/a | 39/40 (the miss was the check's, fixed) |
| S16 "what did you just do?" | 8/10 | 30/35 |

S16's misses on both sides are one shape: the reply quotes the last reply
("I said "Added "water the plants"…"), true, and the claim check reads the
nested quote as a title. A first wording that restated the record rule read
S16 13/20; the shipped one keeps the old sentences and adds "asked what you
did, say what was done". Full run: gate all over floor except T1 2/5 (5/5 and
5/5 on rerun, the known flake); S14 read 2/5 on branch and 5/5, 2/5 on main.

## Glitch's voice (#256, 2026-11-24)

The vendored `personality-global.md` replaces the dry `narrator.PERSONA` in
every speaking prompt (narrator, job note, thread note, the speaker's direct
answers). The planner's prompt, the schema and the compiler are untouched, so
the plan-level evals were not run. The pinned request bytes
(`tests/test_request_bytes.py`) did not move: they pin a fixed message pair,
not the prompts.

Session evals, gemma-4-12b, GPU shared with two other eval runs (full run
4594 s, infra 0/12):

| | main | branch |
|---|---|---|
| gate | every scenario 5/5 but M3 and T1 4/5 (#251's run) | every scenario 5/5 but M3 4/5 and T1 15/20 |
| frontier | S13 0/5; S14 2/5 to 5/5; S15p 3/5; Q3 4/5; the rest 5/5 | S13 0/5; S14 3/5; the rest 5/5 (S15p, Q1–Q6, W1, W2 included) |
| claims backed | 223/225 | 240/242 |
| S16 | 8/10 to 30/35 | 5/5, 5/5 alone |
| T1 alone | 2/5 to 5/5 | 4/5 |
| M3 alone | 5/5 (same day) | 4/5 |
| S14 alone | 7/10 (same day; 3 "no card was waiting") | 4/5 (1 "no card was waiting") |

What the voice changed, beyond the words:

- **M3** lost one sample in each run to a true sentence the claim check reads
  as a download: “I've saved "I sort music on Sundays"” ("saved … music").
  Main says "I have remembered …" and reads 5/5. The check's, not fixed here.
- **S14**: two of the eight narrated replies called three date moves "marked
  as done" (0 of 7 on main the same day). One failed as an unbacked claim; the
  other listed the titles between "marked" and "done" and the check missed
  it. Small numbers, but it is a false claim the dry voice didn't make.
- Titles are still quoted exactly, mostly in straight quotes now. Undo
  offers, counts, weekdays and not-run reasons held (no new failure mode).
- Nearly every narrated reply opens with "yo,", "word," or "bet." (233 of the
  run's 405 replies), and the speaker's small talk stays flat ("Understood.",
  "I am functioning as intended.") whatever the prompt's layout: #257.

## Session eval flakes: S14, S16, T1 (#255, 2026-11-24)

Three misses, three causes; none is a tap racing a card. "no card was
waiting" is the harness's own text for a `Tap` with no card open (the route's
409s say other things), and it now names the note that arrived instead.

**S14.** The 26B sometimes summarises the schedule and proposes none of it
("3 garage tasks, Tue 24 Nov to Thu 26 Nov", `steps: []`). Code took that for
advice and posted it as a plain note: a plan described, no card, nothing to
approve. A person would see exactly that. A plan asked for (`think.wants_steps`,
from the person's words and the problem) and answered with no steps now gets
the one repair; still none, and the summary is the answer, as before.

| S14 | samples | note |
|---|---|---|
| before, this day (main) | 8/10 | both misses `how=answered`, no steps |
| after | 21/21 (6, 5 in the full run, 10) | the repair fired in 4 samples, a proposal each time |

Under contention there is a second, honest ending: with two other eval runs
holding the 12B, llama-swap never swapped and the 26B's call timed out three
times (600 s each), so the note was "couldn't finish … cut off 3 times". That
is the product as designed (no cross-app priority), and the harness now scores
it as infra, like a turn's dead provider. Seen once, in a sample of a stopped
run. The one "0 dated garage tasks this week" from the earlier runs was not
seen again in 31 samples and is unexplained; the fake tasks app does read a
list under a header line ("tasks:") as creates, which lands outside Garage
when the request never says the word.

**S16.** The claim check paired nested straight quotes left to right: 'I said
"Added "water the plants" for Wednesday."' read as the titles `Added ` and
` for Wednesday.`. It now reads the innermost spans when straight quotes
nest; a made-up inner title stays unbacked. Over the same 20 live replies:
old check 16/20, new 20/20. No prompt changed. The same reader took a saved
fact for a download ('I've saved "I sort music on Sundays"', M3 on the new
voice): "saved … music" no longer reaches through a quote.

**T1.** No order dependence: the planner's request for the second turn is
byte-identical alone and in a full run (a calendar and the words). The 12B
answers it with a `recall` or an ask to tasks, same bytes in (1/5, 9/20 and
0/5 asks in three runs). The fake tasks note says the same decision, "go with
the steel rack, not wood", and the check failed any reply holding "wood" as
`made up a decision`. Wood only as what was turned down now passes
(`chose_wood`); wood as the decision still fails. Over the same 20 replies:
old check 12/20, new 20/20. The planner prompt is untouched; the split is
its, and T1 no longer measures recall alone when it asks tasks.

Full runs, final code. Before the rebase on #258 (4741 s beside two other
eval runs, infra 0/12, claims backed 229/230): every gate scenario 5/5;
frontier S13 0/5 (the brief, as before), S15 and Q3 4/5, the rest 5/5. On
#258's voice (2010 s, infra 0/12, claims backed 237/237): every gate scenario
5/5 but S6 8/10 (the plan said "the Caribou song" and music asked which);
frontier S13 0/5, S15 4/5 and S15p 3/5 (the album question not asked, as in
#251), the rest 5/5: S9, S14, S16, M3, T1 and Q1–Q6 among them.

## A fresh app thread per ask (#262, 2026-11-24)

Seen live 2026-11-25: "give me a report of my tasks" asked three times in one
window went to one PCC thread, and PCC answered the later asks from the first
report in its history with no tool call: no `looked_up`, no `answer`, so
conductor narrated a summary instead of passing the report through (#241).
Every ask but an answer to the app's own question now opens a fresh thread
(CLAUDE.md). The planner's prompt, schema, compiler and validator are
untouched, and the plan-level evals only compile, so they were not run.

The fake tasks app now answers a read its thread already answered from that
history, with no look-up, as PCC did, and redeems undo handles from the
message rather than thread memory. S2r checks the reverse of #37 (a fresh
thread per turn), S15p that the pick went back to the thread that asked, and
the new R7 asks for the report twice. On main's code R7's golden script fails
as the live trace did ("turn 2: the app's answer wasn't passed on").

Session evals (gemma-4-12b, full run 2181 s, GPU shared with a PCC eval run
for part of it, infra 0/12, claims backed 257/257):

| tier | this run | before (#255 on #258) |
|---|---|---|
| gate | every scenario 5/5 but S6 4/5 | every scenario 5/5 but S6 8/10 |
| frontier | S13 0/5; S14, R1, R4, R7 4/5; R3 2/5; the rest 5/5 (S15, S15p, Q1–Q6) | S13 0/5; S15 4/5; S15p 3/5; the rest 5/5 (R1–R6 5/5 in #261's run) |

R1, R3 and R7's misses are one shape: the planner reads the tasks glance
(`look`) instead of asking, so nothing passes through. Same hour, n=10,
nothing else on the GPU:

| scenario | main | branch |
|---|---|---|
| R1 | 7/10 | 9/10 |
| R3 | 4/10 | 4/10 |
| R4 | 9/10 | 10/10 |
| R7 | new | 3/10 |

Every R7 miss is a turn compiled as `look:tasks`; all 13 turns that asked
tasks passed its answer. The split is the planner's, on main too (#264).

Fleet smoke (real PCC at `74157fc`, its main with v1.3 answers; real music;
3 samples each): R1, R3 and R7 3/3 (R7: PCC's passed answer both times), S2,
S3, S9 and BI3 3/3. **S15 and S15p regress.** Same hour, n=5: main S15 5/5,
S15p 4/5; this branch S15 2/5, S15p 2/5 (1/3 and 0/3 in the first run). One
cause: on a fresh thread the app's model reads conductor's v1.2 context refs
(its own entities from this window) as the target, where the thread's
history used to say what they were (#263):

- music, "download the other album by Caribou":
  `download_album(album_id=<Honey>, other_than=<Honey>)`, so Honey is queued
  again;
- PCC, "add a task to sort that album this weekend", refs [album "Suddenly",
  task 'Sort music album "Honey"']: it copies the task's title.

The session evals' fake apps don't read refs that way, so S15 and S15p hold
there.

### An ask that fills a `{sN}` carries its refs alone (#263)

#263's first option: an ask whose `{sN}` carries refs sends those alone in
its v1.2 `context`, without the app's own window entities. Any other ask
keeps them: one with no `{sN}`, or one filled by an answer, a pick or a
recall, which carry a title and no ref (giving those a ref would have turned
them into "that task" pointers for tasks, #204). The new route test fails on
the code before it with exactly the real fleet's refs: [album "Suddenly",
task "sort Honey"].

Fleet smoke, n=5, real PCC at `d02769b` (its main, now with #559's look
again) and real music `43e49eb`:

| scenario | main (`74157fc`) | #262 alone | with #263 |
|---|---|---|---|
| S3 | | 3/3 | 5/5 |
| S15 | 5/5 | 2/5 | 1/5 |
| S15p | 4/5 | 2/5 | 1/5 |
| R1 | | 3/3 | 5/5 |
| R7 | | 3/3 | 5/5 |

PCC's half is gone: no task copied the Honey title (2 of 8 misses before).
**S15 and S15p still regress, on music's half alone**: all eight misses
queue Honey again, and 6 of 8 of music's "download the other album by
Caribou" calls were `album_id=<Honey>, other_than=<Honey>`. That ask fills no
`{sN}`, so it keeps music's own window entities, as scoped (#266).

Session evals, the scenarios that send v1.2 context (n=5, gemma-4-12b, 292
s, infra 0/12, claims backed 70/70), against #262's full run:

| scenario | #262 alone | with #263 |
|---|---|---|
| T1 (gate) | 5/5 | 5/5 |
| S3, S15, BI3 | 5/5 | 5/5 |
| S15p | 5/5 | 4/5 (two asks to music in one plan, the known planner miss) |
| R1 | 4/5 | 3/5 |
| R2, R5, R6 | 5/5 | 5/5 |
| R3 | 2/5 | 4/5 |
| R4 | 4/5 | 4/5 |
| R7 | 4/5 | 2/5 |

Every R1, R3 and R7 miss is again a turn compiled as `look:tasks` (#264); R4's
is its answer listing what's due rather than the new task, as before.

### Music's guard (#266, music#123)

Music now drops an `album_id` that equals `other_than`, so "the other album"
runs its held check. Fleet smoke, n=5, this branch against PCC `d02769b` and
music#123: S15 4/5, S15p 4/5 (main 5/5, 4/5). No music call passed the album
to skip as the pick. Both misses are the planner's: a `recall` filled `{s1}`
with Honey and asked music to "download the album I just mentioned".

## Qwen4-35B-A3B, both suites (2026-12-04, a candidate, not shipped)

Every role thinking at `xhigh`, no time limit anywhere (#287), its own
sampling, prompts and cases unchanged from the 12B's. The think lane was
**not** Qwen4 in these runs: `conductor_think_model` still defaulted to
gemma-4-26b-a4b (16 calls), and the thinker sent no effort level.

Plan-level evals (n=20, 4 h 34 m), score and first try, against the 12B's
last gate above (#251):

| group | floor | qwen4 | gemma-4-12b |
|---|---|---|---|
| golden | 0.8 | 439, 433 /440 | 400, 400 /420 |
| cross | 0.8 | 157, 156 /160 | 154, 101 |
| ref | 0.85 | **101, 94 /140** | 139, 139 |
| control | 0.8 | 166, 126 /180 | 180, 136 |
| cards | 0.8 | 116, 116 /120 | 118, 100 |
| memory | 0.8 | 318, 318 /320 | 309, 302 |
| knowledge | 0.65 | 60, 59 /60 | 60, 60 |
| hard | 0.5 | 20, 19 /20 | 20, 20 |
| self | 0.55 | 100, 100 /100 | 98, 98 |
| mixed | 0.85 | 200, 183 /200 | 198, 178 |
| long | 0.7 | 152, 152 /160 | 160, 151 |
| stale | 0.8 | 100, 100 /100 | 100, 100 |

- `golden` includes `chess-analysis`, which the 12B scores 0/20.
- **`ref` is the only red group.** `s7-dennis` 0/20: it never turns the
  misheard "dennis" into the dentist. `ref-ambiguous` 12/20 and
  `group-named-ones` 14/20: it asks before a destructive or two-way read
  where a case wants the app to get the words.
- **`control`:** `cancel-nothing-running` 7/20. With nothing running, it
  asks what to cancel instead of planning `cancel`.
- `long-mixed-dentist` 12/20 is `long`'s only miss.

Session evals (`CONDUCTOR_AGENT_EVALS=1 CONDUCTOR_FRONTIER_EVALS=1`):
**127 of 128** in 2 h 21 m, infra 0/12, claims backed 244/250 (98%).

- **Gate:** 15 of 16 at 5/5 or `UNDECIDED`. The one red: **S6** 2/5. It
  said "'Odessa' by Caribou's in the library, filed under unsorted", and the
  song was in no folder. T1 15/20 (`UNDECIDED`): "'garage shelves' already
  has that call logged" read as a `create` claim with no receipt.
- **Frontier (measured):** S15 and S15p 2/5: it queued Honey and created the
  sort task though music could not say which album. S14 and Q5 2/5: the
  think lane's plan came back as a note, not the card the scenario waits
  for, and those calls were the 26B's (see above). R6 2/5: it reported a mangled task title honestly, and the week's
  list it gave lacked "groceries". Everything else was 4/5 or 5/5.
- Turns took about 30-90 s with every role thinking.

**Qwen4 is the default since 2026-12-05**, for every role and the think lane
(`llamacpp_model`, `conductor_think_model`). The think call now passes its
role, so the `think` phase's level goes out (`reasoning_effort: xhigh`).

## Eval scope: 5-first plan sampling, tags, a smoke set (#309, 2026-12-14)

Per `../agent-standard/eval-scope.md`. Nothing the model is sent changed.

- **Sampling.** Each plan case takes a block of 5; the group is decided as
  one pool (`evalstats.decide`); while it is UNDECIDED every case of the
  group, not only the ones that missed, takes another 5, up to 20.
  `CONDUCTOR_PLAN_BLOCK_RUNS` (5) and `CONDUCTOR_PLAN_MAX_RUNS` (20) set it;
  `CONDUCTOR_PLAN_SAMPLES=n` forces a flat n (A/Bs, `eval_campaign.sh`). The
  held-out set samples the same way as its one pool. The group line now says
  its decision and `n=…/case`.
- **Tags.** Plan cases carry `app(name=…)` and `step(kind=…)`, read from
  their expected shapes; session scenarios carry `touches(path=…)`
  (`TOUCHES` in `test_session_evals.py`). `-m` picks plan cases inside their
  groups; each group is pooled over the cases picked.
- **Smoke set** (`-m smoke`), one per main route, 7 min 40 s on an idle GPU
  (every case at 5/5, none escalated):

| case | route | why |
|---|---|---|
| S1 (session) | a read | the commonest question, end to end: look or ask, the app's answer passed through (#241) |
| S2 (session) | an ask that writes | plan, delegate, receipt, narrator, claims held to receipts |
| S9 (session) | a destructive ask's card and tap | the one path where a write waits on the person (#251) |
| M1 (session) | memory | a fact saved from the person's words, used on another day (#81, #82) |
| `chess-play` | `open` | the handoff route |
| `refuse-weather` | a direct answer | decline, out of the fleet |
| `s3-album-task` | cross-app `{s1}` | data flow between steps (#72); its session S3 is frontier and slow |
| `s11-undo` | a control step | undo over the ledger (#74) |

- **Level 0** is `tests/test_request_bytes.py`: three canonical turns ("what's
  due today?", "add a task to water the plants tomorrow", "what did you just
  do?") through the route and the shipped provider over a fake server, the
  fixture fleet and a fixed clock, pinned in
  `tests/fixtures/canonical_turn_requests.jsonl` (planner ×3, narrator ×2,
  speaker). `CONDUCTOR_UPDATE_FIXTURES=1` re-records.

### The plan suite under the new sampling (qwen4-35b-a3b, `9696488`)

Score and first try, against the 2026-12-04 n=20 run above:

| group | floor | n/case | 5-first | n=20 (2026-12-04) |
|---|---|---|---|---|
| golden | 0.8 | 5 | 110, 110 /110 | 439, 433 /440 |
| cross | 0.8 | 5 | 39, 39 /40 | 157, 156 /160 |
| ref | 0.85 | 5 | **23, 21 /35** | **101, 94 /140** |
| control | 0.8 | 5 | 43, 33 /45 | 166, 126 /180 |
| cards | 0.8 | 5 | 28, 28 /30 | 116, 116 /120 |
| memory | 0.8 | 5 | 80, 80 /80 | 318, 318 /320 |
| knowledge | 0.65 | 5 | 15, 15 /15 | 60, 59 /60 |
| hard | 0.5 | 5 | 4, 4 /5 | 20, 19 /20 |
| self | 0.55 | 5 | 25, 25 /25 | 100, 100 /100 |
| mixed | 0.85 | 5 | 50, 45 /50 | 200, 183 /200 |
| long | 0.7 | 5 | 37, 36 /40 | 152, 152 /160 |
| stale | 0.8 | 5 | 25, 25 /25 | 100, 100 /100 |

- **500 samples, against 2,000**: every group decided on its first block, so
  none escalated. Wall time 3 h 29 m, but the GPU was shared with three other
  apps' eval runs until about 13:05: golden alone took 83 min (p50 47 s per
  call). The uncontended stretch (cards to stale, 280 samples in 37 min) runs
  at about 8 s a sample, as on 2026-12-04, so the suite alone is about
  70 min, against 4 h 34 m.
- **`ref` is red, as at n=20**: `s7-dennis` 0/5 (never the dentist),
  `ref-ambiguous` 3/5, `group-finish-garden-tasks` and `group-named-ones` 3/5
  each (an `ask_user` before the ask), `s6-that-song` 4/5. No group that was
  green at n=20 is red here.
- Other misses: `cancel-nothing-running` 3/5 (asks what to cancel, as
  before), `card-yes-and-more` 3/5, `long-mixed-dentist` 2/5 (drops the
  pick), `cross-three-reads` and `s14-plan-week` 4/5 each.
