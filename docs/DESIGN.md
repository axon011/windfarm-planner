# SYSTEM DESIGN

*Read `ANALYSIS.md` first (what the problem is). This is how the engine is built for
it — derived deliberately from what the first implementation taught, so every lesson
is designed-in up front instead of discovered again as a bug.*

## 0. Why a second build

The first implementation works and produced trustworthy numbers. The second is
**the same architecture re-derived on purpose**: the things the first one learned
by hitting bugs, changing its mind, and being picked apart in review are encoded
here as principles before a line of engine code. Nothing here is novelty for its
own sake.

## 1. Design goals

| Goal | What it buys |
|---|---|
| Exact, validated constraint core | the constraint interaction is the real problem; everything downstream rests on it |
| Documented, defensible trade-offs | every architectural choice can be argued for out loud, not just asserted |
| AI at the edge, deterministic engine | the maths is deterministic and checkable; the LLM only narrates |
| Two-tab UI, plain-English answers | a non-technical colleague can act on it without reading code |
| Validation, audit, data-safety, cost meter | the failure modes are named and instrumented, not hoped away |
| Weather-risk-decision framing | it answers the question behind the question, not just the literal ask |

## 2. What the first build taught → principles baked into the second

| First-build observation (bug / critique / result) | Principle designed-in here |
|---|---|
| 2nd crane gave €0 saving — relocations serialised all main-crane work | **Every physical resource is its own single-server queue** (per-unit crane keys + per-unit relocation chains) |
| A single shared crew defeated the 2nd crane entirely | **Crews are dedicated (one per task per turbine), unlimited supply** — no pooled option; resources are unlimited but mob-cost-limited, so crane count is a **decision variable**, not a toggle |
| A "stormy year" was really the wind record ending | **Classify failures**: data-boundary (runway guard) vs genuine weather; never silently drop a year |
| Chat broke on consecutive / meta questions | **LLM strictly at the edge**: deterministic keyword routing *before* any call; `ask()` never raises; meta intent first |
| Code hard-coded "Main Crane is dominant" | **Never hard-code a claim the data should decide** — top driver read from the breakdown live |
| Hand-transcribed constants, spot-checked only, two sources of truth | **Single source of truth**: parse the workbook once into a Pydantic-validated model; full-field drift guard |
| UI levers desynced from the shown plan | **Explicit UI state discipline** (staged `_pending` writes, keyed widgets) |
| Exact solvers waste effort on a problem this shape | **Greedy simulator + small policy search + calm-wind reference cost** for comparison, not an MILP. The reference is not a proven bound |
| "What if you had a live forecast?" | **A single weather seam** (`WindField`) so historical-hindsight and a production forecast are interchangeable |

## 3. Regression targets (reference numbers)

These are the current verified outputs, computed from the synthetic dataset in
`data/`. The engine is correct only if it reproduces them (±rounding). Compare them by
re-running the search: the test suite does not assert the euro amounts or day counts.

What the tests do assert: the 15:00 latest start; a startable fraction between 5% and 25%;
clean audits for three May schedules in 2018 weather; that the six-rule portfolio costs no more
than the default rule in one November case; that June has a lower P50 than November with 1 crane;
that 2 cranes beat 1 and 3 for a May start; that extra or removed working time moves the cost the
right way; a sane range for the calm-wind gap; and the bound estimate in two weather-years.

The reference numbers:

- Worked example: latest legal start for a 5 h ≤9 m/s lift = **15:00**; startable
  fraction on the bundled series ≈ **13.3%** of hours.
- Naive (15 Nov start, 1 main crane): **P50 €5.59M · P90 €6.04M · P50 span 189 days**, feasible **19/19** weather-years.
- Recommended, best robust of all 48 searched (15 Jun start, 2 main cranes):
  **P50 €3.56M · P90 €4.08M · P50 span 64 days**, feasible **19/19** — a **€2.02M**
  saving on the naive plan.
- Hindsight caveat: the plan is chosen and scored on the same 19 weather-years (in-sample).
- Runner-up shape check: May·2 = €3.72M / 78 d; Jun·3 = €3.64M / 50 d (faster,
  dearer — cheapest and fastest are different plans); Jul·2 = €3.77M / 72 d.
- Calm-wind reference cost (the same greedy scheduler under constant calm wind, not a proven
  lower bound): **€2.90M**. The recommended plan's P50 is 23% above the reference. As a share of
  the plan's own cost, (P50 − reference) / P50, the gap is 18.6%. For the naive plan that share is
  44%, against its own reference (€3.14M).
- Single-year deterministic (2020 weather): Nov / 1 crane = **€6.32M · 191 d**.
- A summer start is cheaper and shorter than a November start, at every crane count.
- The recommended plan passes `audit()` in 2018 weather with zero violations (286 tasks). The
  19-year sweep does not run the audit.

## 4. Architecture — a one-way pipeline with three seams

```
 data/ExecutionData.xlsx ─┐
                          ├─► planner/workbook.py ──► Workbook (typed, validated) ┐
 data/WindData.csv ───────┴─► planner/winddata.py ─► DataFrame                    │
                                                                                  ▼
                                 planner/weather.py  ── WindField  ◄════ SEAM 1 (weather)
                                        │  feasibility predicate (A/B/D)
                                        ▼
                                 planner/scheduler.py ── run() → [Scheduled], audit()
                                        │           resource keys ◄═ SEAM 2 (single-server)
                                        ▼
                                 planner/cost.py ── compute() → total + per-turbine
                                        ▼
                                 planner/risk.py ── sweep() → P50/P90 across 19 years
                                        ▼
                                 planner/optimize.py ── recommend() + calm-wind reference
                                        ▼
                        ┌───────────────┴───────────────┐
                        ▼                                ▼
              planner/explain.py (why-traces)      SweepResult.summary() ◄═ SEAM 3 (data-safety)
                        ▼                                ▼
                        └──────────► planner/llm.py (LLM narration, metered) ◄─ aggregates only
                                        ▼
                                 demo/server.py (decider tab + auditor tab)
```

The pipeline is **one-way and deterministic**: data in → schedule → cost → risk →
decision → explanation. The LLM hangs off the side and only ever reads the
aggregate summary.

### The three seams (where flexibility lives)
1. **Weather seam — `WindField`.** The scheduler asks it one question: *"is hour i
   feasible for this activity?"* It doesn't know or care whether the answer comes
   from the 19-year synthetic record (today) or a live forecast / GraphCast-class model
   (production). Swapping weather source = swapping this object. No scheduler change.
2. **Resource seam — string keys.** Cranes and crews are both just single-server
   queues addressed by a key (`Main Crane#u0`, `Installation Worker#Main Crane#u0`).
   Adding a crane, splitting a crew, or pooling crews is a change in *how keys are
   minted*, nothing else. This is what makes the crane-count and crew-model levers
   one-liners.
3. **Data-safety seam — the aggregate summary.** A small aggregate (`SweepResult.summary()`) is what the chat narration is built on;
   the wind rows never cross. Two paths send more: rule translation sends the typed sentence,
   and `llm.extract_costs` sends a pasted quote plus the current € value of each cost field. Security is an architectural boundary, not a library.

## 5. Component contracts

| Module | Responsibility | In → Out | Key decision (Δ from the first build) |
|---|---|---|---|
| `planner/workbook.py` | Parse+validate the Excel | path → `Workbook` | **Parse-once Pydantic model, full-field validation** (was hand-transcribed constants) |
| `planner/winddata.py` | Load the wind series | csv → DataFrame(+hour/dow/month) | lru-cached; skip units row |
| `planner/weather.py` | Feasibility predicate | `WindField`, from_i, activity → (start,end)\|None | vectorised sliding-window masks; A/B/D; holidays; **validated vs worked example** |
| `planner/scheduler.py` | Place all ~290 tasks | policy → `[Scheduled]`; `audit()` | **multi-rule** resource-pipelined (6 tie-break rules, keep cheapest — measurably better than plain greedy, deterministic); per-unit keys; unlimited crews; audit re-checks a finished schedule with the same rule checks |
| `planner/cost.py` | Price a schedule | `[Scheduled]` → total + per-turbine + buckets | every € → workbook cell; **top driver data-driven** |
| `planner/risk.py` | Weather distribution | policy → P50/P90 + `summary()` dict | 19-year sweep; **runway guard classifies failures** |
| `planner/optimize.py` | Decide + compare | months, crane counts → recommendation; reference cost/gap | grid × robust score `P50+λ(P90−P50)`; **calm-wind reference cost** (same heuristic, constant wind; not a proven bound; called `floor` in the code) |
| `planner/explain.py` | Causal why-traces | schedule, target → chain | DAG walk; weather vs resource attribution |
| `planner/llm.py` | LLM at the edge | question, summary → text | **route before call; aggregates-only; ledger; never raises** |
| `demo/server.py` | Two-tab UI | — | decider tab + auditor tab; levers; theme |

## 6. Cross-cutting decisions

- **Single source of truth.** Values live in the workbook; code holds only a
  name→key slug map and the archetype interpretation. Full-field validation on load.
- **Determinism.** No RNG in the core; seed anything that needs it (a future GRASP
  pass). Same inputs → identical schedule → reproducible numbers.
- **Validation ≠ audit.** `weather.validate_worked_example()` checks that the *kernel*
  reproduces a hand-computed case; `scheduler.audit()` re-checks a finished *schedule* using
  the scheduler's own rule checks, so it would not catch an error in a rule check. Both
  run in the tests and are shown in the auditor tab.
- **Resources: unlimited, mob-cost-limited.** Crews are dedicated —
  one per task per turbine, scaling with parallelism; no pooled option. Crane count is a
  **decision variable** the optimiser searches (1–4; more than 4 is not searched). The 48-plan
  search ranks June with 2 main cranes first, and a test checks that 2 beats 1 and 3 for a May
  start. That is the best plan found, not a proven optimum. Mob cost vs time-on-site is *the* trade the optimiser weighs.
- **Scheduler = multi-rule, not plain greedy.** Over the 19 synthetic weather-years, the
  default rule alone costs up to 14.6% more than the cheapest of the six for Nov / 1 crane, and up
  to 6.5% more for Jun / 2 cranes. A portfolio of 6 deterministic tie-break rules
  keeps the cheapest schedule, so it never costs more than any single one of those rules.
  Plain greedy for the broad optimiser search; multi-rule to refine the winning plan.
- **LLM boundary.** Cheap model (Haiku-class), keyword routing, cache-by-hash,
  ledgered spend, graceful offline fallback; aggregates cross, plus the text paths listed in §4 seam 3.

## 7. Non-functional budgets

- **Performance:** one schedule < 1 s; a 19-year sweep a few seconds (vectorised
  masks + lru_cache). The 48-plan search (12 months × 1–4 cranes) takes about 2 minutes cold.
- **AI cost:** ~$0.001/call for rule translation (Haiku), cached, with a live meter — the narration layer is
  rounding error against the engine, and it stays that way by design.
- **Data-safety:** aggregates-only across the LLM boundary.
- **Deployability (design-only):** containerise → a managed container service;
  secrets in a vault; SSO auth; the assistant could surface inside whatever chat
  tool the commercial team already lives in. Stated as roadmap, not built.

## 8. Deferred, explicitly

Turbine-order optimisation (identical turbines), exact MILP/CP-SAT, mid-project
demob/re-mob, equipment failure, live forecast feed, multi-site. Each is a stated
assumption, and §4's seams make each a localised future change, not a rewrite.

## 9. Build order (each gated by the one before)

1. `planner/workbook.py` — data layer
2. `planner/winddata.py` — wind loader
3. `planner/weather.py` — constraint kernel + worked-example validation
4. `planner/scheduler.py` — greedy scheduler + audit
5. `planner/cost.py` — cost engine
6. `planner/risk.py` + `planner/optimize.py` — sweep, recommender, calm-wind reference
7. `planner/explain.py` + `planner/llm.py` — why-traces + LLM boundary
8. `demo/server.py` + `tests/` — UI + test suite (what it asserts is listed in §3)

## 10. How we know it's right

The §3 regression targets are the acceptance test. The build is done when: the
worked example validates, the audited schedules are clean, the naive and seasoned numbers
reproduce within rounding, and the optimiser recommends the summer/2-crane plan and
reports its gap to the calm-wind reference cost. Only then does it ship.
