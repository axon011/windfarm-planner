# Wind-Farm Installation Planner

**Scheduling the construction of a 12-turbine wind farm for lowest cost, against 20 years of hourly wind.**

You cannot lift a 90-metre tower section in a gale. Every crane lift has a wind
limit, cannot be paused once started, and mostly has to happen inside working
hours. Those three rules interact, and their interaction — not the optimisation —
is what makes this hard.

The tool searches all 48 candidate campaigns (12 start months × 1–4 main cranes),
prices each one against every historical weather-year, and recommends the plan
that survives a bad year best. On the bundled dataset it finds **€3.56M / 64 days
against the obvious plan's €5.59M / 189 days — a €2.02M saving, found by deciding
*when* to build rather than by working faster.**

![The recommended plan](docs/img/plan.jpg)

---

## The problem, precisely

Formally this is a **resource-constrained project scheduling problem (RCPSP) under
weather uncertainty** — NP-hard, with a feasible region that moves with the wind.

Every task in the build is gated by up to three things at once:

| | Constraint | Why it bites |
|---|---|---|
| 1 | **Working hours** | most activities run Mon–Sat 08:00–20:00 only |
| 2 | **Uninterruptible** | a crane lift cannot pause — it needs one *unbroken* block |
| 3 | **Wind** | each activity has a gust ceiling (blades ≤ 8 m/s, upper lifts ≤ 9) |

Alone, each is trivial. Together they make feasibility scarce and combinatorial.
The worked example is the whole problem in one line: a **5-hour lift under a 9 m/s
ceiling can start no later than 15:00** — a calm window opening at 17:00 is
worthless, because five continuous hours will not fit before the site closes. On
the bundled wind series only **13.3%** of hours can legally start that lift.

That is why the investment here goes into an exact, auditable feasibility kernel,
and why the optimiser is deliberately modest.

---

## The result

Every plan is replayed across each of the 19 usable weather-years, so the output
is a distribution, never a point estimate.

| Plan | P50 | P90 | Days | Completed |
|---|---|---|---|---|
| **Jun · 2 cranes** (recommended) | **€3.56M** | €4.08M | **64** | 19/19 |
| May · 2 cranes | €3.72M | €4.08M | 78 | 19/19 |
| Jun · 3 cranes | €3.64M | €4.23M | 50 | 19/19 |
| Jul · 2 cranes | €3.77M | €4.20M | 72 | 19/19 |
| Nov · 1 crane (the obvious plan) | €5.59M | €6.04M | 189 | 19/19 |

Three things worth pulling out of that table:

**Cheapest and fastest are different plans.** A third crane finishes 14 days
sooner and costs €80k more. The tool says so rather than hiding it — you pick.

**The winner is chosen on a bad year, not an average one.** June·2 and May·2 are
near-identical at P50, but June holds a tighter P90. Ranking on typical cost alone
would pick the plan that hurts more when the weather turns.

**Why a second crane pays for itself.** It costs €220k to mobilise plus €14k/day,
and it still wins — because the dominant cost is not the crane, it is the *site*
standing idle at €8.5k/day. Compressing 189 days to 64 saves more than the crane adds.

### How close to optimal?

A relaxation that removes weather entirely gives a hard lower bound of **€2.90M**.
The recommended plan sits **19%** above it; the naive November plan sits 44% above.
Most of the remaining gap is the bound's own generosity — it assumes impossibly
perfect weather-packing — so it is an honest ceiling on how much is left, not
proven waste.

![Verification and the full search](docs/img/verification.jpg)

---

## Where AI is used, and where it deliberately is not

This was the central design judgement, so it is worth stating plainly.

**No LLM decides when a crane lifts.** The scheduling is a deterministic simulator
over an hourly wind series. Same inputs, same plan, every time — and `audit()`
re-proves the result from scratch afterwards.

**The LLM sits at the human edges only**, where language genuinely is the problem:

- **Rules in plain English.** A user types *"no work on Saturdays"*. The model's
  only freedom is choosing which registered check type that maps to — a
  schema-constrained decision. The result is shown as a typed spec, priced by a
  real engine re-run, and only applied once a human approves. If a sentence
  cannot be translated faithfully, the system says so rather than inventing a
  number. **The failure mode is "no rule", never "wrong rule".**
- **Ask the plan.** "Why is turbine 7 late?" is answered from the computed
  schedule. Only aggregates cross the boundary; the cost model never leaves the
  process.

Note what the Rules tab does below: every constraint is labelled with its
provenance — **WORKBOOK** (came from the data) versus **ASSUMPTION** (a modelling
choice I made). A user can see which is which, and switch the assumptions off.

![Rules with provenance](docs/img/rules.jpg)

---

## Verification

Cost engines are easy to get quietly wrong, so correctness is checked three
independent ways rather than asserted:

1. **`audit()`** independently re-proves every schedule it produces — all 286
   tasks of the recommended plan against precedence, per-crane serialisation, and
   hour-by-hour constraint compliance, with zero violations. It uses the same
   plug-in checks the scheduler used, so a user-added rule gets audited too.
2. **`verify_engine.py`** is a clean-room recompute: it reads the raw Excel cost
   sheet directly, rebuilds the total from first principles, and compares against
   the engine **to the euro**. It also proves sensitivity invariants — raise the
   crane rate €1,000/day and the total must rise by exactly €1,000 × crane-days —
   and then *lists the assumptions it cannot prove* instead of burying them.
3. **The test suite** pins structural facts, not just numbers: the 15:00 latest
   legal start; more allowed hours must never cost more; the lower bound must
   never exceed the achieved cost.

That third category matters most. The engine's numbers are only "correct"
relative to its inputs and rules — not validated against a real invoice — and the
verifier says so out loud.

---

## Architecture

```
 data/ExecutionData.xlsx ─┐
                          ├─► workbook.py ──► Workbook (typed, Pydantic-validated)
 data/WindData.csv ───────┴─► winddata.py ─► hourly series
                                                  │
                              weather.py ── WindField          ◄── weather seam
                                  │  feasibility predicate
                                  ▼
                              scheduler.py ── run() → [Scheduled] + audit()
                                  │           per-unit crane queues
                                  ▼
                              cost.py ── total + per-turbine
                                  ▼
                              risk.py ── P50/P90 across 19 weather-years
                                  ▼
                              optimize.py ── recommendation + optimality floor
                                  ▼
                   explain.py ──► llm.py (aggregates only) ──► demo/ UI
```

One-way and deterministic: data in, schedule out, cost, risk, recommendation.
Three seams are deliberate — the weather source, the resource model, and the
data-safety boundary in front of the LLM — so each can be swapped without
touching the rest. Swapping historical hindsight for a live forecast means
implementing one interface.

| Module | Does |
|---|---|
| `planner/workbook.py` | Parses the project workbook once into a validated model. Single source of truth; a structural change fails loudly. |
| `planner/weather.py` | Turns wind + calendar + rules into an hourly feasibility predicate per activity. |
| `planner/rules.py` | Plain-English rule → typed spec → plug-in check used by scheduler *and* auditor. |
| `planner/scheduler.py` | List scheduler over a 6-rule tie-break portfolio; cranes are single-server queues. |
| `planner/cost.py` | Cranes per physical unit, site, security, labour, crew mobilisation at peak deployment. |
| `planner/risk.py` | Replays a plan across every historical year; classifies failures instead of dropping them. |
| `planner/bounds.py` | Weather-free lower bound, so "near-optimal" is measured, not asserted. |

One design note worth calling out: a plain greedy scheduler with a single
tie-break runs up to 13% over in stormy years, so `run_best()` executes six
deterministic tie-break rules and keeps the cheapest. That is a portfolio, not a
heuristic gamble — it can never be worse than any single rule.

---

## Quickstart

```bash
pip install -r requirements.txt

python -m planner.workbook      # parse + validate the project data
python -m planner.scheduler     # build one schedule, audit it
python -m planner.cost          # price it
python -m pytest -q             # 15 tests

python verify_engine.py         # independent clean-room cost check
python -m uvicorn demo.server:app --port 8600   # the UI above
```

The natural-language layer is optional and off by default — set
`WINDPLAN_LLM=api` with an Anthropic key to enable it. Everything else runs
offline, and the engine computes every number either way.

---

## About the data

`data/ExecutionData.xlsx` and `data/WindData.csv` are **synthetic**, generated by
the two scripts beside them:

- **`make_wind_data.py`** — 20 years of hourly wind from a documented model:
  Weibull marginal, seasonal cycle, AR(1) hourly persistence, year-to-year
  variation. Each property earns its place. Independent hourly draws, for
  instance, would hand out a fresh calm window nearly every day and make the
  central constraint evaporate; persistence is what makes calm weather arrive in
  blocks you have to wait for.
- **`make_execution_data.py`** — the project definition: activities, durations,
  precedence, crane and crew assignments, wind limits, and the cost book.

Regenerate either with `python data/make_*.py`. Because the engine treats the
workbook as its single source of truth and hard-codes none of it, real project
data can be dropped in and everything runs unchanged.

---

## About this project

Built solo — engine, analysis and interface. `docs/ANALYSIS.md` is the problem
analysis, written before any code; `docs/DESIGN.md` is the design derived from it.

## Licence

MIT — see `LICENSE`.
