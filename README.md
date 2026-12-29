# Wind-Farm Installation Planner

**Scheduling the construction of a 12-turbine wind farm for lowest cost, against 19 usable years of synthetic hourly wind.**

You cannot lift a 90-metre tower section in a gale. Every crane lift has a wind
limit, cannot be paused once started, and mostly has to happen inside working
hours. Those three rules interact, and their interaction — not the optimisation —
is what makes this hard.

The tool searches all 48 candidate campaigns (12 start months × 1–4 main cranes),
prices each one against every weather-year in the series, and recommends the plan
that survives a bad year best. On the bundled synthetic dataset it finds **€3.56M / 64 days
against the obvious plan's €5.59M / 189 days — a €2.02M saving, found by deciding
*when* to build rather than by working faster.** The weather is synthetic and the
plan is chosen and scored on the same 19 years, so these are in-sample numbers
(see [Limits of the result](#limits-of-the-result)).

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
| 3 | **Wind** | each activity has a wind ceiling (blades ≤ 8 m/s, upper lifts ≤ 9), checked against the hourly mean wind speed, not against gusts |

Alone, each is trivial. Together they make feasibility scarce and combinatorial.
The worked example is the whole problem in one line: a **5-hour lift under a 9 m/s
ceiling can start no later than 15:00** — a calm window opening at 17:00 is
worthless, because five continuous hours will not fit before the site closes. On
the bundled wind series only **13.3%** of hours can legally start that lift.

That is why the investment here goes into an exact, auditable feasibility kernel,
and why the optimiser is deliberately modest.

---

## The result

Every plan is replayed across each of the 19 usable weather-years (2007 to 2025 of
the synthetic series; the two partial years at either end are dropped), so the
output is a distribution over 19 samples, never a point estimate.

The 48-plan search (12 start months × 1–4 cranes) is run by the demo server
(`demo/server.py`, `_search`). From the command line, the same table comes from
`recommend(months=range(1, 13))` in `planner/optimize.py` (about 2 minutes on one
laptop). `python -m planner.optimize` searches only 16 plans (months 3, 5, 7, 11)
and does not include June, and `recommend()` with its defaults covers months 3 to
11 (36 plans). No results file is committed, so the table is regenerated, not
checked in.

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

**The winner is chosen on a robust score, P50 + 0.5 × (P90 − P50).** June·2 and
May·2 have the same P90 (€4.08M in the table; May is lower by about €100). June wins
because its P50 is €154k lower and it finishes 14 days sooner, not because it holds a
tighter bad-year tail.

**Why a second crane pays for itself.** It costs €220k to mobilise plus €14k/day,
and it still wins — because the dominant cost is not the crane, it is the *site*
standing idle at €8.5k/day. Compressing 189 days to 64 saves more than the crane adds.

### How far above a calm-wind run?

The calm-wind reference cost is the same list-scheduling heuristic run under constant calm
wind (5 m/s, below every lift limit), with working hours still applied
(`perfect_weather_cost` in `planner/optimize.py`). It is not a proven
lower bound: a better scheduler could beat it, so it does not show how close the plan is
to optimal.

For the recommended plan it is €2.90M against a P50 of €3.56M. The plan
costs **23% more** than the reference (3.56 / 2.90). `optimality_gap` reports the same gap
as a share of the plan's own cost, (P50 − reference) / P50, which is **18.6%**. The code
calls the reference `floor`. The naive November plan has its own reference (€3.14M): it
costs 78% more, or 44% as a share of its own cost. The reference has no weather waiting
at all, so the gap is not a measure of how much could still be saved.

![Verification and the full search](docs/img/verification.jpg)

### Limits of the result

- **Synthetic wind.** `data/WindData.csv` comes from `data/make_wind_data.py` (a
  Weibull/AR(1) model), not from measurements. It has 20 years of hourly rows from
  2006-05-01, of which 19 calendar years are complete enough to use.
- **In-sample, with hindsight.** The recommended plan is picked on the same 19 weather
  years it is then scored on. Nothing is held out, and each year is scheduled with
  perfect knowledge of that year's wind. A real out-of-sample test would choose the
  plan on some years and report on others; that is not done here.
- **The objective ignores the cost of waiting** and the site access date is parsed but
  not enforced; both affect the headline saving.
- **Synthetic costs.** The cost book is also generated (`data/make_execution_data.py`),
  and the engine is not validated against a real invoice.

---

## Where AI is used, and where it deliberately is not

This was the central design judgement, so it is worth stating plainly.

**No LLM decides when a crane lifts.** The scheduling is a deterministic simulator
over an hourly wind series. Same inputs, same plan, every time, and `audit()`
can re-check a finished schedule against the same rules.

**The LLM sits at the human edges only**, where language genuinely is the problem:

- **Rules in plain English.** A user types *"no work on Saturdays"*. The model's
  only freedom is choosing which registered check type that maps to — a
  schema-constrained decision. The result is shown as a typed spec, priced by a
  real engine re-run, and only applied once a human approves. If a sentence
  cannot be translated faithfully, the system says so rather than inventing a
  number. **The failure mode is "no rule", never "wrong rule".**
- **Ask the plan.** "Why is turbine 7 late?" is answered from the computed
  schedule. The chat model sees your question, a short summary of the computed plan
  and the small aggregate results of the engine tools it calls (not the wind rows).
- **Quote reading.** `llm.extract_costs` sends the text of a pasted supplier quote
  plus the name, group and current € value of each cost field to the model, so the
  cost rates do leave the process in that one path. Every proposed value is shown to
  a human before it is applied.
- **Rule translation** sends only the sentence you typed.

Note what the Rules tab does below: every constraint is labelled with its
provenance — **WORKBOOK** (came from the data) versus **ASSUMPTION** (a modelling
choice I made). A user can see which is which, and switch the assumptions off.

![Rules with provenance](docs/img/rules.jpg)

---

## Verification

Cost engines are easy to get quietly wrong, so correctness is checked in three
ways:

1. **`audit()`** re-checks a finished schedule against precedence, per-crane
   serialisation, and hour-by-hour constraint compliance. The demo runs it on the
   recommended plan in one weather-year (2018): 286 tasks, zero violations. It uses the
   same plug-in checks as the scheduler, so it covers user-added rules, but it would not
   catch an error in a check itself.
2. **`verify_engine.py`** recomputes the cost of one schedule: it reads the rates
   from the raw Excel cost sheet, rebuilds the total with its own cost code, and compares
   against the engine **to the euro**. It takes the schedule, the crane types and the hours
   per labour day from the engine, so it checks the cost arithmetic, not the schedule. It
   also checks sensitivity invariants (raise the crane rate €1,000/day and the total must
   rise by exactly €1,000 × crane-days)
   and then *lists the assumptions it cannot prove* instead of burying them.
3. **The test suite** checks structural facts, not the euro results above: the 15:00 latest
   legal start; more allowed hours must never cost more; the estimated lower
   bound must not exceed the achieved cost in two sample weather-years.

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
                              optimize.py ── recommendation + constant-wind reference cost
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
| `planner/bounds.py` | A capacity-based estimate of a cost lower bound, not formally proven. The test suite checks it against two weather-years. The €2.90M reference above does not come from this module; it comes from `perfect_weather_cost` in `planner/optimize.py`. |

One design note worth calling out: a plain greedy scheduler with a single
tie-break can cost noticeably more, so `run_best()` executes six deterministic
tie-break rules and keeps the cheapest. Over the 19 synthetic weather-years, the
default rule alone costs up to 14.6% more than the cheapest of the six for the
November plan with 1 crane, and up to 6.5% more for the June plan with 2 cranes. That is a portfolio, not a
heuristic gamble — it can never be worse than any single rule.

---

## Quickstart

```bash
pip install -r requirements.txt

python -m planner.workbook      # parse + validate the project data
python -m planner.scheduler     # build one schedule, audit it
python -m planner.cost          # price it
python -m pytest -q             # 15 tests, about a minute

python verify_engine.py         # separate recompute of the cost total
python -m uvicorn demo.server:app --port 8600   # the UI above
```

The natural-language layer is optional, and its default mode is `auto`, not off
(`planner/llm.py`, `mode()`). In `auto` it uses, in order: a key pasted into the demo
UI, `ANTHROPIC_API_KEY`, a key file, then the Claude Code OAuth token in
`~/.claude/.credentials.json` (or `CLAUDE_CODE_OAUTH_TOKEN`); if none is found it
stays offline. So on a machine where Claude Code is logged in, the demo can call the
model without any setting. Set `WINDPLAN_LLM=offline` to force it off, or
`WINDPLAN_LLM=api` to use only an Anthropic API key. The engine computes every
number either way.

---

## About the data

`data/ExecutionData.xlsx` and `data/WindData.csv` are **synthetic**, generated by
the two scripts beside them:

- **`make_wind_data.py`** — 20 years of hourly wind (starting 2006-05-01, so 19
  complete calendar years) from a documented model:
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
