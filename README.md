# Wind-Farm Installation Planner

Scheduling the construction of a twelve-turbine wind farm for lowest cost, against
twenty years of hourly wind.

You cannot lift a 90-metre tower section in a gale. Every crane lift has a wind
limit, cannot be paused once started, and mostly has to happen inside working
hours. Those three rules interact, and their interaction — not the optimisation —
is what makes the problem hard. This is a **resource-constrained project
scheduling problem (RCPSP) under weather uncertainty**: NP-hard, and the feasible
region moves with the forecast.

The headline result on the bundled dataset: **seasoning the schedule and adding a
second crane takes the campaign from €5.59M to €3.77M and from 189 days to 72** —
a 33% saving found by deciding *when* to build, not by working faster.

---

## The result

Every plan is priced against each of the 19 usable historical weather-years, so
the answer is a distribution, never a point estimate.

| Plan | P50 cost | P90 cost | P50 duration | Completed |
|---|---|---|---|---|
| Naive — start at site access (15 Nov), one main crane | €5.59M | €6.04M | 189 d | 19/19 years |
| Seasoned — start 15 Jul, two main cranes | **€3.77M** | €4.20M | **72 d** | 19/19 years |

The naive plan is the one you get by starting as soon as the site opens. It runs
the tower lifts straight into a North-European winter and spends most of its time
waiting for weather that never comes.

**Why a second crane pays for itself.** It costs €220k to mobilise plus €14k/day,
and it still wins — because the dominant cost is not the crane, it is the *site*
standing idle. Compressing 189 days to 72 saves more in site and security costs
than the second crane adds.

**How close to optimal?** A relaxation that removes weather entirely gives a
lower bound of €2.91M. The naive plan sits 43.8% above its own floor; the
recommended plan sits 22.9% above. Most of the recoverable weather cost is
recovered — and the remaining gap is quantified rather than assumed away.

---

## Where AI is used, and where it deliberately is not

This was the central design judgement, so it is worth stating plainly.

**The scheduling maths is fully deterministic.** No LLM decides when a crane
lifts. It is a simulator over an hourly wind series with an auditable constraint
kernel. Given the same inputs it returns the same plan, every time, and
`audit()` re-proves the result from scratch.

**The LLM sits at the human edges only**, where language is the actual problem:

- *Ask the plan* — a non-technical user asks "why is the crane idle in week
  three?" and gets an answer computed from the schedule. Only aggregates ever
  cross to the model; the cost model itself never leaves the process.
- *Rules in plain English* — "no work on Saturdays" is parsed into a typed,
  reviewable constraint spec, shown to the user for approval, and only then
  compiled into a real check the scheduler and the auditor both enforce. If a
  rule cannot be translated faithfully, the system says so instead of inventing
  a number.

The second one is the interesting half: natural language derives a **schema**,
not an answer. The user's sentence becomes a constraint object they can inspect
and approve, and the deterministic engine does the rest.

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

The pipeline is one-way and deterministic: data in, schedule out, cost, risk,
recommendation. Three seams are deliberate — the weather source, the resource
model, and the data-safety boundary in front of the LLM — so each can be
swapped without touching the rest.

| Module | Does |
|---|---|
| `planner/workbook.py` | Parses the project workbook once into a validated model. Single source of truth; a structural change fails loudly. |
| `planner/weather.py` | Turns wind + calendar + rules into an hourly feasibility predicate per activity. |
| `planner/rules.py` | Plain-English rule → typed spec → plug-in check used by scheduler *and* auditor. |
| `planner/scheduler.py` | List scheduler over a tie-break portfolio; cranes are single-server queues. `audit()` independently re-proves every schedule. |
| `planner/cost.py` | Cranes per physical unit, site, security, labour, crew mobilisation at peak deployment. |
| `planner/risk.py` | Replays a plan across every historical year; classifies failures instead of dropping them. |
| `planner/bounds.py` | Weather-free lower bound, so "near-optimal" is a measured claim. |

---

## Quickstart

```bash
pip install -r requirements.txt

python -m planner.workbook      # parse + validate the project data
python -m planner.scheduler     # build one schedule, audit it
python -m planner.cost          # price it
python -m pytest -q             # 15 tests

python verify_engine.py         # independent clean-room cost check
python -m uvicorn demo.server:app --port 8600   # browser UI
```

The natural-language layer is optional and off by default — set
`WINDPLAN_LLM=api` with an Anthropic key to enable it. Everything else runs
offline.

---

## Verification

Cost engines are easy to get quietly wrong, so correctness is checked three
independent ways rather than asserted:

1. **`audit()`** re-proves every produced schedule against precedence, per-crane
   serialisation, and hour-by-hour constraint compliance — using the same
   plug-in checks the scheduler used, so a user-added rule is audited too.
2. **`verify_engine.py`** is a clean-room recompute: it reads the raw Excel cost
   sheet directly, rebuilds the total from first principles, and compares to the
   engine to the euro. It also proves sensitivity invariants (raise the crane
   rate €1,000/day and the total must rise by exactly €1,000 × crane-days) and
   then *lists the assumptions it cannot prove* rather than burying them.
3. **The test suite** pins the structural facts: a 5-hour uninterruptible lift
   inside an 08:00–20:00 window can start no later than 15:00; more allowed
   hours must never cost more; the lower bound must never exceed the achieved
   cost.

That third category matters most. The engine's own numbers are only "correct"
relative to its inputs and rules — not validated against a real invoice — and
the verifier says so explicitly.

---

## About the data

`data/ExecutionData.xlsx` and `data/WindData.csv` are **synthetic**, generated by
the two scripts beside them:

- `make_wind_data.py` — 20 years of hourly wind from a documented statistical
  model: Weibull marginal, seasonal cycle, AR(1) hourly persistence, and
  year-to-year variation. Each property is there because the scheduler reacts to
  it; independent hourly draws, for instance, would hand out a fresh calm window
  every day and make the constraint disappear.
- `make_execution_data.py` — the project definition: activities, durations,
  precedence, crane and crew assignments, wind limits, and the cost book.
  Representative figures for a European onshore project.

Regenerate either with `python data/make_*.py`. Because the engine treats the
workbook as its single source of truth and hard-codes none of it, real project
data can be dropped in and everything runs unchanged.

---

## About this project

Built solo — engine, analysis and interface. The dataset in `data/` is
synthetic and generated by the scripts beside it.

`docs/ANALYSIS.md` is the problem analysis, written before any code.
`docs/DESIGN.md` is the design derived from it.

## Licence

MIT — see `LICENSE`.
