"""
Deterministic capacity-based ESTIMATE of a cost lower bound.

Not formally proven. Known gaps in the argument:
  * the single-turbine term adds up the hours of all its tasks, although some
    may overlap (OFFLOAD_REST can run alongside BOTTOM and MID1);
  * "most permissive mask" means the mask with the most qualifying hours on
    average, which need not cover every hour the other masks allow.
What is checked: gap_report() asserts bound <= scheduler cost for each year it
runs, and the test suite checks two weather-years. That can catch a wrong
bound but cannot prove a right one. Names such as cost_lower_bound are kept
for compatibility.

The portfolio scheduler (scheduler.py) is fast and audited but not provably
optimal. This module estimates how low the cost of any schedule could go,
using CAPACITY relaxations of the problem:

  A resource that must perform H hours of weather-qualifying work cannot fit
  them into fewer calendar days than the densest stretch of qualifying hours
  ANYWHERE in the record (at or after site access) can hold. That minimum
  window is position-independent, so the argument also covers a schedule that
  idles first and shifts the whole campaign into better weather.

Applied per resource:
  * each main-crane unit: its turbines' lift hours through the most permissive
    lift mask (relocation hours are dropped, which only makes the estimate
    smaller);
  * pre-install / offload cranes: their own workloads the same way;
  * one turbine's work content: floors the site span alongside the cranes.

HISTORY (the reliability lesson): v1 of this module floored each crane by
CHAINING its workload from the start date. The per-year `lb <= actual`
assertion in gap_report() caught that bound WRONG in Nov-2011 — portfolio
schedules can delay work into calmer weather and pack it tighter than a
start-anchored chain. The chain bounds were replaced by these capacity
floors, which do not depend on the start date. Keep the
assertion forever: it is the thing that catches the next wrong bound.

cost_lower_bound() turns the day floors into a euro floor, mirroring cost.py
line by line and choosing the SMALLER value wherever anything is uncertain.
gap_report() sweeps the wind years exactly like risk.sweep (portfolio actual,
attempt-first-then-classify) and reports the P50 gap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import scheduler
from .cost import _days, compute
from .weather import WindField
from .winddata import wind_years
from .workbook import CRANE_MAIN, Activity, Workbook, load_workbook


# ---------------------------------------------------------------------------
# the capacity primitive — min calendar days holding H qualifying hours
# ---------------------------------------------------------------------------
def _min_window_days(wf: WindField, from_i: int, acts: list[Activity],
                     hours: float) -> float | None:
    """Smallest number of days any window at-or-after from_i can contain
    `hours` qualifying hours, using the MOST PERMISSIVE mask among `acts`
    (the mask with the highest average share of qualifying hours; it is not
    checked that this mask covers every hour the others allow).
    Vectorised two-pointer via searchsorted; None if the record can't fit it."""
    if hours <= 0 or not acts:
        return 0.0
    best_q: np.ndarray | None = None
    best_frac = -1.0
    for a in acts:
        q = wf.qualifying(a)
        frac = float(q[from_i:].mean())
        if frac > best_frac:
            best_frac, best_q = frac, q
    if best_q is None:
        return None
    cum = np.concatenate(([0.0], np.cumsum(best_q[from_i:], dtype=np.float64)))
    if cum[-1] < hours:
        return None
    ends = np.searchsorted(cum, cum + hours)       # first e with cum[e]-cum[s] >= H
    starts = np.arange(len(cum))
    ok = ends < len(cum)
    return float((ends[ok] - starts[ok]).min()) / 24.0


# ---------------------------------------------------------------------------
# workload inventories
# ---------------------------------------------------------------------------
def _main_lift_acts(wb: Workbook) -> list[Activity]:
    """The per-turbine main-crane lifts, blades expanded to three separate
    lifts (mirrors build_tasks)."""
    out: list[Activity] = []
    for a in wb.per_wtg:
        if a.crane != CRANE_MAIN:
            continue
        if a.key == "BLADES":
            out.extend([a] * wb.params.blades_per_wtg)
        else:
            out.append(a)
    return out


def _unit_turbines(num_wtg: int, n: int, u: int) -> list[int]:
    return [w for w in range(num_wtg) if w % n == u]


def _unit_floor_days(wb: Workbook, wf: WindField, from_i: int,
                     u: int, n: int) -> float | None:
    """Capacity floor for one main-crane unit: its turbines' LIFT hours only
    (relocations dropped, which only lowers the estimate) through the most
    permissive lift mask."""
    lifts = _main_lift_acts(wb)
    k = len(_unit_turbines(wb.params.num_wtg, n, u))
    if k == 0:
        return None
    hours = k * sum(math.ceil(a.duration_h) for a in lifts)
    return _min_window_days(wf, from_i, lifts, hours)


def _crane_floor_days(wb: Workbook, wf: WindField, from_i: int,
                      crane: str) -> float | None:
    """Capacity floor for a single-unit crane (pre-install / offload): all its
    per-turbine work hours through its most permissive mask."""
    acts = [a for a in wb.per_wtg if a.crane == crane]
    if not acts:
        return None
    hours = wb.params.num_wtg * sum(math.ceil(a.duration_h) for a in acts)
    return _min_window_days(wf, from_i, acts, hours)


def _turbine_floor_days(wb: Workbook, wf: WindField, from_i: int) -> float | None:
    """One turbine's work content floors the site span two ways; take the max:
    (a) its working-hours activities through their most permissive mask,
    (b) ALL its hours (incl. 24/7 testing) through the loosest mask present.
    Both assume the turbine's tasks do not overlap, which is not guaranteed:
    OFFLOAD_REST can run alongside BOTTOM and MID1."""
    acts_all: list[Activity] = []
    for a in wb.per_wtg:
        acts_all.extend([a] * (wb.params.blades_per_wtg if a.key == "BLADES" else 1))
    wh = [a for a in acts_all if a.working_hours]
    cands = []
    f = _min_window_days(wf, from_i, wh, sum(math.ceil(a.duration_h) for a in wh))
    if f is not None:
        cands.append(f)
    f = _min_window_days(wf, from_i, acts_all,
                         sum(math.ceil(a.duration_h) for a in acts_all))
    if f is not None:
        cands.append(f)
    return max(cands) if cands else None


# ---------------------------------------------------------------------------
# public: span lower bounds
# ---------------------------------------------------------------------------
def span_lower_bounds(year: int, month: int, day: int, n_main: int,
                      wf: WindField, wb: Workbook) -> dict:
    """Every capacity floor, in days, plus which one binds the site span."""
    start_i = wf.start_index_for(year, month, day)
    if start_i is None:
        raise scheduler.ScheduleError(f"start {year}-{month:02d} past wind record")

    unit_days = [d for u in range(n_main)
                 if (d := _unit_floor_days(wb, wf, start_i, u, n_main)) is not None]
    if not unit_days:
        raise scheduler.ScheduleError("main-crane capacity floor infeasible")
    busiest = max(unit_days)

    single = _turbine_floor_days(wb, wf, start_i)
    others = {}
    for ct in sorted({a.crane for a in wb.per_wtg
                      if a.crane not in ("none", "", None, CRANE_MAIN)}):
        d = _crane_floor_days(wb, wf, start_i, ct)
        if d is not None:
            others[ct] = d

    floors = [busiest] + ([single] if single is not None else []) + list(others.values())
    site_lb = max(floors)
    binds = ("main-crane throughput" if site_lb == busiest else
             "single-turbine work content" if site_lb == single else
             "support-crane throughput")
    return {
        "single_turbine_days": single,
        "unit_floor_days": unit_days,
        "busiest_unit_days": busiest,
        "other_crane_days": others,
        "site_span_lb_days": site_lb,
        "binds": binds,
    }


# ---------------------------------------------------------------------------
# public: cost lower bound
# ---------------------------------------------------------------------------
def cost_lower_bound(year: int, month: int, day: int, n_main: int,
                     wf: WindField, wb: Workbook) -> dict:
    """Estimated euro lower bound for this scenario (not formally proven, see
    the module docstring). Every term is meant to be <= the corresponding true
    cost line in cost.py; where uncertain we take the smaller value. Returns total, per_turbine, and a per-term breakdown."""
    cb = wb.cost
    start_i = wf.start_index_for(year, month, day)
    if start_i is None:
        raise scheduler.ScheduleError(f"start {year}-{month:02d} past wind record")
    sb = span_lower_bounds(year, month, day, n_main, wf, wb)

    bd: dict[str, float] = {}
    used_types = {a.crane for a in wb.per_wtg if a.crane not in ("none", "", None)}

    # -- (1) crane mobilisation lumps: schedule-INDEPENDENT, so exact.
    bd["Main Crane mob (x%d units)" % n_main] = n_main * cb.mob_lump[CRANE_MAIN]
    for ct in sorted(used_types - {CRANE_MAIN}):
        bd[f"{ct} mob"] = cb.mob_lump.get(ct, 0.0)

    # -- (2) crane daily rates x each crane's capacity floor (<= its true days).
    bd["Main Crane daily (capacity floor)"] = (
        cb.daily_rate[CRANE_MAIN] *
        sum(_days(int(round(d * 24))) for d in sb["unit_floor_days"]))
    for ct, d in sb["other_crane_days"].items():
        bd[f"{ct} daily (capacity floor)"] = (
            cb.daily_rate[ct] * _days(int(round(d * 24))))

    # -- (3) site span floor drives Site Cost + Site Security.
    site_days = _days(int(round(sb["site_span_lb_days"] * 24)))
    bd["Site Cost mob"] = cb.mob_lump["Site Cost"]
    bd[f"Site Cost daily ({site_days}d floor)"] = cb.daily_rate["Site Cost"] * site_days
    bd[f"Site Security daily ({site_days}d floor)"] = (
        cb.daily_rate["Site Security"] * site_days)

    # -- (4) labour WORK: fixed work content (same task set for any schedule) => exact.
    tasks = scheduler.build_tasks(wb, n_main)
    work = 0.0
    for t in tasks.values():
        a = t.act
        if a.role in ("none", "", None) or a.workers == 0:
            continue
        work += a.workers * a.duration_h * cb.labour_rate[a.role]
    bd["Labour work (exact)"] = work

    # -- (5) labour mobilisation at the MINIMUM defensible crew: a role's peak
    #        concurrency is at least its largest single task's crew, so one crew
    #        of that size is the smallest peak any schedule can have.
    role_min_peak: dict[str, int] = {}
    for t in tasks.values():
        a = t.act
        if a.role in ("none", "", None) or a.workers == 0:
            continue
        role_min_peak[a.role] = max(role_min_peak.get(a.role, 0), a.workers)
    mob = 0.0
    for role, peak in role_min_peak.items():
        mob += (peak * cb.labour_rate[role] * cb.hours_per_labour_day *
                cb.labour_mob_days_each_way * 2)
    bd["Labour crew mob (min crew)"] = mob

    total = sum(bd.values())
    return {
        "total": total,
        "per_turbine": total / wb.params.num_wtg,
        "breakdown": bd,
        "site_span_lb_days": sb["site_span_lb_days"],
    }


# ---------------------------------------------------------------------------
# public: gap report — the correctness test + the headline number
# ---------------------------------------------------------------------------
@dataclass
class GapResult:
    month: int
    day: int
    n_main: int
    per_year: list = field(default_factory=list)   # (year, actual, lb)
    p50_actual: float = 0.0
    p50_lb: float = 0.0
    gap_pct: float = 0.0
    n_years: int = 0
    binds_example: str = ""


def gap_report(month: int, day: int = 15, n_main: int = 2,
               wf: WindField | None = None, wb: Workbook | None = None) -> GapResult:
    """Over every wind year, compute the PORTFOLIO cost (cheapest across every
    tie-break rule — exactly what risk.sweep quotes) and the lower bound,
    assert lb <= actual for EVERY year, and report the P50 gap."""
    wf = wf or WindField()
    wb = wb or load_workbook()
    years = wind_years(wf.ctx.df)

    rows: list = []
    actuals: list[float] = []
    lbs: list[float] = []
    binds_example = ""
    for y in years:
        start_i = wf.start_index_for(y, month, day)
        if start_i is None:
            continue
        actual = None
        for rule in scheduler.TIEBREAKS:
            try:
                sched = scheduler.run(y, month, day, num_crane_main=n_main,
                                      wf=wf, wb=wb, tiebreak=rule)
            except scheduler.ScheduleError:
                continue
            c = compute(sched, wb).total
            actual = c if actual is None else min(actual, c)
        if actual is None:
            # record-end artifact or a rare infeasible year: can't form a pair.
            continue
        lb = cost_lower_bound(y, month, day, n_main, wf, wb)
        # THE correctness test — a violation means the bound is wrong, not the run.
        assert lb["total"] <= actual + 1e-6, (
            f"lower bound {lb['total']:,.0f} exceeds portfolio {actual:,.0f} in {y}")
        if not binds_example:
            binds_example = span_lower_bounds(y, month, day, n_main, wf, wb)["binds"]
        rows.append((y, actual, lb["total"]))
        actuals.append(actual)
        lbs.append(lb["total"])

    if not actuals:
        raise scheduler.ScheduleError("no feasible years for this scenario")
    p50_a = float(np.percentile(actuals, 50))
    p50_l = float(np.percentile(lbs, 50))
    return GapResult(
        month=month, day=day, n_main=n_main, per_year=rows,
        p50_actual=p50_a, p50_lb=p50_l,
        gap_pct=100.0 * (p50_a - p50_l) / p50_a,
        n_years=len(actuals), binds_example=binds_example,
    )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import time
    sys.stdout.reconfigure(encoding="utf-8")

    wf = WindField()
    wb = load_workbook()

    for month, n_main, lab in [(5, 2, "May   · 2 cranes"), (11, 1, "Nov   · 1 crane")]:
        t0 = time.time()
        gr = gap_report(month, 15, n_main=n_main, wf=wf, wb=wb)
        med_year = min(gr.per_year, key=lambda r: abs(r[1] - gr.p50_actual))[0]
        sb = span_lower_bounds(med_year, month, 15, n_main, wf, wb)
        cbk = cost_lower_bound(med_year, month, 15, n_main, wf, wb)
        actual = next(a for yy, a, _ in gr.per_year if yy == med_year)

        print(f"\n=== {lab} ===  ({gr.n_years} yrs, {time.time() - t0:.1f}s)")
        print(f"  portfolio P50  €{gr.p50_actual:,.0f}")
        print(f"  lower     P50  €{gr.p50_lb:,.0f}")
        print(f"  GAP            {gr.gap_pct:.1f}%   (to the estimated bound, not proven)")
        print(f"  span binds:    {gr.binds_example}")
        print(f"  --- representative year {med_year} (actual €{actual:,.0f}) ---")
        print(f"  day floors:    single-turbine {sb['single_turbine_days']:.1f} | "
              f"busiest main unit {sb['busiest_unit_days']:.1f} | "
              f"site {sb['site_span_lb_days']:.1f}")
        for k, v in cbk["breakdown"].items():
            print(f"      {k:44s} €{v:>13,.0f}")
        print(f"      {'LOWER-BOUND TOTAL':44s} €{cbk['total']:>13,.0f}")
        print(f"      {'per turbine':44s} €{cbk['per_turbine']:>13,.0f}")
