"""
Auto-optimiser — the machine DECIDES the plan; this is the automation.

Searches the real degrees of freedom (start month x main-crane count 1..4 —
cranes are unlimited in supply, so count is a decision variable bounded by
mobilisation cost), each candidate a full multi-year sweep, ranked on the
robust objective  P50 + lambda*(P90-P50).  Deliberately NOT searched:
turbine order (identical turbines) and the gust factor (an assumption knob).

The calm-wind REFERENCE cost runs the same greedy scheduler once, with its
default tie-break rule, in constant calm wind. A greedy schedule is not an
optimum, so this is a reference value and not a proven lower bound: a better
schedule could cost less. The names "floor" and "optimality_gap" below are
kept for compatibility and refer to this reference.
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass

from . import scheduler
from .cost import compute
from .risk import sweep
from .weather import WindField
from .winddata import wind_years

DEFAULT_LAMBDA = 0.5
PERFECT_WIND = 5.0     # below every lift limit (>=8), above the 3 m/s minimum


def robust(summary: dict, lam: float = DEFAULT_LAMBDA) -> float:
    return (summary["cost_total_p50_eur"] +
            lam * (summary["cost_total_p90_eur"] - summary["cost_total_p50_eur"]))


@dataclass
class Candidate:
    month: int
    cranes: int
    summary: dict
    robust_eur: float

    @property
    def label(self) -> str:
        return (f"{calendar.month_name[self.month]} start · {self.cranes} "
                f"crane{'s' if self.cranes > 1 else ''}")


def recommend(months=(3, 4, 5, 6, 7, 8, 9, 10, 11), crane_options=(1, 2, 3, 4),
              lam: float = DEFAULT_LAMBDA, wf: WindField | None = None,
              baseline=(11, 1)) -> dict:
    wf = wf or WindField()
    ranked: list[Candidate] = []
    for m in months:
        for c in crane_options:
            try:
                s = sweep(m, 15, num_crane_main=c, wf=wf).summary()
            except scheduler.ScheduleError:
                continue
            ranked.append(Candidate(m, c, s, robust(s, lam)))
    ranked.sort(key=lambda x: x.robust_eur)
    base = next((x for x in ranked
                 if x.month == baseline[0] and x.cranes == baseline[1]), ranked[-1])
    return {"best": ranked[0], "ranked": ranked, "baseline": base, "lam": lam,
            "saving_robust": base.robust_eur - ranked[0].robust_eur}


def perfect_weather_cost(month: int, cranes: int, day: int = 15) -> float:
    """Calm-wind reference cost: same greedy scheduler, weather never blocks
    (working hours still do). Not a proven lower bound."""
    wf = WindField(constant=PERFECT_WIND)
    year = wind_years()[0]
    sched = scheduler.run(year, month, day, num_crane_main=cranes, wf=wf)
    return compute(sched).total


def optimality_gap(month: int, cranes: int, wf: WindField | None = None) -> dict:
    """Gap between the plan's P50 cost and the calm-wind reference cost.

    Despite the names, this is not a distance to a proven optimum. "floor_eur"
    is perfect_weather_cost(), a greedy reference run. "gap_pct" is the gap as
    a share of the plan's own P50, not of the reference."""
    actual = sweep(month, 15, num_crane_main=cranes, wf=wf).summary()
    floor = perfect_weather_cost(month, cranes)
    p50 = actual["cost_total_p50_eur"]
    return {"actual_p50_eur": p50, "floor_eur": floor,
            "weather_penalty_eur": p50 - floor,
            "gap_pct": 100 * (p50 - floor) / p50 if p50 else 0.0}


if __name__ == "__main__":
    import sys, time
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    rec = recommend(months=(3, 5, 7, 11))
    print(f"searched {len(rec['ranked'])} plans in {time.time() - t0:.0f}s")
    for c in rec["ranked"][:5]:
        print(f"  {c.label:26s} robust €{c.robust_eur:,.0f}  "
              f"(P50 €{c.summary['cost_total_p50_eur']:,.0f})")
    g = optimality_gap(rec["best"].month, rec["best"].cranes)
    print(f"floor €{g['floor_eur']:,.0f}  weather {g['gap_pct']:.0f}%")
