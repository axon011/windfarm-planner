"""
Weather-risk sweep — run the same plan against every historical year.

One year = one scenario; the report is a DISTRIBUTION (P50/P90), never a
point. Failures are CLASSIFIED: if the wind record ends too soon after the
start (< RUNWAY_DAYS left), the year is excluded as a record-end artifact,
not counted as bad weather. Honesty caveat (stated in the UI): scheduling
against history gives perfect hindsight; real ops re-plan on forecasts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import scheduler
from .cost import buckets, compute
from .weather import WindField
from .winddata import wind_years
from .workbook import Workbook, load_workbook

RUNWAY_DAYS = 550


@dataclass
class SweepResult:
    start_month: int
    start_day: int
    num_crane_main: int
    per_year: list                    # (year, total, per_turbine, span_days) | (year, None...)
    p50_total: float
    p90_total: float
    p50_per_turbine: float
    p90_per_turbine: float
    p50_span_days: float
    p90_span_days: float
    example_buckets: dict
    n_years: int
    n_feasible: int
    n_skipped_record: int

    def summary(self) -> dict:
        """Compact aggregate — the ONLY thing that ever crosses to the LLM."""
        return {
            "start_month": self.start_month, "start_day": self.start_day,
            "main_cranes": self.num_crane_main,
            "cost_total_p50_eur": round(self.p50_total),
            "cost_total_p90_eur": round(self.p90_total),
            "cost_per_turbine_p50_eur": round(self.p50_per_turbine),
            "cost_per_turbine_p90_eur": round(self.p90_per_turbine),
            "duration_p50_days": round(self.p50_span_days),
            "duration_p90_days": round(self.p90_span_days),
            "cost_buckets_eur": self.example_buckets,
            "years_run": self.n_years, "years_feasible": self.n_feasible,
            "years_skipped_record_end": self.n_skipped_record,
        }


def sweep(start_month: int, start_day: int = 15, *, num_crane_main: int = 1,
          wf: WindField | None = None, wb: Workbook | None = None,
          tiebreak: str = "portfolio", crane_out: tuple | None = None) -> SweepResult:
    """tiebreak="portfolio" (the default) runs every tie-break rule per year and
    keeps the cheapest schedule. On June with 2 cranes this lowers P50 by €11k
    (vs the default rule) to €407k (vs "spread"), over the 19 synthetic
    weather-years. In any year it costs no more than a single rule. Pass a rule name for the fast
    single-rule sweep (delta-style what-ifs where only the DIFFERENCE matters)."""
    wb = wb or load_workbook()
    wf = wf or WindField()
    years = wind_years(wf.ctx.df)
    rules = list(scheduler.TIEBREAKS) if tiebreak == "portfolio" else [tiebreak]

    per_year, totals, per_t, spans, bks = [], [], [], [], []
    skipped = 0
    for y in years:
        start_i = wf.start_index_for(y, start_month, start_day)
        if start_i is None:
            skipped += 1
            continue
        cr = None
        for rule in rules:                     # cheapest schedule across rules
            try:
                sched = scheduler.run(y, start_month, start_day,
                                      num_crane_main=num_crane_main, wf=wf, wb=wb,
                                      tiebreak=rule, crane_out=crane_out)
            except scheduler.ScheduleError:
                continue
            c = compute(sched, wb)
            if cr is None or c.total < cr.total:
                cr = c
        if cr is None:
            # ATTEMPT FIRST, then classify (build-1 lesson: a pre-filter here
            # wrongly excluded years that actually complete). Only a FAILURE
            # near the record end is a data-boundary artifact, not weather.
            if (wf.n - start_i) < RUNWAY_DAYS * 24:
                skipped += 1
            else:
                per_year.append((y, None, None, None))
            continue
        per_year.append((y, cr.total, cr.per_turbine, cr.span_days))
        totals.append(cr.total)
        per_t.append(cr.per_turbine)
        spans.append(cr.span_days)
        bks.append((cr.total, buckets(cr)))

    if not totals:
        raise scheduler.ScheduleError("no feasible years for this scenario")
    ta = np.array(totals)
    med = np.median(ta)
    example = min(bks, key=lambda t: abs(t[0] - med))[1]
    return SweepResult(
        start_month=start_month, start_day=start_day,
        num_crane_main=num_crane_main, per_year=per_year,
        p50_total=float(np.percentile(ta, 50)),
        p90_total=float(np.percentile(ta, 90)),
        p50_per_turbine=float(np.percentile(per_t, 50)),
        p90_per_turbine=float(np.percentile(per_t, 90)),
        p50_span_days=float(np.percentile(spans, 50)),
        p90_span_days=float(np.percentile(spans, 90)),
        example_buckets=example,
        n_years=len(years) - skipped, n_feasible=len(totals),
        n_skipped_record=skipped,
    )


if __name__ == "__main__":
    import sys, time
    sys.stdout.reconfigure(encoding="utf-8")
    for m, lab in [(11, "Nov"), (6, "Jun")]:
        t0 = time.time()
        r = sweep(m, 15, num_crane_main=1)
        print(f"{lab}: P50 €{r.p50_total:,.0f}  P90 €{r.p90_total:,.0f}  "
              f"span {r.p50_span_days:.0f}d  {r.n_feasible}/{r.n_years} yrs "
              f"({time.time() - t0:.1f}s)")
