"""
Cost engine — schedule in, total + per-turbine out.

Components (Cost sheet; every euro traces to a workbook cell):
  * Cranes       — per PHYSICAL UNIT: mob/demob lump + daily rate over the
                   unit's own on-site span (2 main cranes -> 2 lumps).
  * Site Cost    — mob lump + daily over the whole first->last span.
  * Site Security— daily over the whole span (no lump).
  * Labour work  — workers x hours x role rate.
  * Crew mob     — crews are unlimited and deployed per task;
                   mobilisation is charged at PEAK CONCURRENT DEPLOYMENT per
                   role (sweep-line over the schedule): peak simultaneous
                   workers x rate x 12 h/day (see CostBook.hours_per_labour_day) x 2 days each way x 2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .scheduler import Scheduled, crane_type
from .workbook import Workbook, load_workbook


def _days(hours: float) -> int:
    return max(1, math.ceil(hours / 24.0))


@dataclass
class CostResult:
    total: float
    per_turbine: float
    breakdown: dict
    span_days: int
    start_i: int
    finish_i: int
    crews_peak: dict          # role -> peak concurrent workers


def compute(scheduled: list[Scheduled], wb: Workbook | None = None) -> CostResult:
    wb = wb or load_workbook()
    cb = wb.cost
    start_i = min(s.start_i for s in scheduled)
    finish_i = max(s.end_i for s in scheduled)
    span_days = _days(finish_i - start_i)
    bd: dict[str, float] = {}

    # cranes: each physical unit billed over its own span
    keys = sorted({s.task.crane_key for s in scheduled if s.task.crane_key})
    for ck in keys:
        ct = crane_type(ck)
        spans = [(s.start_i, s.end_i) for s in scheduled if s.task.crane_key == ck]
        d = _days(max(b for _, b in spans) - min(a for a, _ in spans))
        n_units = sum(1 for k in keys if crane_type(k) == ct)
        label = ck if n_units > 1 else ct
        bd[f"{label} (mob)"] = cb.mob_lump[ct]
        bd[f"{label} ({d}d @ {cb.daily_rate[ct]:,.0f}/d)"] = cb.daily_rate[ct] * d

    bd["Site Cost (mob)"] = cb.mob_lump["Site Cost"]
    bd[f"Site Cost ({span_days}d)"] = cb.daily_rate["Site Cost"] * span_days
    bd[f"Site Security ({span_days}d)"] = cb.daily_rate["Site Security"] * span_days

    # labour: work content
    work = 0.0
    for s in scheduled:
        a = s.task.act
        if a.role in ("none", "", None) or a.workers == 0:
            continue
        work += a.workers * a.duration_h * cb.labour_rate[a.role]
    bd["Labour (work)"] = work

    # crew mobilisation at PEAK concurrent deployment per role (sweep-line)
    peaks: dict[str, int] = {}
    mob = 0.0
    roles = {s.task.act.role for s in scheduled
             if s.task.act.role not in ("none", "", None) and s.task.act.workers > 0}
    for role in sorted(roles):
        events: list[tuple[int, int]] = []
        for s in scheduled:
            a = s.task.act
            if a.role == role and a.workers > 0:
                events.append((s.start_i, a.workers))
                events.append((s.end_i, -a.workers))
        events.sort()
        cur = peak = 0
        for _, delta in events:
            cur += delta
            peak = max(peak, cur)
        peaks[role] = peak
        mob += (peak * cb.labour_rate[role] * cb.hours_per_labour_day *
                cb.labour_mob_days_each_way * 2)
    bd["Labour (crew mob at peak deployment)"] = mob

    total = sum(bd.values())
    return CostResult(total=total, per_turbine=total / wb.params.num_wtg,
                      breakdown=bd, span_days=span_days,
                      start_i=start_i, finish_i=finish_i, crews_peak=peaks)


def buckets(cr: CostResult) -> dict:
    out = {"Cranes": 0.0, "Site Cost": 0.0, "Site Security": 0.0, "Labour": 0.0}
    for k, v in cr.breakdown.items():
        if k.startswith("Site Security"):
            out["Site Security"] += v
        elif k.startswith("Site Cost"):
            out["Site Cost"] += v
        elif k.startswith("Labour"):
            out["Labour"] += v
        else:
            out["Cranes"] += v
    return {k: round(v) for k, v in out.items()}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    from .scheduler import run
    from .weather import WindField
    wf = WindField()
    cr = compute(run(2020, 11, 15, num_crane_main=1, wf=wf))
    print(f"total €{cr.total:,.0f}  /turbine €{cr.per_turbine:,.0f}  "
          f"span {cr.span_days}d  peaks {cr.crews_peak}")
    print(buckets(cr))
