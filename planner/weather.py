"""
The constraint kernel — "can this activity happen in this window?"

Feasibility = AND of every applicable enabled check's mask (see checks.py).
The activity's `stoppable` flag selects the SEARCH MODE over that mask:

  uninterruptible (Type A) — earliest continuous run of L qualifying hours.
      Because the working-hours mask kills 20:00–07:59 and Sundays, a
      continuous L-hour run can only sit inside one working day — the
      worked-example rule ("a 5-h lift can't start after 15:00") falls out
      of the mask automatically.
  stoppable (Type B/D)     — accrue L qualifying hours from the earliest
      qualifying hour; the resource is held for the whole elapsed span.

Validated against the Read Me worked example in validate_worked_example().
Fractional durations round UP (a 5.5 h lift needs 6 clean hours) — stated,
conservative.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .checks import Check, WindContext, default_checks
from .winddata import load_wind
from .workbook import Activity, load_workbook


class WindField:
    """Hourly record + plug-in checks, with cached per-activity masks.

    IMMUTABLE PER GUST SETTING: the mask cache keys on activity + check
    versions but NOT on gust, because gust is fixed at construction. Never
    mutate ctx.gust on a live instance — build a new WindField instead
    (audit-verified: an in-place mutation would serve stale masks)."""

    def __init__(self, gust_factor: float = 1.0, checks: list[Check] | None = None,
                 df: pd.DataFrame | None = None, constant: float | None = None):
        self.ctx = WindContext(load_wind() if df is None else df,
                               gust_factor=gust_factor, constant=constant)
        self.checks = default_checks() if checks is None else checks
        self.gust_factor = float(gust_factor)
        self.n = self.ctx.n
        self._mask_cache: dict = {}
        self._starts_cache: dict = {}

    # ---- indexing -------------------------------------------------------
    def index_on_or_after(self, dt) -> int | None:
        ts = np.datetime64(pd.Timestamp(dt))
        i = int(np.searchsorted(self.ctx.dt, ts, side="left"))
        return i if i < self.n else None

    def start_index_for(self, year: int, month: int, day: int) -> int | None:
        return self.index_on_or_after(pd.Timestamp(year=year, month=month, day=day))

    def datetime_at(self, i: int) -> pd.Timestamp:
        return pd.Timestamp(self.ctx.dt[i])

    # ---- the combined qualifying mask ------------------------------------
    def _act_key(self, act: Activity) -> tuple:
        parts = [act.key, act.wind_max, act.wind_min, act.working_hours]
        for c in self.checks:
            if c.enabled and c.applies(act):
                parts.append(c.key(act))
        return tuple(parts)

    def qualifying(self, act: Activity) -> np.ndarray:
        key = self._act_key(act)
        m = self._mask_cache.get(key)
        if m is None:
            m = np.ones(self.n, dtype=bool)
            for c in self.checks:
                if c.enabled and c.applies(act):
                    m &= c.mask(self.ctx, act)
            self._mask_cache[key] = m
        return m

    def _starts(self, act: Activity, L: int) -> np.ndarray:
        """Bool array: can an uninterruptible L-hour block START at index i?"""
        key = (self._act_key(act), L)
        s = self._starts_cache.get(key)
        if s is None:
            q = self.qualifying(act)
            win = np.lib.stride_tricks.sliding_window_view(q, L).all(axis=1)
            s = np.zeros(self.n, dtype=bool)
            s[: len(win)] = win
            self._starts_cache[key] = s
        return s

    # ---- the two search modes -------------------------------------------
    def earliest_uninterruptible(self, act: Activity, from_i: int,
                                 horizon_h: int = 366 * 24) -> tuple[int, int] | None:
        L = math.ceil(act.duration_h)
        starts = self._starts(act, L)
        hi = min(self.n, from_i + horizon_h)
        idx = np.nonzero(starts[from_i:hi])[0]
        if len(idx) == 0:
            return None
        s = from_i + int(idx[0])
        return s, s + L

    def finish_stoppable(self, act: Activity, from_i: int,
                         horizon_h: int = 366 * 24) -> tuple[int, int] | None:
        L = math.ceil(act.duration_h)
        q = self.qualifying(act)
        hi = min(self.n, from_i + horizon_h)
        idx = np.nonzero(q[from_i:hi])[0]
        if len(idx) < L:
            return None
        return from_i + int(idx[0]), from_i + int(idx[L - 1]) + 1

    def window_for(self, act: Activity, from_i: int) -> tuple[int, int] | None:
        if act.stoppable:
            return self.finish_stoppable(act, from_i)
        return self.earliest_uninterruptible(act, from_i)


# ---------------------------------------------------------------------------
# Validation against the Read Me worked example
# ---------------------------------------------------------------------------
def validate_worked_example() -> dict:
    wb = load_workbook()
    wf = WindField(gust_factor=1.0)
    top = wb.by_key("TOP")                      # 5 h, Main Crane, wh, ≤9 m/s
    # Structural: with the working-hours mask, a start at 15:00 keeps all 5
    # hours inside 08–20; a start at 16:00 cannot (hour 20 is masked out).
    starts = wf._starts(top, 5)
    hours = wf.ctx.hour
    ok15 = bool(starts[(hours == 15)].any())
    any16 = bool(starts[(hours >= 16) & (hours < 20)].any())
    frac = 100 * float(starts.mean())
    return {"latest_legal_start_15h": ok15 and not any16,
            "top_lift_start_pct": round(frac, 1)}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("worked example:", validate_worked_example())
    wb = load_workbook()
    wf = WindField()
    top = wb.by_key("TOP")
    for y, m in [(2020, 11), (2020, 6)]:
        i = wf.start_index_for(y, m, 15)
        w = wf.earliest_uninterruptible(top, i)
        print(f"first TOP window after {y}-{m:02d}-15:", wf.datetime_at(w[0]))
