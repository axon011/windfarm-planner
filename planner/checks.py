"""
Constraints as a PLUG-IN LIST OF CHECKS (the Module-2 design decision).

Each check is a small object that (a) declares which activities it applies to
and (b) stamps a boolean qualifying-mask over the whole hourly record. An hour
qualifies for an activity iff EVERY applicable, enabled check says yes:

    qualifying(act) = AND( check.mask(ctx, act) for applicable enabled checks )

A brand-new rule ("no work on Saturdays", "blades <= 7 m/s") is one new Check
appended to the list — the scheduler and kernel never change. Checks must be
MASK-MAKERS over the whole series (vectorised numpy), never per-hour functions;
that is what keeps a full schedule under a second.

The UNINTERRUPTIBLE flag is not a mask — it selects the search mode (one
continuous block vs accrual) in weather.WindField.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .workbook import Activity


# ---------------------------------------------------------------------------
# German national holidays (the 9 valid in every Bundesland; regional ones are
# not modelled — the site's location is not given).
# ---------------------------------------------------------------------------
def _easter(year: int) -> pd.Timestamp:
    """Gregorian Easter Sunday (Anonymous/Meeus algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7  # noqa: E741
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return pd.Timestamp(year=year, month=month, day=day + 1)


def national_holidays(year: int) -> list[pd.Timestamp]:
    e = _easter(year)
    return [
        pd.Timestamp(year, 1, 1), e - pd.Timedelta(days=2), e + pd.Timedelta(days=1),
        pd.Timestamp(year, 5, 1), e + pd.Timedelta(days=39), e + pd.Timedelta(days=50),
        pd.Timestamp(year, 10, 3), pd.Timestamp(year, 12, 25), pd.Timestamp(year, 12, 26),
    ]


# ---------------------------------------------------------------------------
# The context a check reads from (precomputed arrays over the whole record)
# ---------------------------------------------------------------------------
class WindContext:
    def __init__(self, df: pd.DataFrame, gust_factor: float = 1.0,
                 constant: float | None = None):
        self.df = df
        self.gust_factor = float(gust_factor)
        self.constant = constant
        self.gust = (np.full(len(df), float(constant)) if constant is not None
                     else df["mean"].to_numpy() * self.gust_factor)
        self.hour = df["hour"].to_numpy()
        self.dow = df["dow"].to_numpy()
        self.dt = df["dt"].to_numpy()
        self.n = len(self.gust)
        self.month = df["dt"].dt.month.to_numpy()
        self.day = df["dt"].dt.day.to_numpy()          # day-of-month 1..31
        years = range(int(df["dt"].dt.year.min()), int(df["dt"].dt.year.max()) + 1)
        hol = np.array(sorted({d.to_datetime64() for y in years
                               for d in national_holidays(y)}), dtype="datetime64[D]")
        self.is_holiday = np.isin(self.dt.astype("datetime64[D]"), hol)


# ---------------------------------------------------------------------------
# Check — the plug-in unit
# ---------------------------------------------------------------------------
@dataclass
class Check:
    id: str
    text: str                                   # the rule in plain English
    source: str                                 # "workbook" | "assumption" | "user-added"
    locked: bool                                # workbook rules can't be switched off
    applies: Callable[[Activity], bool]
    mask: Callable[[WindContext, Activity], np.ndarray]
    enabled: bool = True
    params: dict = field(default_factory=dict)  # for cache keys / display

    def key(self, act: Activity) -> tuple:
        """Cache key contribution — must change whenever the mask would."""
        return (self.id, self.enabled, tuple(sorted(self.params.items())))


# ---------------------------------------------------------------------------
# The base checks (workbook + stated assumptions)
# ---------------------------------------------------------------------------
def wind_limit_check() -> Check:
    return Check(
        id="wind_limit",
        text="Wind must stay at or below each activity's gust limit "
             "(blades ≤ 8 m/s, upper lifts ≤ 9, offload/bottom ≤ 10; a few "
             "tests also need a minimum).",
        source="workbook", locked=True,
        applies=lambda a: True,
        mask=lambda ctx, a: (ctx.gust <= a.wind_max) &
                            ((ctx.gust >= a.wind_min) if a.wind_min > 0 else True),
    )


def working_hours_check(days: tuple = (0, 1, 2, 3, 4, 5),
                        start: int = 8, end: int = 20) -> Check:
    days_t = tuple(days)
    return Check(
        id="working_hours",
        text=f"Working-hours activities run {_days_label(days_t)}, "
             f"{start:02d}:00–{end:02d}:00 only.",
        source="workbook", locked=True,
        applies=lambda a: a.working_hours,
        mask=lambda ctx, a: np.isin(ctx.dow, days_t) &
                            (ctx.hour >= start) & (ctx.hour < end),
        params={"days": days_t, "start": start, "end": end},
    )


def holiday_check() -> Check:
    return Check(
        id="holidays",
        text="No work on German national holidays (9/year; regional ones not "
             "modelled — site location not specified).",
        source="assumption", locked=False,
        applies=lambda a: a.working_hours,
        mask=lambda ctx, a: ~ctx.is_holiday,
    )


def default_checks() -> list[Check]:
    return [wind_limit_check(), working_hours_check(), holiday_check()]


# ---------------------------------------------------------------------------
# User-added check factories (what the English->rule translator produces)
# ---------------------------------------------------------------------------
def exclude_day_check(dow: int, label: str) -> Check:
    return Check(
        id=f"no_{label.lower()}",
        text=f"No work on {label}s.",
        source="user-added", locked=False,
        applies=lambda a: a.working_hours,
        mask=lambda ctx, a: ctx.dow != dow,
        params={"dow": dow},
    )


def exclude_days_check(dows: tuple, target: str = "all") -> Check:
    """Block a SET of weekdays — optionally only for crane operations
    (target='crane' hits every activity that needs a crane, incl. relocations).
    e.g. "no crane operator on alternate days starting Monday" ->
    dows=(0, 2, 4), target='crane'."""
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    days_label = "/".join(names[d] for d in sorted(dows))
    scope = "crane operations" if target == "crane" else "work"
    dows_t = tuple(sorted(set(dows)))
    if target == "crane":
        applies = lambda a: a.crane not in ("none", "", None)  # noqa: E731
    else:
        applies = lambda a: a.working_hours  # noqa: E731
    return Check(
        id=f"no_{target}_{'_'.join(str(d) for d in dows_t)}",
        text=f"No {scope} on {days_label}.",
        source="user-added", locked=False,
        applies=applies,
        mask=lambda ctx, a: ~np.isin(ctx.dow, dows_t),
        params={"dows": dows_t, "target": target},
    )


# ---------------------------------------------------------------------------
# DYNAMIC checks — the LLM composes conditions over a whitelisted field set;
# the engine compiles them to a mask. No generated code, no eval: the LLM's
# freedom is WHICH fields/ops/values, never new logic. Anything needing data
# outside these fields (sunset, temperature, deliveries) stays unsupported.
# ---------------------------------------------------------------------------
DYNAMIC_FIELDS = ("hour", "dow", "month", "day", "gust", "holiday")
DYNAMIC_OPS = ("<", "<=", ">", ">=", "==", "!=", "in", "not_in")


def dynamic_check(conditions: list[dict], target: str, text: str) -> Check:
    """Block work whenever ALL conditions hold. Each condition:
    {"field": hour|dow|month|gust|holiday, "op": ..., "value": num|list}."""
    import json as _json
    cond_key = _json.dumps(conditions, sort_keys=True)

    def _mask(ctx: WindContext, a: Activity) -> np.ndarray:
        arrays = {"hour": ctx.hour, "dow": ctx.dow, "month": ctx.month,
                  "day": ctx.day, "gust": ctx.gust, "holiday": ctx.is_holiday}
        blocked = np.ones(ctx.n, dtype=bool)
        for c in conditions:
            arr, op, val = arrays[c["field"]], c["op"], c["value"]
            if op == "<":
                blocked &= arr < val
            elif op == "<=":
                blocked &= arr <= val
            elif op == ">":
                blocked &= arr > val
            elif op == ">=":
                blocked &= arr >= val
            elif op == "==":
                blocked &= arr == val
            elif op == "!=":
                blocked &= arr != val
            elif op == "in":
                blocked &= np.isin(arr, val)
            elif op == "not_in":
                blocked &= ~np.isin(arr, val)
        return ~blocked                      # qualifying = NOT blocked

    if target == "crane":
        applies = lambda a: a.crane not in ("none", "", None)  # noqa: E731
    else:
        applies = lambda a: a.working_hours  # noqa: E731
    return Check(
        id=f"dyn_{abs(hash(cond_key + target)) % 10**8}",
        text=text, source="user-added", locked=False,
        applies=applies, mask=_mask,
        params={"cond": cond_key, "target": target},
    )


def validate_dynamic(conditions) -> list[dict] | None:
    """Whitelist gate for LLM-proposed conditions. None = rejected."""
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= 4:
        return None
    out = []
    for c in conditions:
        if not isinstance(c, dict):
            return None
        f, op, v = c.get("field"), c.get("op"), c.get("value")
        if f not in DYNAMIC_FIELDS or op not in DYNAMIC_OPS:
            return None
        if op in ("in", "not_in"):
            if not isinstance(v, list) or not v or \
               not all(isinstance(x, (int, float)) for x in v):
                return None
        elif f == "holiday":
            if not isinstance(v, bool):
                return None
        elif not isinstance(v, (int, float)) or isinstance(v, bool):
            return None
        out.append({"field": f, "op": op, "value": v})
    return out


def wind_override_check(act_key: str, limit: float) -> Check:
    return Check(
        id=f"limit_{act_key.lower()}_{limit:g}",
        text=f"{act_key} lifts limited to gust ≤ {limit:g} m/s.",
        source="user-added", locked=False,
        applies=lambda a: a.key == act_key or
                          (act_key == "BLADES" and a.key.startswith("BLADES")),
        mask=lambda ctx, a: ctx.gust <= limit,
        params={"act": act_key, "limit": limit},
    )


def _days_label(days: tuple) -> str:
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    if days == (0, 1, 2, 3, 4, 5):
        return "Mon–Sat"
    if days == (0, 1, 2, 3, 4):
        return "Mon–Fri"
    if days == (0, 1, 2, 3, 4, 5, 6):
        return "Mon–Sun"
    return "/".join(names[d] for d in days)
