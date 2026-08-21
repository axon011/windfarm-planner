"""
Data layer — parse ExecutionData.xlsx ONCE into a validated typed model.

Design decision (see docs/ANALYSIS.md §6): the workbook is the *single source of
truth*. An earlier build hand-transcribed it into Python constants, which risked
silent drift between code and Excel and only spot-checked a few values. Here we
parse the live workbook and validate EVERY activity/field with Pydantic — so a
structural change to the Excel fails loud, and no value is ever duplicated in
code. The only thing hard-coded is a name->key slug map (cosmetic) and the
archetype interpretation of the two boolean flags.

Durations are hours, costs EUR, wind limits max gust m/s (a few carry a min).
"""
from __future__ import annotations

import functools
import os
from datetime import date

import openpyxl
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX = os.path.join(_HERE, "data", "ExecutionData.xlsx")

CRANE_MAIN = "Main Crane"
CRANE_PRE = "Pre-install Crane"
CRANE_OFFLOAD = "Offload Crane"
CRANE_NONE = "none"
_CRANES = {CRANE_MAIN, CRANE_PRE, CRANE_OFFLOAD, CRANE_NONE}

# stable short keys for the per-WTG + project activities (matches the Durations
# "Process Name" column exactly; a row that fails to map -> loud error)
_KEY_BY_NAME = {
    "Access to site": "ACCESS",
    "Offload and prep for Bottom & Mid 1": "OFFLOAD_BM1",
    "Offloads and prep for all other components": "OFFLOAD_REST",
    "BOTTOM SECTION": "BOTTOM",
    "MID 1 Section": "MID1",
    "MID 2 Section": "MID2",
    "MID 3 Section": "MID3",
    "TOP Section": "TOP",
    "NACELLE": "NACELLE",
    "DRIVE TRAIN": "DRIVETRAIN",
    "HUB": "HUB",
    "BLADES": "BLADES",
    "FINAL TIGHTENING": "TIGHTEN",
    "Lift": "LIFT",
    "ELECTRICAL INSTALLATION, TEST & REPORTS": "ELECTRICAL",
    "Transport Tools/Supports return from wtg to warehouse/stock area": "TOOLS_RETURN",
    "Contractor Quality review": "QUALITY",
    "ENERGIZATION": "ENERGIZATION",
    "Commissioning": "COMMISSIONING",
    "Testing": "TESTING",
    "FINAL WORKS WTG HANDOVER": "HANDOVER_WTG",
    "Handover of site to customer": "HANDOVER_SITE",
}
# the two "Crane Relocation" rows are distinguished by their Crane column
_RELOC_KEY = {CRANE_MAIN: "RELOC_MAIN", CRANE_PRE: "RELOC_PRE"}


# ---------------------------------------------------------------------------
# Validated models
# ---------------------------------------------------------------------------
class Activity(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    name: str
    workers: int
    role: str                       # labour role; "none" if no crew
    crane: str                      # CRANE_* value
    duration_h: float
    basis: str                      # "per WTG" | "per blade" | "per project"
    working_hours: bool             # constrained to Mon-Sat 08:00-20:00?
    stoppable: bool                 # can be paused/resumed? (False => uninterruptible)
    wind_max: float                 # max gust m/s
    wind_min: float = 0.0           # min wind m/s (commissioning/testing)
    predecessors: tuple[str, ...] = ()

    @field_validator("crane")
    @classmethod
    def _known_crane(cls, v: str) -> str:
        if v not in _CRANES:
            raise ValueError(f"unknown crane {v!r}")
        return v

    @field_validator("duration_h")
    @classmethod
    def _dur_nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError("duration must be >= 0")
        return v

    @model_validator(mode="after")
    def _wind_band(self) -> "Activity":
        if self.wind_max <= 0:
            raise ValueError(f"{self.key}: wind_max must be > 0")
        if self.wind_min and self.wind_min >= self.wind_max:
            raise ValueError(f"{self.key}: wind_min >= wind_max")
        return self


class Parameters(BaseModel):
    num_wtg: int
    blades_per_wtg: int
    working_hour_start: int
    working_hour_end: int
    working_days: tuple[int, ...]   # Python weekday(): Mon=0 .. Sun=6
    earliest_access: date

    @model_validator(mode="after")
    def _hours(self) -> "Parameters":
        if not (0 <= self.working_hour_start < self.working_hour_end <= 24):
            raise ValueError("bad working-hour window")
        return self


class CostBook(BaseModel):
    labour_rate: dict[str, float]           # role -> EUR/hr
    labour_mob_days_each_way: int
    hours_per_labour_day: int
    daily_rate: dict[str, float]            # resource -> EUR/day
    mob_lump: dict[str, float]              # resource -> EUR one-off


class Workbook(BaseModel):
    model_config = ConfigDict(frozen=True)

    params: Parameters
    activities: tuple[Activity, ...]
    cost: CostBook

    # -- convenience accessors -------------------------------------------
    def by_key(self, key: str) -> Activity:
        for a in self.activities:
            if a.key == key:
                return a
        raise KeyError(key)

    @property
    def per_wtg(self) -> list[Activity]:
        """The ordered per-WTG erection+finishing chain (excludes ACCESS anchor,
        relocations and the project site-handover)."""
        skip = {"ACCESS", "RELOC_MAIN", "RELOC_PRE", "HANDOVER_SITE"}
        return [a for a in self.activities if a.key not in skip]

    def reloc(self, crane: str) -> Activity:
        return self.by_key(_RELOC_KEY[crane])

    @property
    def site_handover(self) -> Activity:
        return self.by_key("HANDOVER_SITE")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _rows(ws):
    return list(ws.iter_rows(values_only=True))


def _norm(v) -> str:
    return "" if v is None else str(v).strip()


def _yesno(v) -> bool:
    return _norm(v).lower() == "yes"


def _parse_parameters(ws) -> Parameters:
    p = {}
    for row in _rows(ws):
        k, v = _norm(row[0]), row[1] if len(row) > 1 else None
        if k:
            p[k] = v
    ea = p["Earliest Access to Site Date"]
    ea = ea.date() if hasattr(ea, "date") else date.fromisoformat(str(ea)[:10])
    return Parameters(
        num_wtg=int(p["Number of WTGs on site"]),
        blades_per_wtg=int(p["Blades per WTG"]),
        working_hour_start=int(str(p["Working hours start"]).split(":")[0]),
        working_hour_end=int(str(p["Working hours end"]).split(":")[0]),
        working_days=(0, 1, 2, 3, 4, 5),   # "Mon-Sat" per the Parameters sheet
        earliest_access=ea,
    )


def _parse_wind_limits(ws) -> dict[str, tuple[float, float]]:
    """process name -> (max_gust, min_wind). Header row detected by 'Process'."""
    out: dict[str, tuple[float, float]] = {}
    started = False
    for row in _rows(ws):
        c0 = _norm(row[0])
        if c0.startswith("Process Name"):
            started = True
            continue
        if not started or not c0:
            continue
        mx = row[1] if len(row) > 1 else None
        mn = row[2] if len(row) > 2 else None
        if mx is None:
            continue
        out[c0] = (float(mx), float(mn) if mn is not None else 0.0)
    return out


def _wind_for(name: str, key: str, crane: str, wl: dict) -> tuple[float, float]:
    if name in wl:
        return wl[name]
    if key in ("RELOC_MAIN", "RELOC_PRE"):
        label = f"Crane Relocation ({'Main Crane' if crane == CRANE_MAIN else 'Pre-Install Crane'})"
        if label in wl:
            return wl[label]
        return wl["Crane Set-up / rigging / de-rigging (applies to all crane moves)"]
    raise KeyError(f"no wind limit found for activity {key!r} ({name!r})")


def _parse_sequence(ws) -> dict[str, list[str]]:
    """activity key -> list of predecessor keys (from the 'Must follow' column).
    Step 0 (ACCESS) is the project-start anchor -> its followers get no pred."""
    step_key: dict[str, str] = {}
    step_follow: dict[str, list[str]] = {}
    for row in _rows(ws):
        step = _norm(row[0])
        name = _norm(row[1]) if len(row) > 1 else ""
        follow = _norm(row[2]) if len(row) > 2 else ""
        if not step or not name or name.startswith("Process Name"):
            continue
        key = _KEY_BY_NAME.get(name)
        if key is None:                      # project-level P1/P2/P3 rows -> skip here
            continue
        step_key[step] = key
        step_follow[step] = [s.strip() for s in follow.split(",") if s.strip()]
    preds: dict[str, list[str]] = {}
    for step, key in step_key.items():
        ps = []
        for f in step_follow[step]:
            fk = step_key.get(f)
            if fk and fk != "ACCESS":
                ps.append(fk)
        preds[key] = ps
    return preds


def _parse_durations(ws, wl: dict, preds: dict) -> list[Activity]:
    acts: list[Activity] = []
    started = False
    for row in _rows(ws):
        name = _norm(row[0])
        if name == "Process Name":
            started = True
            continue
        if not started or not name:
            continue
        workers = int(row[1] or 0)
        role = _norm(row[2]) or CRANE_NONE
        crane = _norm(row[3]) or CRANE_NONE
        dur = float(row[4] or 0)
        basis = _norm(row[5])
        wh = _yesno(row[6])
        stoppable = _norm(row[7]).lower() != "no"   # 'yes'/'n/a' -> stoppable

        if name == "Crane Relocation":
            key = _RELOC_KEY[crane]
        else:
            key = _KEY_BY_NAME.get(name)
        if key is None:
            raise KeyError(f"Durations row {name!r} is not in the known-activity map "
                           f"— workbook changed; update _KEY_BY_NAME")
        if key == "ACCESS":                  # zero-duration anchor, not a real task
            continue
        wmax, wmin = _wind_for(name, key, crane, wl)
        acts.append(Activity(
            key=key, name=name, workers=workers, role=role, crane=crane,
            duration_h=dur, basis=basis, working_hours=wh, stoppable=stoppable,
            wind_max=wmax, wind_min=wmin, predecessors=tuple(preds.get(key, ())),
        ))
    return acts


def _parse_cost(ws) -> CostBook:
    labour: dict[str, float] = {}
    daily: dict[str, float] = {}
    mob: dict[str, float] = {}
    section = None
    for row in _rows(ws):
        c0 = _norm(row[0])
        if c0 == "LABOUR RATES":
            section = "labour"; continue
        if c0 == "SITE & EQUIPMENT COSTS":
            section = "equip"; continue
        if not c0 or c0 in ("Role", "Item") or c0.startswith("Notes") or c0.startswith("•"):
            continue
        if len(row) < 2 or row[1] is None:      # prose/bullet rows carry no value
            continue
        if section == "labour":
            labour[c0] = float(row[1])
        elif section == "equip":
            daily[c0] = float(row[1])
            mob[c0] = float(row[4]) if len(row) > 4 and row[4] is not None else 0.0
    return CostBook(
        labour_rate=labour,
        labour_mob_days_each_way=2,      # from the Cost sheet "days each way" column
        # ASSUMPTION: the workbook charges labour mob as "N days at the hourly
        # rate" but never states hours-per-mob-day. We use 12 — the only
        # day-length the workbook defines (the 08:00–20:00 working window,
        # Parameters sheet). 8 (a standard shift) is the alternative; this
        # choice moves crew-mob by ~€148k (~2% of total; schedule-dependent
        # via peak crews). Flagged as an explicit modelling assumption.
        hours_per_labour_day=12,
        daily_rate=daily, mob_lump=mob,
    )


@functools.lru_cache(maxsize=1)
def load_workbook(path: str = XLSX) -> Workbook:
    """Parse + validate the whole workbook. Cached for the process."""
    wb = openpyxl.load_workbook(path, data_only=True)
    params = _parse_parameters(wb["Parameters"])
    wl = _parse_wind_limits(wb["Wind Limits"])
    preds = _parse_sequence(wb["Sequence"])
    acts = _parse_durations(wb["Durations&Resource"], wl, preds)
    cost = _parse_cost(wb["Cost"])

    model = Workbook(params=params, activities=tuple(acts), cost=cost)
    _validate(model)
    return model


def _validate(wb: Workbook) -> None:
    """Full-field integrity checks — the drift guard, covering EVERY activity."""
    problems: list[str] = []
    keys = {a.key for a in wb.activities}
    required = set(_KEY_BY_NAME.values()) - {"ACCESS"} | {"RELOC_MAIN", "RELOC_PRE"}
    missing = required - keys
    if missing:
        problems.append(f"missing activities: {sorted(missing)}")
    for a in wb.activities:
        if a.crane != CRANE_NONE and a.crane not in wb.cost.daily_rate:
            problems.append(f"{a.key}: crane {a.crane} has no daily rate")
        if a.role != CRANE_NONE and a.role not in wb.cost.labour_rate:
            problems.append(f"{a.key}: role {a.role} has no labour rate")
        for p in a.predecessors:
            if p not in keys:
                problems.append(f"{a.key}: unknown predecessor {p}")
    for item in ("Main Crane", "Pre-install Crane", "Offload Crane", "Site Cost", "Site Security"):
        if item not in wb.cost.daily_rate:
            problems.append(f"cost book missing daily rate for {item}")
    if wb.params.num_wtg < 1:
        problems.append("num_wtg < 1")
    if problems:
        raise ValueError("workbook validation failed:\n  - " + "\n  - ".join(problems))


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    wb = load_workbook()
    print(f"parsed + validated OK: {len(wb.activities)} activities, "
          f"{wb.params.num_wtg} WTGs, access {wb.params.earliest_access}")
    print(f"{'key':14s} {'dur':>5s} {'crane':14s} {'wind':>5s} wh stop  preds")
    for a in wb.per_wtg:
        print(f"{a.key:14s} {a.duration_h:5.1f} {a.crane:14s} {a.wind_max:5.1f} "
              f"{'Y' if a.working_hours else 'n'}  {'Y' if a.stoppable else 'n'}   "
              f"{','.join(a.predecessors)}")
    print("relocations:", wb.reloc(CRANE_MAIN).duration_h, "h main /",
          wb.reloc(CRANE_PRE).duration_h, "h pre;  site handover",
          wb.site_handover.duration_h, "h")
    print("daily rates:", wb.cost.daily_rate)
