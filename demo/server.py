"""
Demo server — the full planning engine behind the browser UI.

Everything is live: plans are swept by the real engine, the Rules tab reads and
mutates a real RuleSet (plug-in checks), every rule toggle/approval re-prices
the whole plan, and previews are real engine re-runs. Caches key on the
RuleSet version, so a rule change invalidates exactly what it should.

Run:  python -m uvicorn demo.server:app --port 8600
"""
from __future__ import annotations

import calendar
import hashlib
import json
import os
import sys
import threading
import time

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import (FileResponse, JSONResponse, Response,
                               StreamingResponse)
from pydantic import BaseModel

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)                     # repository root
sys.path.insert(0, _ROOT)

import numpy as np                                               # noqa: E402
from planner.weather import WindField, validate_worked_example   # noqa: E402
from planner import scheduler, explain                            # noqa: E402
from planner.risk import sweep, RUNWAY_DAYS                       # noqa: E402
from planner.cost import compute, buckets                         # noqa: E402
from planner.optimize import optimality_gap                       # noqa: E402
from planner.rules import RuleSet, translate                      # noqa: E402
from planner.winddata import wind_years                           # noqa: E402
from planner.workbook import load_workbook                        # noqa: E402
import pdfgen                                                    # noqa: E402

app = FastAPI(title="Wind-Farm Installation Planner")

# Any month is a valid campaign start (site access opens 15 Nov 2028, so the
# sensible window is Nov 2028 → Oct 2029 — all twelve months appear once). The
# engine prices any of them; warmup precomputes the default-crane row for
# instant switching, the rest compute on demand and cache.
MONTHS = {calendar.month_abbr[i]: i for i in range(1, 13)}
RS = RuleSet()
_cache: dict = {}
_lock = threading.Lock()
_status = {"warm": False, "note": "warming up the engine…"}

# ---------------------------------------------------------------------------
# Cost book — loaded from the workbook, editable at runtime (a NUMBER change,
# not a rule change), and saveable as named profiles to compare suppliers.
# A cost edit re-PRICES but does not re-SCHEDULE (weather+durations set the
# schedule), so it is cheap; the plan cache keys on the cost version.
# ---------------------------------------------------------------------------
_BASE_WB = load_workbook()
_BASE_CB = _BASE_WB.cost
_COST_GROUPS = [
    ("daily_rate", "Daily rate (€/day)", _BASE_CB.daily_rate),
    ("mob_lump", "Mobilisation (€ one-off)", _BASE_CB.mob_lump),
    ("labour_rate", "Labour (€/hr)", _BASE_CB.labour_rate),
]
_BASE_LOOKUP = {"daily_rate": _BASE_CB.daily_rate,
                "mob_lump": _BASE_CB.mob_lump,
                "labour_rate": _BASE_CB.labour_rate}


def _cost_book(overrides: dict):
    """A CostBook = the workbook base with the given {"kind|key": value} edits."""
    dr = dict(_BASE_CB.daily_rate)
    ml = dict(_BASE_CB.mob_lump)
    lr = dict(_BASE_CB.labour_rate)
    for path, val in overrides.items():
        kind, key = path.split("|", 1)
        d = {"daily_rate": dr, "mob_lump": ml, "labour_rate": lr}.get(kind)
        if d is not None and key in d:
            d[key] = float(val)
    return _BASE_CB.model_copy(update={"daily_rate": dr, "mob_lump": ml,
                                       "labour_rate": lr})


class CostState:
    """Active cost edits + named profiles (like RuleSet, for the money side)."""

    def __init__(self):
        self.overrides: dict = {}          # "kind|key" -> euro value
        self.profiles: dict = {}           # name -> overrides snapshot
        self.active_name: str | None = None   # which profile is live (if any)

    def version(self, overrides: dict | None = None) -> str:
        ov = self.overrides if overrides is None else overrides
        if not ov:
            return "base"
        blob = json.dumps(ov, sort_keys=True)
        return "cb_" + hashlib.md5(blob.encode()).hexdigest()[:8]

    def set(self, path: str, value) -> bool:
        kind, _, key = path.partition("|")
        base_d = _BASE_LOOKUP.get(kind)
        if base_d is None or key not in base_d:
            return False
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False
        if v < 0:
            return False
        if v == float(base_d[key]):
            self.overrides.pop(path, None)      # equal to base = no override
        else:
            self.overrides[path] = v
        self.active_name = None                 # a manual edit is no longer "a profile"
        return True

    def reset(self):
        self.overrides = {}
        self.active_name = None

    def apply(self, name: str) -> bool:
        if name not in self.profiles:
            return False
        self.overrides = dict(self.profiles[name])
        self.active_name = name
        return True

    def fields(self) -> list:
        rows = []
        for kind, group, d in _COST_GROUPS:
            for key, base_val in d.items():
                path = f"{kind}|{key}"
                rows.append({"path": path, "group": group, "name": key,
                             "base": base_val,
                             "value": self.overrides.get(path, base_val),
                             "edited": path in self.overrides})
        return rows

    def profile_list(self) -> list:
        return sorted(self.profiles.keys())


COST = CostState()
_WB_BY_COST: dict = {}


def _wb_for(overrides: dict):
    """Workbook carrying a given cost book (cached by cost version)."""
    cbv = COST.version(overrides)
    with _lock:
        if cbv in _WB_BY_COST:
            return _WB_BY_COST[cbv]
    wb = _BASE_WB.model_copy(update={"cost": _cost_book(overrides)})
    with _lock:
        _WB_BY_COST[cbv] = wb
    return wb

# every rule-set version ever seen (live or hypothetical) — the pricing
# cache keys on the version hash, so toggling BACK to a seen version is an
# instant cache hit, exactly like the month/crane levers.
_RS_BY_VERSION: dict[str, RuleSet] = {}


def _register(rs: RuleSet) -> str:
    import copy
    v = rs.version()
    if v not in _RS_BY_VERSION:
        _RS_BY_VERSION[v] = copy.deepcopy(rs)   # snapshot — the live RS mutates
    return v


def _wf(gust: float, rsv: str | None = None) -> WindField:
    rsv = rsv or _register(RS)
    key = ("wf", gust, rsv)
    with _lock:
        if key in _cache:
            return _cache[key]
    rs = _RS_BY_VERSION.get(rsv, RS)
    wf = WindField(gust_factor=gust, checks=rs.build_checks())
    with _lock:
        _cache[key] = wf
    return wf


def _schedules(month: int, cranes: int, gust: float, rsv: str) -> dict:
    """Per-year candidate SCHEDULES for a scenario — the whole tie-break
    PORTFOLIO, deduped. These depend on weather, working hours, and rules, but
    NOT on cost, so we keep every distinct candidate and let _price() pick the
    cheapest under WHATEVER cost book it is pricing (the cheapest schedule can
    differ between two books). Cached once; re-costed cheaply."""
    key = ("scheds", month, cranes, gust, rsv)
    with _lock:
        if key in _cache:
            return _cache[key]
    wf = _wf(gust, rsv)
    years = wind_years(wf.ctx.df)
    scheds, skipped = [], 0
    for y in years:
        start_i = wf.start_index_for(y, month, 15)
        if start_i is None:
            skipped += 1
            continue
        cands, seen = [], set()
        for rule in scheduler.TIEBREAKS:
            try:
                sched = scheduler.run(y, month, 15, num_crane_main=cranes,
                                      wf=wf, tiebreak=rule)
            except scheduler.ScheduleError:
                continue
            sig = hash(tuple(sorted((s.task.id, s.start_i) for s in sched)))
            if sig not in seen:                     # rules often coincide
                seen.add(sig)
                cands.append(sched)
        if not cands:
            if (wf.n - start_i) < RUNWAY_DAYS * 24:
                skipped += 1                        # record-end artifact
            else:
                scheds.append((y, None))            # genuine weather failure
            continue
        scheds.append((y, cands))
    out = {"scheds": scheds, "skipped": skipped, "n_years": len(years)}
    with _lock:
        _cache[key] = out
    return out


def _price(month: int, cranes: int, gust: float, rsv: str,
           cost_ov: dict) -> dict:
    """Re-cost cached schedules with a given cost book — a few compute() calls,
    no scheduling. Mirrors risk.sweep().summary() exactly for the base book."""
    sd = _schedules(month, cranes, gust, rsv)
    wb = _wb_for(cost_ov)
    totals, per_t, spans, bks = [], [], [], []
    for _, cands in sd["scheds"]:
        if cands is None:
            continue
        # cheapest candidate UNDER THIS BOOK (can differ from the base book's)
        cr = min((compute(s, wb) for s in cands), key=lambda c: c.total)
        totals.append(cr.total)
        per_t.append(cr.per_turbine)
        spans.append(cr.span_days)
        bks.append((cr.total, buckets(cr)))
    if not totals:
        raise scheduler.ScheduleError("no feasible years for this scenario")
    ta = np.array(totals)
    med = np.median(ta)
    example = min(bks, key=lambda t: abs(t[0] - med))[1]
    return {
        "cost_total_p50_eur": round(float(np.percentile(ta, 50))),
        "cost_total_p90_eur": round(float(np.percentile(ta, 90))),
        "cost_per_turbine_p50_eur": round(float(np.percentile(per_t, 50))),
        "duration_p50_days": float(np.percentile(spans, 50)),
        "duration_p90_days": float(np.percentile(spans, 90)),
        "years_run": sd["n_years"] - sd["skipped"], "years_feasible": len(totals),
        "cost_buckets_eur": example,
    }


_plan_inflight: set = set()               # exact-plan computes already running


def _plan_dict(s: dict, month: int, cranes: int, gust: float) -> dict:
    year = 2028 if month >= 11 else 2029
    hand = pd.Timestamp(year, month, 15) + pd.Timedelta(days=int(s["duration_p50_days"]))
    return {"p50": s["cost_total_p50_eur"], "p90": s["cost_total_p90_eur"],
            "perTurbine": s["cost_per_turbine_p50_eur"],
            "days": int(s["duration_p50_days"]),
            "handover": hand.strftime("%d %b ’%y").lstrip("0"),
            "handoverISO": hand.strftime("%Y-%m-%d"),
            "feasible": s["years_feasible"], "years": s["years_run"],
            "monthName": calendar.month_name[month][:3], "cranes": cranes,
            "gust": gust, "buckets": s["cost_buckets_eur"]}


def plan(month: int, cranes: int, gust: float, rsv: str | None = None,
         cost_ov: dict | None = None, fast_ok: bool = False) -> dict:
    """Exact portfolio plan. fast_ok=True (interactive clicks only): if this
    scenario's portfolio schedules aren't cached yet — e.g. right after a rule
    change, before the background re-warm reaches it — answer INSTANTLY with a
    single-rule estimate marked approx:true and kick the exact compute off in
    the background; the frontend re-fetches and swaps in the exact number."""
    rsv = rsv or _register(RS)
    if cost_ov is None:
        cost_ov = COST.overrides
    cbv = COST.version(cost_ov)
    key = ("plan", month, cranes, gust, rsv, cbv)
    with _lock:
        if key in _cache:
            return _cache[key]
        scheds_ready = ("scheds", month, cranes, gust, rsv) in _cache
    if fast_ok and not scheds_ready:
        fkey = ("planfast", month, cranes, gust, rsv, cbv)
        with _lock:
            cached = _cache.get(fkey)
        if cached is None:
            s = sweep(month, 15, num_crane_main=cranes, wf=_wf(gust, rsv),
                      wb=_wb_for(cost_ov), tiebreak="step-first").summary()
            cached = _plan_dict(s, month, cranes, gust)
            cached["approx"] = True                # single-rule estimate
            with _lock:
                _cache[fkey] = cached
        # compute the exact portfolio answer in the background — ONCE. The
        # frontend re-polls every 2.5s while approx; without this dedup each
        # poll stacked another identical compute thread (live catch: month
        # clicks lagged after a rule change from the GIL pile-up).
        with _lock:
            spawn = key not in _plan_inflight
            if spawn:
                _plan_inflight.add(key)
        if spawn:
            def _exact():
                try:
                    plan(month, cranes, gust, rsv, cost_ov=cost_ov)
                finally:
                    with _lock:
                        _plan_inflight.discard(key)
            threading.Thread(target=_exact, daemon=True).start()
        return cached
    s = _price(month, cranes, gust, rsv, cost_ov)
    out = _plan_dict(s, month, cranes, gust)
    with _lock:
        _cache[key] = out
    return out


# The optimiser objective: robust cost = P50 + lambda*(P90-P50). Searching the
# real degrees of freedom (all 12 start months x 1-4 main cranes) and picking
# the best is what makes the recommendation SEARCHED, not asserted — and it
# re-derives under the current rules and gust.
REC_LAMBDA = 0.5


def _robust(p: dict) -> float:
    return p["p50"] + REC_LAMBDA * (p["p90"] - p["p50"])


_search_progress: dict = {}              # key -> {done,total,plans} while building


def _search(gust: float = 1.0, rsv: str | None = None) -> dict:
    """Search every month x crane-count under the current rules+gust; rank on
    the robust objective. Reuses the plan cache, so it is cheap once warm."""
    rsv = rsv or _register(RS)
    key = ("search", gust, rsv, COST.version())
    with _lock:
        if key in _cache:
            return _cache[key]
    ranked = []
    for m in MONTHS.values():
        for c in (1, 2, 3, 4):       # all counts: the "why" text says 48 plans, so
                                     # rank all 48 (4 cranes is priced too, not
                                     # assumed to lose; warm cache = free)
            t0 = time.monotonic()
            try:
                ranked.append(plan(m, c, gust, rsv=rsv))
            except scheduler.ScheduleError:
                continue
            with _lock:              # publish progress: chat answers provisionally
                _search_progress[key] = {"done": len(ranked), "total": 48,
                                         "plans": list(ranked)}
            if time.monotonic() - t0 > 0.3:      # this one was COMPUTED, not cached:
                time.sleep(0.08)                 # yield the GIL so interactive month
                                                 # clicks stay snappy during a re-search
    ranked.sort(key=_robust)
    out = {"best": ranked[0] if ranked else None, "ranked": ranked[:6],
           "all": ranked}                    # full set — inverse planning filters it
    with _lock:
        _cache[key] = out
        _search_progress.pop(key, None)      # complete: progress no longer needed
    return out


def _why_text(srch: dict, rec: dict, naive: dict) -> str:
    """Explain the recommendation from the SEARCH, not a hardcoded story:
    why this month/crane count won on the robust objective."""
    runner = next((p for p in srch["ranked"]
                   if not (p["monthName"] == rec["monthName"]
                           and p["cranes"] == rec["cranes"])), None)
    eur = lambda v: f"€{v/1e6:.2f}M"  # noqa: E731
    full = lambda p: calendar.month_name[MONTHS.get(p["monthName"], 5)]  # noqa: E731
    crane_day = _cost_book(COST.overrides).daily_rate["Main Crane"]
    s = (f"Starting in {full(rec)} lands the crane lifts in the calm "
         f"summer, so the €{crane_day:,.0f}/day main crane works instead of "
         f"waiting out storms — that is why it beats a November start by "
         f"{eur(naive['p50'] - rec['p50'])}. Of all 48 plans searched (12 "
         f"months × 1–4 cranes) it is the cheapest on the robust objective "
         f"(typical cost plus a bad-weather-year penalty).")
    if runner:
        dearer = rec["p50"] > runner["p50"]
        s += (f" It edges {full(runner)}·{runner['cranes']}: "
              f"{'a touch more' if dearer else 'less'} in a typical year "
              f"({eur(rec['p50'])} vs {eur(runner['p50'])}) but a tighter "
              f"bad-weather tail ({eur(rec['p90'])} vs {eur(runner['p90'])} "
              f"at P90), so risk-adjusted it wins.")
    # the neighbouring crane counts, straight from the search
    alts = [f"{p['cranes']} crane{'s' if p['cranes'] > 1 else ''}, "
            f"{p['days']} days, {eur(p['p50'])}" for p in sorted(srch["all"], key=lambda p: p["cranes"])
            if p["monthName"] == rec["monthName"]
            and abs(p["cranes"] - rec["cranes"]) == 1]
    if alts:
        s += (f" This plan typically takes {rec['days']} days. The same start with "
              f"other crane counts: {'; '.join(alts)}.")
    return s


def _find_plans(deadline: str | None = None, budget: float | None = None,
                max_cranes: int | None = None, objective: str | None = None,
                gust: float = 1.0) -> dict:
    """Inverse planning: given a business GOAL (finish deadline and/or budget),
    filter the already-searched plans and report which meet it — or, if none
    do, the closest options and the trade-off. The AI parses the goal into
    these args; the engine decides feasibility. Reuses _search, no new sweeps."""
    skey = ("search", gust, _register(RS), COST.version())
    with _lock:
        search_ready = skey in _cache
        prog = _search_progress.get(skey)
    partial_note = None
    if not search_ready:                   # mid-rebuild: don't block for ~2min
        _context_nowait()                  # make sure the rebuild is running
        if prog and prog["done"] >= 8:     # answer PROVISIONALLY from what's priced
            plans = prog["plans"]
            partial_note = (f"PROVISIONAL — based on the {prog['done']} of "
                            f"{prog['total']} plans priced so far (the full "
                            f"re-search is still running); re-ask in a minute "
                            f"for the final set")
        else:
            return {"building": True,
                    "note": "planning in progress (about a minute) — ask "
                            "again shortly"}
    else:
        plans = _search(gust).get("all", [])
    try:
        dl = pd.Timestamp(deadline) if deadline else None
    except Exception:  # noqa: BLE001
        dl = None

    def within_cranes(p):
        return not max_cranes or p["cranes"] <= max_cranes

    def slim(p):
        return {"month": p["monthName"], "cranes": p["cranes"],
                "cost_p50_eur": p["p50"], "cost_p90_eur": p["p90"],
                "days_on_site": p["days"], "handover": p["handover"]}

    def meets(p):
        if not within_cranes(p):
            return False
        if budget and p["p50"] > budget:
            return False
        if dl is not None and pd.Timestamp(p["handoverISO"]) > dl:
            return False
        return True

    feas = [p for p in plans if meets(p)]
    if feas:
        feas.sort(key=(lambda p: p["days"]) if objective == "fastest"
                  else (lambda p: p["p50"]))          # cheapest by default
        out = {"goal_met": True, "count": len(feas),
               "best_match": slim(feas[0]),
               "options": [slim(p) for p in feas[:5]],
               "goal": {"deadline": deadline, "budget_eur": budget,
                        "max_cranes": max_cranes}}
        if partial_note:
            out["caveat"] = partial_note
        return out

    out = {"goal_met": False, "goal": {"deadline": deadline, "budget_eur": budget,
                                       "max_cranes": max_cranes}}
    if partial_note:
        out["caveat"] = partial_note
    pool = [p for p in plans if within_cranes(p)]
    ontime = [p for p in pool if dl is None or pd.Timestamp(p["handoverISO"]) <= dl]
    within = [p for p in pool if budget is None or p["p50"] <= budget]
    if dl is not None and ontime:                      # cheapest that hits the date
        ch = min(ontime, key=lambda p: p["p50"])
        out["cheapest_meeting_deadline"] = {
            **slim(ch), "over_budget_eur": round(ch["p50"] - budget) if budget else 0}
    if budget is not None and within:                  # fastest that hits the budget
        fa = min(within, key=lambda p: p["days"])
        out["fastest_within_budget"] = {
            **slim(fa),
            "days_after_deadline": (pd.Timestamp(fa["handoverISO"]) - dl).days
            if dl is not None else None}
    if budget is not None and not within:              # nothing hits the budget at all
        ch = min(pool, key=lambda p: p["p50"])
        out["cheapest_possible"] = {**slim(ch), "over_budget_eur": round(ch["p50"] - budget)}
    if dl is not None and not ontime:                  # nothing hits the date at all
        ea = min(pool, key=lambda p: pd.Timestamp(p["handoverISO"]))
        out["earliest_possible"] = {
            **slim(ea), "days_after_deadline": (pd.Timestamp(ea["handoverISO"]) - dl).days}
    return out


class Goal(BaseModel):
    deadline: str | None = None
    budget_eur: float | None = None
    max_cranes: int | None = None
    objective: str | None = None


@app.post("/api/inverse")
def api_inverse(body: Goal):
    return _find_plans(body.deadline, body.budget_eur, body.max_cranes,
                       body.objective)


def _price_disruption(duration_days: float, start_day_offset=None) -> dict:
    """Price a one-off MAIN-CRANE outage on the recommended plan by re-running
    the sweep with a blackout window. If no start is given, sample several
    placements across the campaign — the impact swings from ~€0 (lands in an
    idle weather-wait) to the worst case (hits active lifting), and only a
    real re-run knows which. Fast: each placement is one ~0.3s sweep."""
    c = _context_nowait()
    if c is None:
        return {"error": "the plan is re-computing under the current rules "
                         "(a minute or two) — ask about the disruption again "
                         "shortly"}
    rec = c["rec"]
    m = MONTHS.get(rec["monthName"], 6)
    cr = rec["cranes"]
    base, base_days = rec["p50"], rec["days"]
    wf = _wf(1.0)
    dur = max(1, int(round(duration_days)))
    if start_day_offset is not None:
        offs = [max(0, int(round(start_day_offset)))]
    else:
        offs = sorted({int(base_days * f)
                       for f in (0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85)})
    # deltas on a SINGLE-RULE basis both sides (fast + consistent); the extra
    # cost is then reported on top of the portfolio headline. Only the
    # difference matters here, not the absolute level.
    RULE = "step-first"
    b = sweep(m, 15, num_crane_main=cr, wf=wf, tiebreak=RULE).summary()
    b_p50, b_days = b["cost_total_p50_eur"], int(b["duration_p50_days"])
    results = []
    for off in offs:
        try:
            s = sweep(m, 15, num_crane_main=cr, wf=wf, tiebreak=RULE,
                      crane_out=(off, dur)).summary()
            results.append({"offset": off, "p50": s["cost_total_p50_eur"],
                            "days": int(s["duration_p50_days"])})
        except scheduler.ScheduleError:
            continue
    if not results:
        return {"error": "could not price this disruption"}
    worst = max(results, key=lambda r: r["p50"])
    best = min(results, key=lambda r: r["p50"])
    out = {"resource": "main crane", "duration_days": dur,
           "recommended_plan": f"{rec['monthName']} · {cr} cranes",
           "base_cost_p50_eur": base,
           "worst_case": {"extra_cost_eur": max(0, round(worst["p50"] - b_p50)),
                          "extra_days": max(0, worst["days"] - b_days),
                          "starts_day": worst["offset"]}}
    if start_day_offset is None:
        out["best_case"] = {"extra_cost_eur": max(0, round(best["p50"] - b_p50)),
                            "extra_days": max(0, best["days"] - b_days)}
        out["note"] = ("impact depends on WHEN it lands: near €0 if the crane "
                       "is already idle waiting for a calm window, up to the "
                       "worst case if it hits active lifting")
    return out


class Disruption(BaseModel):
    duration_days: float = 3
    start_day_offset: int | None = None


@app.post("/api/disruption")
def api_disruption(body: Disruption):
    return _price_disruption(body.duration_days, body.start_day_offset)


# ---------------------------------------------------------------------------
# any-location pricing — fetch real reanalysis wind, gate it, re-run the engine
# ---------------------------------------------------------------------------
_LOC_YEARS = ("2018-01-01", "2023-12-31")      # 6 full ERA5 years


def _fetch_json(url: str, timeout: int = 25) -> dict:
    import urllib.request
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _geocode(place: str) -> dict | None:
    """Place name -> lat/lon via the free Open-Meteo geocoder."""
    from urllib.parse import quote
    try:
        d = _fetch_json("https://geocoding-api.open-meteo.com/v1/search?name="
                        f"{quote(place)}&count=1")
    except Exception:
        return None
    hits = d.get("results") or []
    if not hits:
        return None
    h = hits[0]
    return {"lat": float(h["latitude"]), "lon": float(h["longitude"]),
            "label": ", ".join(x for x in (h.get("name"),
                                           h.get("country")) if x)}


def _price_location(place: str | None = None, lat: float | None = None,
                    lon: float | None = None) -> dict:
    """Price THIS farm (same workbook, same rules) at another location: fetch
    hourly 100 m wind (ERA5 reanalysis, Open-Meteo archive), run the SAME
    integrity gate our own record passed, then re-run the search across the
    fetched years. Deterministic end to end — the LLM only chose to call this.
    Honest scope: reanalysis on a ~25 km grid over 6 years = site SCREENING,
    not a biddable measurement campaign; workbook costs are held constant."""
    label = place or ""
    if lat is None or lon is None:
        if not place:
            return {"error": "give a place name or lat/lon"}
        g = _geocode(place)
        if g is None:
            return {"error": f"could not geocode '{place}'"}
        lat, lon, label = g["lat"], g["lon"], g["label"]

    key = ("loc", round(lat, 2), round(lon, 2), _register(RS), COST.version())
    with _lock:
        if key in _cache:
            return _cache[key]

    try:
        d = _fetch_json("https://archive-api.open-meteo.com/v1/archive?"
                        f"latitude={lat:.4f}&longitude={lon:.4f}"
                        f"&start_date={_LOC_YEARS[0]}&end_date={_LOC_YEARS[1]}"
                        "&hourly=wind_speed_100m&wind_speed_unit=ms&timezone=UTC")
    except Exception as e:
        return {"error": f"weather fetch failed ({type(e).__name__}) — "
                         "can't price this location right now"}
    hh = d.get("hourly", {})
    times, speeds = hh.get("time") or [], hh.get("wind_speed_100m") or []
    if len(times) < 8760 or len(times) != len(speeds):
        return {"error": "weather service returned an unusable record"}

    df = pd.DataFrame({"dt": pd.to_datetime(times), "mean": speeds})
    # the SAME integrity gate the project's own record passed
    steps = df["dt"].diff().dropna().dt.total_seconds()
    if not bool((steps == 3600).all()) or df["mean"].isna().any() \
            or (df["mean"] < 0).any() or (df["mean"] > 60).any():
        return {"error": "fetched record failed the integrity gate "
                         "(gaps or implausible values) — refusing to price it"}
    df["hour"] = df["dt"].dt.hour              # columns the wind context reads
    df["dow"] = df["dt"].dt.dayofweek

    rs = _RS_BY_VERSION.get(_register(RS), RS)
    wf = WindField(df=df, checks=rs.build_checks())
    ranked = []
    for m in range(1, 13):                     # same robust objective as home
        try:
            r = sweep(m, 15, num_crane_main=2, wf=wf, wb=_wb_for(COST.overrides))
        except scheduler.ScheduleError:
            continue
        ranked.append((r.p50_total + 0.5 * (r.p90_total - r.p50_total), m, r))
    if not ranked:
        return {"error": "no feasible plan at this location's weather"}
    ranked.sort(key=lambda t: t[0])
    _, bm, br = ranked[0]
    homectx = _context_nowait()
    home = homectx["rec"] if homectx else None
    out = {
        "site": {"label": label or f"{lat:.2f}N {lon:.2f}E",
                 "lat": round(lat, 3), "lon": round(lon, 3),
                 "mean_wind_ms": round(float(df["mean"].mean()), 2),
                 "blade_liftable_share_pct": round(float((df["mean"] <= 8).mean()) * 100)},
        "best_plan_here": {"month": calendar.month_abbr[bm], "cranes": 2,
                           "cost_total_p50_eur": round(br.p50_total),
                           "cost_total_p90_eur": round(br.p90_total),
                           "days_on_site": round(br.p50_span_days),
                           "years_feasible": f"{br.n_feasible}/{br.n_years}"},
        "home_site_for_contrast": ({"plan": f"{home['monthName']} · {home['cranes']} cranes",
                                    "cost_total_p50_eur": home["p50"]} if home
                                   else "home plan re-computing right now"),
        "caveats": "ERA5 reanalysis (~25 km grid), 6 years, site SCREENING not "
                   "a bid; workbook costs held constant across sites",
    }
    with _lock:
        _cache[key] = out
    return out


class Location(BaseModel):
    place: str | None = None
    lat: float | None = None
    lon: float | None = None


@app.post("/api/location")
def api_location(body: Location):
    return _price_location(body.place, body.lat, body.lon)


def _evidence(rm: int, rc: int, rsv: str) -> dict:
    """The calm-wind reference cost (key "floor", not a proven lower bound),
    the gap to it (share of the plan's P50) and the audit. These depend on weather+rules and
    the recommended scenario, but NOT on the cost book (optimality_gap uses the
    base workbook cost throughout). Cache on (scenario, rules) so a cost change
    reuses them instead of re-scheduling — the 2 s that made cost feel slow."""
    key = ("evidence", rm, rc, rsv)
    with _lock:
        if key in _cache:
            return _cache[key]
    wf = _wf(1.0, rsv)
    g_rec = optimality_gap(rm, rc, wf=wf)
    g_naive = optimality_gap(11, 1, wf=wf)
    sched = scheduler.run(2018, rm, 15, num_crane_main=rc, wf=wf)
    problems = scheduler.audit(sched, wf)
    out = {"floor": g_rec["floor_eur"], "gapPct": round(g_rec["gap_pct"]),
           "naiveGapPct": round(g_naive["gap_pct"]),
           "auditTasks": len(sched), "auditProblems": len(problems),
           "workedExample": validate_worked_example()}
    with _lock:
        _cache[key] = out
    return out


def context() -> dict:
    key = ("context", RS.version(), COST.version())
    with _lock:
        if key in _cache:
            return _cache[key]
    rsv = _register(RS)
    srch = _search(1.0)
    rec = srch["best"]
    naive = plan(11, 1, 1.0)
    rm = MONTHS.get(rec["monthName"], 5)
    rc = rec["cranes"]
    ev = _evidence(rm, rc, rsv)
    out = {"rec": rec, "naive": naive,
           # naive appended so the "(the obvious plan)" tag on the LAST row of
           # the How-we-know ranking is true — a screenshot caught Jul·2 (the
           # 6th-ranked plan) wearing the tag instead of Nov·1.
           "ranking": srch["ranked"] + [naive],
           "savingP50": naive["p50"] - rec["p50"],
           "why": _why_text(srch, rec, naive),
           "floor": ev["floor"], "gapPct": ev["gapPct"],
           "naiveGapPct": ev["naiveGapPct"],
           "auditTasks": ev["auditTasks"], "auditProblems": ev["auditProblems"],
           "workedExample": ev["workedExample"], "rulesVersion": RS.version(),
           "costActive": COST.active_name}
    with _lock:
        _cache[key] = out
    return out


def trace7() -> str:
    key = ("trace7", RS.version())
    with _lock:
        if key in _cache:
            return _cache[key]
    wf = _wf(1.0)
    sched = scheduler.run(2018, 5, 15, num_crane_main=2, wf=wf)
    tr = explain.build_trace(sched, wf, target_id="HANDOVER_WTG#6")   # turbine 7
    txt = (f"Turbine 7 hands over {tr['finish']} (weather-year 2018). Along its "
           f"critical path the engine attributes {tr['weather_wait_days']} days to "
           f"weather/working-hours waits and {tr['queue_wait_days']} days to queueing "
           f"for the shared cranes — the round-robin order plus the wind, nothing "
           f"about the turbine itself.")
    with _lock:
        _cache[key] = txt
    return txt


# ---------------------------------------------------------------------------
@app.get("/")
def index():
    # no-cache so a plain refresh always gets the latest HTML/CSS/JS
    return FileResponse(os.path.join(_HERE, "static", "index.html"),
                        headers={"Cache-Control": "no-cache, no-store, must-revalidate"})


@app.get("/api/status")
def status():
    from planner.llm import (CHAT_LEDGER, CHAT_MODEL, EXTRACT_LEDGER, LEDGER,
                            MODEL, mode, session_key_masked)
    return {**_status,
            "llm": {"mode": mode(), "calls": LEDGER["calls"],
                    "usd": round(LEDGER["usd"], 4),
                    "cache_hits": LEDGER["cache_hits"],
                    "session_key": session_key_masked(), "model": MODEL},
            "chat": {"calls": CHAT_LEDGER["calls"],
                     "usd": round(CHAT_LEDGER["usd"], 4), "model": CHAT_MODEL},
            "extract": {"calls": EXTRACT_LEDGER["calls"],
                        "usd": round(EXTRACT_LEDGER["usd"], 4)}}


class KeyBody(BaseModel):
    key: str


@app.post("/api/key")
def api_key_set(body: KeyBody):
    """Store a metered API key for this session. Validated first with a FREE
    token-count probe; held in memory only, never written to disk."""
    from planner import llm
    ok, msg = llm.validate_key(body.key)
    if ok:
        llm.set_session_key(body.key)
    return {"ok": ok, "message": msg,
            "masked": llm.session_key_masked(), "mode": llm.mode()}


@app.delete("/api/key")
def api_key_clear():
    from planner import llm
    llm.set_session_key("")
    return {"ok": True, "mode": llm.mode()}


@app.get("/api/plan")
def api_plan(month: str = "May", cranes: int = 2, gust: float = 1.0):
    m = MONTHS.get(month)
    if m is None or not (1 <= cranes <= 4) or gust not in (1.0, 1.15, 1.3):
        return JSONResponse({"error": "bad params"}, status_code=400)
    try:
        return plan(m, cranes, gust, fast_ok=True)
    except scheduler.ScheduleError:
        return JSONResponse(
            {"error": "infeasible", "month": month, "cranes": cranes,
             "note": "No feasible schedule for this start under the current "
                     "rules — the weather window never opens wide enough."},
            status_code=422)


_ctx_building: set = set()


def _context_nowait() -> dict | None:
    """The current context if it is CACHED, else None — and in the None case
    the build is kicked off in the background (deduped). Every interactive
    path (page load, chat router, chat tools) must use this instead of
    context(): a cold context is a ~2-min search and silently blocking on it
    froze first the page and then the chat (both live catches)."""
    key = ("context", RS.version(), COST.version())
    with _lock:
        c = _cache.get(key)
        if c is not None:
            return c
        starting = key not in _ctx_building
        if starting:
            _ctx_building.add(key)
    if starting:
        def _bg():
            try:
                context()
            finally:
                with _lock:
                    _ctx_building.discard(key)
        threading.Thread(target=_bg, daemon=True).start()
    return None


@app.get("/api/context")
def api_context():
    """Non-blocking: cold context returns building:true immediately and
    computes in the background; the frontend polls."""
    c = _context_nowait()
    if c is not None:
        return c
    skey = ("search", 1.0, _register(RS), COST.version())
    with _lock:
        prog = _search_progress.get(skey)
    note = (f"planning in progress — {prog['done']} of 48 plans re-priced…"
            if prog else "planning in progress — re-pricing all 48 plans…")
    return {"building": True, "note": note,
            "progress": prog and {"done": prog["done"], "total": 48}}


@app.get("/api/recommend")
def api_recommend(gust: float = 1.0):
    """The best plan for the CURRENT rules at the requested gust stress —
    searched live over all 12 months x 1-4 cranes, ranked on robust cost."""
    if gust not in (1.0, 1.15, 1.3):
        gust = 1.0
    s = _search(gust)
    if not s["best"]:
        return {"error": "no feasible plan under these settings"}
    naive = plan(11, 1, gust)
    return {"rec": s["best"], "ranked": s["ranked"], "gust": gust,
            "savingP50": naive["p50"] - s["best"]["p50"]}


# ---- rules ----------------------------------------------------------------
@app.get("/api/rules")
def api_rules():
    return {"rules": RS.describe(), "version": RS.version()}


class ToggleBody(BaseModel):
    id: str
    on: bool


@app.post("/api/rule/toggle")
def api_rule_toggle(body: ToggleBody):
    ok = RS.toggle(body.id, body.on)
    return {"ok": ok, "version": RS.version()}


class RuleText(BaseModel):
    text: str


@app.post("/api/rule/preview")
def api_rule_preview(body: RuleText):
    tr = translate(body.text, RS, llm_ok=True)       # hybrid: keywords -> LLM
    if not tr.get("ok"):
        return {"ok": False}
    if tr.get("spec") is None:                       # no-change / lever / unsupported
        return {"ok": True, "interp": tr["interp"], "scope": tr["scope"],
                "impact": tr.get("note") if tr.get("note") not in ("nochange", "lever")
                          else "no cost or schedule change" if tr.get("note") == "nochange"
                          else "use the gust buttons on the plan tab",
                "applicable": False, "spec": None,
                "translator": tr.get("translator", "keyword")}
    # ZERO-EFFECT GUARD: compile the rule's own blocked mask; a rule that
    # blocks NO hours is almost certainly a mistranslation (live catch: an
    # OR-rule — "no Tuesdays in March or Fridays in May" — compiled as ANDed
    # conditions, which match never). Refuse it loudly instead of pricing €0.
    zmask = _rule_blocked_mask(tr["spec"], _wf(1.0).ctx)
    if zmask is not None and not bool(zmask.any()):
        return {"ok": True, "interp": tr["interp"], "scope": tr["scope"],
                "impact": ("this rule as interpreted blocks ZERO hours — it "
                           "would change nothing. If it combines two "
                           "restrictions with OR, add them as two separate "
                           "rules. Not applied."),
                "applicable": False, "spec": None,
                "translator": tr.get("translator", "keyword")}
    # REAL priced preview through the SAME version-keyed cache as the levers —
    # a hypothetical seen before (e.g. toggling back) is an instant hit.
    import copy
    hyp = copy.deepcopy(RS)
    hyp.approve(copy.deepcopy(tr["spec"]))
    priced = _price_hypothetical(hyp)
    if priced is None:
        return {"ok": True, "interp": tr["interp"], "scope": tr["scope"],
                "impact": ("this rule makes the plan INFEASIBLE — no valid "
                           "schedule exists under it (measured by a real "
                           "re-run). Not applicable."),
                "applicable": False, "spec": None,
                "translator": tr.get("translator", "keyword")}
    return {"ok": True, "interp": tr["interp"], "scope": tr["scope"],
            "impact": priced, "applicable": True, "spec": tr["spec"],
            "translator": tr.get("translator", "keyword")}


def _price_hypothetical(hyp: RuleSet) -> str | None:
    """Delta of the RECOMMENDED plan under a hypothetical rule set, priced by
    a real re-run. A preview needs the DIFFERENCE, so both sides run the same
    fast single-rule policy (consistent delta, ~4x cheaper than the portfolio;
    the exact portfolio numbers land after approval). Cached per hypothetical
    version — toggling something back is instant. None = infeasible."""
    RULE = "step-first"
    rsv = _register(hyp)
    c = _context_nowait()
    rec = c["rec"] if c else None            # mid-rebuild: preview on May·2
    m, cr = (MONTHS.get(rec["monthName"], 5), rec["cranes"]) if rec else (5, 2)
    bkey = ("prevbase", m, cr, _register(RS), COST.version())
    with _lock:
        base = _cache.get(bkey)
    if base is None:
        base = sweep(m, 15, num_crane_main=cr, wf=_wf(1.0),
                     wb=_wb_for(COST.overrides), tiebreak=RULE).summary()
        with _lock:
            _cache[bkey] = base
    hkey = ("prevhyp", m, cr, rsv, COST.version())
    with _lock:
        hp = _cache.get(hkey)
    if hp is None:
        try:
            hp = sweep(m, 15, num_crane_main=cr, wf=_wf(1.0, rsv),
                       wb=_wb_for(COST.overrides), tiebreak=RULE).summary()
        except scheduler.ScheduleError:
            return None
        with _lock:
            _cache[hkey] = hp
    dp = hp["cost_total_p50_eur"] - base["cost_total_p50_eur"]
    dd = int(hp["duration_p50_days"]) - int(base["duration_p50_days"])
    sign = "+" if dp >= 0 else "−"
    return (f"{sign}€{abs(dp)/1e3:,.0f}k (P50) · {dd:+d} days on the current "
            f"plan — measured by a real re-run")


class TogglePreviewBody(BaseModel):
    id: str
    on: bool


@app.post("/api/rule/toggle_preview")
def api_rule_toggle_preview(body: TogglePreviewBody):
    """Same popup flow as add-a-rule: price the toggle BEFORE applying it."""
    import copy
    rule = next((r for r in RS.describe() if r["id"] == body.id), None)
    if rule is None or rule["locked"]:
        return {"ok": False}
    hyp = copy.deepcopy(RS)
    if not hyp.toggle(body.id, body.on):
        return {"ok": False}
    verb = "Enable" if body.on else "Disable"
    priced = _price_hypothetical(hyp)
    if priced is None:
        return {"ok": True, "applicable": False,
                "interp": f"{verb} rule: “{rule['text']}”",
                "scope": "whole plan",
                "impact": "this change makes the plan INFEASIBLE — no valid "
                          "schedule exists (measured by a real re-run)."}
    return {"ok": True, "applicable": True,
            "interp": f"{verb} rule: “{rule['text']}”",
            "scope": "whole plan — re-priced end to end",
            "impact": priced}


class ApproveBody(BaseModel):
    spec: dict
    impact: str = ""


def _rule_blocked_mask(spec: dict, ctx) -> "np.ndarray | None":
    """The hours THIS new rule newly blocks — for the scoped-reuse test.
    Only pure ADDITIVE time-window rules qualify; anything else returns None
    (→ no reuse, full recompute — relaxations can improve every schedule)."""
    from planner import checks as C
    t = spec.get("type")
    if t == "exclude_day":
        chk = C.exclude_day_check(spec["dow"], spec.get("label", "day"))
    elif t == "exclude_days":
        chk = C.exclude_days_check(tuple(spec["dows"]), spec.get("target", "all"))
    elif t == "dynamic":
        conds = C.validate_dynamic(spec.get("conditions"))
        if conds is None:
            return None
        chk = C.dynamic_check(conds, spec.get("target", "all"), spec.get("text", ""))
    else:
        return None                      # workdays/holidays/wind: no reuse
    return ~chk.mask(ctx, None)          # these masks ignore the activity


def _reuse_scheds(spec: dict, old_rsv: str, new_rsv: str) -> int:
    """Scoped cache reuse (user-requested optimisation, built the SAFE way):
    an additive blocking rule cannot change a schedule whose span contains no
    blocked hour — the greedy never even scanned those hours. Copy untouched
    portfolio schedules to the new ruleset version. Belt: one spot-audit per
    reused scenario under the NEW checks. A June rule keeps Sep-Dec instant;
    March recomputes because a March campaign genuinely runs into June."""
    blocked = _rule_blocked_mask(spec, _wf(1.0, old_rsv).ctx)
    if blocked is None:
        return 0
    with _lock:
        olds = [(k, v) for k, v in _cache.items()
                if k[0] == "scheds" and k[4] == old_rsv]
    reused = 0
    for k, ent in olds:
        _, m, c, g, _ = k
        untouched = True
        spot = None
        for y, cands in ent["scheds"]:
            if not cands:
                continue
            s0 = min(s.start_i for s in cands[0])
            e0 = max(s.end_i for s in cands[0])
            if bool(blocked[s0:e0].any()):
                untouched = False
                break
            spot = spot or cands[0]
        if not untouched or spot is None:
            continue
        if scheduler.audit(spot, _wf(g, new_rsv)):    # belt: re-check one
            continue
        with _lock:
            _cache[("scheds", m, c, g, new_rsv)] = ent
        reused += 1
    return reused


@app.post("/api/rule/approve")
def api_rule_approve(body: ApproveBody):
    spec = dict(body.spec)
    if body.impact:
        spec["impact"] = body.impact
    old_rsv = _register(RS)
    RS.approve(spec)
    new_rsv = _register(RS)
    # scoped reuse: months this rule provably cannot touch stay instant-exact
    reused = _reuse_scheds(spec, old_rsv, new_rsv)
    # the frontend re-prices the shown plan fast, then re-searches the
    # recommendation in the background — so we don't re-warm here (it would
    # double-compute the slow full re-search).
    return {"ok": True, "version": RS.version(), "rules": RS.describe(),
            "reusedPlans": reused}


# ---- cost book -------------------------------------------------------------
@app.get("/api/cost")
def api_cost():
    return {"fields": COST.fields(), "version": COST.version(),
            "edited": bool(COST.overrides), "profiles": COST.profile_list(),
            "active": COST.active_name}


class CostSet(BaseModel):
    path: str
    value: float


@app.post("/api/cost/set")
def api_cost_set(body: CostSet):
    """A cost EDIT — a number, not a rule. Re-prices; never re-schedules."""
    ok = COST.set(body.path, body.value)
    if ok:
        threading.Thread(target=context, daemon=True).start()   # re-warm rec
    return {"ok": ok, "version": COST.version(), "edited": bool(COST.overrides),
            "fields": COST.fields()}


@app.post("/api/cost/reset")
def api_cost_reset():
    COST.reset()
    threading.Thread(target=context, daemon=True).start()
    return {"ok": True, "version": COST.version(), "fields": COST.fields()}


class ProfileName(BaseModel):
    name: str


@app.post("/api/cost/profile")
def api_cost_profile_save(body: ProfileName):
    name = body.name.strip()[:40]
    if not name:
        return {"ok": False}
    COST.profiles[name] = dict(COST.overrides)
    return {"ok": True, "profiles": COST.profile_list()}


@app.post("/api/cost/profile/apply")
def api_cost_profile_apply(body: ProfileName):
    """Make a saved supplier the LIVE cost book — the whole plan re-prices
    (and the recommendation may shift) under that supplier's rates."""
    ok = COST.apply(body.name.strip())
    if ok:
        threading.Thread(target=context, daemon=True).start()
    return {"ok": ok, "active": COST.active_name, "version": COST.version(),
            "fields": COST.fields()}


@app.delete("/api/cost/profile/{name}")
def api_cost_profile_delete(name: str):
    COST.profiles.pop(name, None)
    if COST.active_name == name:
        COST.reset()
        threading.Thread(target=context, daemon=True).start()
    return {"ok": True, "profiles": COST.profile_list(), "active": COST.active_name}


class ExtractBody(BaseModel):
    text: str


@app.post("/api/cost/extract")
def api_cost_extract(body: ExtractBody):
    """AI reads a pasted supplier quote and PROPOSES cost-field values. Applies
    nothing — returns proposals with the source line + current value for review."""
    from planner import llm
    if len(body.text.strip()) < 15:
        return {"ok": False, "note": "paste the supplier quote text first."}
    items = llm.extract_costs(body.text, COST.fields())
    if items is None:
        return {"ok": False, "note": "the AI extractor is offline (no API key / "
                "rate-limited). Add the session key in Settings."}
    base = {f["path"]: f for f in COST.fields()}
    props = []
    for it in items:
        f = base.get(it["field"], {})
        props.append({"field": it["field"], "group": f.get("group", ""),
                      "name": f.get("name", it["field"]),
                      "current": f.get("base", 0), "value": it["value"],
                      "evidence": it["evidence"], "reason": it["reason"]})
    return {"ok": True, "proposals": props, "count": len(props)}


class ExtractApply(BaseModel):
    name: str
    items: list                      # [{"field":..., "value":...}] (approved)


@app.post("/api/cost/extract/apply")
def api_cost_extract_apply(body: ExtractApply):
    """Save the approved extracted values as a supplier profile AND make it the
    live cost book. Every value re-validated through COST.set()."""
    name = body.name.strip()[:40] or "Extracted supplier"
    ov = {}
    for it in body.items:
        path, val = it.get("field"), it.get("value")
        kind, _, key = str(path).partition("|")
        base_d = _BASE_LOOKUP.get(kind)
        if base_d is None or key not in base_d:
            continue
        try:
            v = float(val)
        except (TypeError, ValueError):
            continue
        if 0 <= v <= 10_000_000 and v != float(base_d[key]):
            ov[path] = v
    COST.profiles[name] = ov
    COST.apply(name)
    threading.Thread(target=context, daemon=True).start()
    return {"ok": True, "active": name, "applied": len(ov),
            "profiles": COST.profile_list()}


def _resolve_ov(ref: str) -> dict | None:
    if ref == "base":
        return {}
    if ref == "active":
        return COST.overrides
    return COST.profiles.get(ref)


@app.get("/api/cost/compare")
def api_cost_compare(a: str = "base", b: str = "active"):
    """Price the SAME recommended scenario under two cost books, side by side —
    the supplier A-vs-B view. Scenario held constant to isolate the cost gap."""
    ova, ovb = _resolve_ov(a), _resolve_ov(b)
    if ova is None or ovb is None:
        return {"error": "unknown profile"}
    c = _context_nowait()
    rec = c["rec"] if c else None            # mid-rebuild: compare on May·2
    mname = rec["monthName"] if rec else "May"
    m = MONTHS.get(mname, 5)
    cr = rec["cranes"] if rec else 2

    def price(ref, ov):
        p = plan(m, cr, 1.0, cost_ov=ov)
        return {"ref": ref, "p50": p["p50"], "p90": p["p90"],
                "perTurbine": p["perTurbine"], "days": p["days"],
                "buckets": p["buckets"]}

    pa, pb = price(a, ova), price(b, ovb)
    return {"scenario": f"{mname} · {cr} main crane"
                        f"{'s' if cr > 1 else ''}",
            "a": pa, "b": pb, "deltaP50": pb["p50"] - pa["p50"],
            "deltaPerTurbine": pb["perTurbine"] - pa["perTurbine"]}


# ---- chat -------------------------------------------------------------------
# Two-tier: a free deterministic router answers the common question shapes
# instantly; anything it doesn't recognise escalates to an AGENTIC chat on
# Sonnet that calls the engine's own tools (below) and narrates real numbers.
# The model reasons about WHICH tool to call; the engine still does every sum,
# and only small computed aggregates ever cross to the model.
class Ask(BaseModel):
    q: str


_COMPOSITIONAL = ("if ", "compare", "versus", " vs ", "instead", "rather",
                  "trade", "worth", "giving up", "what would", "what am i",
                  "how much more", "should i", " or ", "difference between",
                  # goal-seeking (inverse planning) — route to the agent/find_plans
                  "finish by", "done by", "by the end", "by end of", "budget",
                  "deadline", "for under", "possible for", "what's possible",
                  "whats possible", "under €", "under 6", "under 7", "hit ",
                  # other-location pricing — route to the agent/price_location
                  " near ", " at lat", "location", "another site",
                  "different site", "somewhere", " coast")


def _cheapest_fastest(mode: str = "both") -> str | None:
    """'Cheapest' / 'fastest' questions are pure arithmetic over the searched
    plans — no LLM needed. Answers instantly from the full search,
    provisionally from the in-progress one, or None (→ honest fallback)."""
    skey = ("search", 1.0, _register(RS), COST.version())
    with _lock:
        s = _cache.get(skey)
        prog = _search_progress.get(skey)
    if s:
        plans, caveat = s["all"], ""
    elif prog and prog["done"] >= 8:
        plans = prog["plans"]
        caveat = (f" (Provisional — {prog['done']} of {prog['total']} plans "
                  f"priced so far; the full re-search is still running.)")
    else:
        return None
    if not plans:
        return None
    ch = min(plans, key=lambda p: p["p50"])
    # "fastest" in a sales conversation = HANDS OVER EARLIEST (a short campaign
    # that starts later can still finish later — that's not what anyone means)
    fa = min(plans, key=lambda p: (p["handoverISO"], p["p50"]))
    eur = lambda v: f"€{v/1e6:.2f}M"  # noqa: E731
    if mode == "cheapest":
        return (f"Cheapest: {ch['monthName']} · {ch['cranes']} cranes — "
                f"{eur(ch['p50'])} typical (P90 {eur(ch['p90'])}), "
                f"{ch['days']} days on site, handover {ch['handover']}."
                + caveat)
    if mode == "fastest":
        return (f"Fastest to hand over: {fa['monthName']} · {fa['cranes']} "
                f"cranes — handover {fa['handover']} ({fa['days']} days on "
                f"site) at {eur(fa['p50'])} typical." + caveat)
    if (ch["monthName"], ch["cranes"]) == (fa["monthName"], fa["cranes"]):
        return (f"Same plan wins both ways: {ch['monthName']} with "
                f"{ch['cranes']} cranes — {eur(ch['p50'])} typical, "
                f"{ch['days']} days on site, handover {ch['handover']}."
                + caveat)
    dd = (pd.Timestamp(ch["handoverISO"]) - pd.Timestamp(fa["handoverISO"])).days
    return (f"Cheapest: {ch['monthName']} · {ch['cranes']} cranes — "
            f"{eur(ch['p50'])} typical, handover {ch['handover']} "
            f"({ch['days']} days on site). Fastest to hand over: "
            f"{fa['monthName']} · {fa['cranes']} cranes — handover "
            f"{fa['handover']} at {eur(fa['p50'])}. The trade: "
            f"{eur(fa['p50'] - ch['p50'])} more brings handover "
            f"{dd} days earlier." + caveat)


def _route_deterministic(t: str, c: dict | None) -> str | None:
    """The free fast-path — only for simple, single-fact questions. Anything
    conditional or comparative returns None so it escalates to the agent, which
    can actually call the engine tools and reason across scenarios."""
    # cheapest / fastest questions are comparative but MECHANICAL — answer
    # before the compositional bail (it would otherwise burn an agent round
    # for a min()). Goal-seeking phrasings still go to the agent.
    _GOALISH = ("finish by", "done by", "by the end", "by end of", "budget",
                "deadline", "for under", "under €", "possible", "hit ")
    has_ch, has_fa = "cheapest" in t, "fastest" in t
    if (has_ch or has_fa) and not any(k in t for k in _GOALISH):
        ans = _cheapest_fastest("both" if has_ch and has_fa
                                else "cheapest" if has_ch else "fastest")
        if ans:
            return ans
    if any(k in t for k in _COMPOSITIONAL):
        return None
    # pasted SUPPLIER-QUOTE text must reach the agent (which redirects to the
    # Cost tab) — the generic cost branches would answer with rec numbers and
    # ignore the quote entirely.
    _QUOTELIKE = ("per day", "per hour", "/day", "/hour", "lump sum",
                  "supplier", "quote", "offer", "rate card", "mobilisation",
                  "mobilization", "tagessatz", "pro tag", "pro stunde",
                  "angebot")
    if any(k in t for k in _QUOTELIKE):
        return None
    if c is None:                          # recommendation mid-rebuild: answer
        skey = ("search", 1.0, _register(RS), COST.version())
        with _lock:
            prog = _search_progress.get(skey)
        done = (f"{prog['done']} of 48 plans re-priced so far"
                if prog else "re-pricing all 48 plans")
        return (f"Planning in progress after your latest change — {done} "
                "(about two minutes in total). Meanwhile ask me a specific "
                "month, e.g. \"what does June with 2 cranes cost?\"")
    rec, naive = c["rec"], c["naive"]
    eur = lambda v: f"€{v/1e6:.2f}M"  # noqa: E731
    # a cost/date question naming a SPECIFIC MONTH is about that scenario, not
    # the recommendation — send it to the agent's get_scenario. (Live catch:
    # "what is the cost in june" was answered with the rec's numbers.)
    _MONTH_WORDS = ("january", "february", "march", "april", " may", "june",
                    "july", "august", "september", "october", "november",
                    "december")
    if any(mn in t for mn in _MONTH_WORDS) and \
       any(k in t for k in ("cost", "price", "much", "€", "euro", "date",
                            "handover", "when", "finish", "days")):
        return None
    if "november" in t or "winter" in t or "nov" in t.split():
        return (f"November starts inside the winter lull — only ~35% of hours "
                f"are blade-liftable vs ~65% in July, so the €12,500/day cranes "
                f"wait more than they work. Same site, same turbines: "
                f"{eur(c['savingP50'])} more and {naive['days'] - rec['days']} "
                f"extra days.")
    if "turbine" in t and ("7" in t or "late" in t or "delay" in t):
        return trace7()
    if any(k in t for k in ("assum", "rule")):
        return ("The Rules tab lists every active constraint in plain English "
                "with its source — workbook rules locked, assumptions "
                "toggleable, user rules priced by a real re-run before they apply.")
    if any(k in t for k in ("cost", "price", "much", "€", "euro")) and "if" not in t:
        return (f"The recommended plan costs {eur(rec['p50'])} in a typical "
                f"year (€{rec['perTurbine']/1e3:.0f}k per turbine) and "
                f"{eur(rec['p90'])} in a bad-weather year — quote the P50, "
                f"hold {eur(rec['p90'] - rec['p50'])} contingency.")
    if any(k in t for k in ("date", "handover", "when", "finish", "done")):
        return (f"Handover is {rec['handover']} after {rec['days']} days on "
                f"site in a typical year — promise the P90 date and beat it.")
    if any(k in t for k in ("risk", "p90", "conting")):
        return (f"The weather risk is priced, not guessed: every feasible "
                f"historical year re-run against this plan gives "
                f"{eur(rec['p90'])} at P90 — hold "
                f"{eur(rec['p90'] - rec['p50'])} contingency.")
    return None


# --- the engine, exposed to the agent as typed tools -----------------------
CHAT_TOOLS = [
    {"name": "get_scenario",
     "description": "Price one installation scenario: a start month and number "
     "of main cranes. Returns typical (P50) and bad-weather (P90) total cost, "
     "cost per turbine, days on site, handover date, and how many historical "
     "weather-years complete. Call it more than once to compare scenarios.",
     "input_schema": {"type": "object", "properties": {
         "month": {"type": "string",
                   "enum": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                            "Aug", "Sep", "Oct", "Nov", "Dec"]},
         "cranes": {"type": "integer", "minimum": 1, "maximum": 4}},
         "required": ["month", "cranes"]}},
    {"name": "get_recommendation",
     "description": "The engine's recommended plan vs the naive Nov/1-crane "
     "baseline: both costs, the saving, the gap to a calm-wind "
     "reference cost (gap_to_floor_pct, a share of the plan's own P50; the "
     "reference is not a proven lower bound), and the audit result, which "
     "covers one schedule only: the recommended plan in 2018 weather.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "trace_turbine",
     "description": "Explain why the last turbine hands over when it does — how "
     "many days on its critical path are weather/working-hour waits vs queueing "
     "for the shared cranes.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "find_plans",
     "description": "Inverse planning — find plans that MEET a business goal: a "
     "finish deadline and/or a budget. Use it whenever the user works backwards "
     "from a target: 'can we finish by X', 'what's possible for under €Y', 'hit "
     "this date AND this budget'. Returns the plans that satisfy the goal, or if "
     "none do, the closest options and the trade-off (how much over budget, or "
     "how many days late). Convert dates to ISO (e.g. 'end of August 2029' -> "
     "'2029-08-31'); budget is the typical (P50) cost in euros.",
     "input_schema": {"type": "object", "properties": {
         "deadline": {"type": ["string", "null"],
                      "description": "ISO date YYYY-MM-DD the build must finish by"},
         "budget_eur": {"type": ["number", "null"],
                        "description": "maximum typical (P50) cost, in euros"},
         "max_cranes": {"type": ["integer", "null"]},
         "objective": {"type": ["string", "null"],
                       "description": "'cheapest' or 'fastest' among the plans that qualify"}}}},
    {"name": "price_location",
     "description": "Price THIS SAME farm at another geographic location: "
     "fetches real hourly 100 m wind (ERA5 reanalysis, 6 years) for the place, "
     "validates it, and re-runs the whole engine there. Give a place name "
     "(city/region, it gets geocoded) or lat/lon. Returns the site's wind "
     "character, the best start month and cost THERE, and the home plan for "
     "contrast. Takes ~10-20 s. Screening quality, not a bid.",
     "input_schema": {"type": "object", "properties": {
         "place": {"type": "string", "description": "place name to geocode"},
         "lat": {"type": "number"}, "lon": {"type": "number"}}}},
    {"name": "what_if_disruption",
     "description": "Price a one-off MAIN-CRANE outage on the recommended plan — "
     "e.g. 'the crane operator is off sick for 3 days', 'we lose the main crane "
     "for a week'. Give duration_days; add start_day_offset (days into the "
     "campaign) only if the user says when. Returns the worst-case AND best-case "
     "cost/schedule hit, because the impact depends on whether it lands during "
     "active lifting or an idle weather-wait — never estimate this yourself.",
     "input_schema": {"type": "object", "properties": {
         "duration_days": {"type": "number",
                           "description": "how many days the crane is unavailable"},
         "start_day_offset": {"type": ["integer", "null"],
                              "description": "days into the campaign it starts, if the user specifies"}},
         "required": ["duration_days"]}},
]

CHAT_SYSTEM = (
    "You are the sales-facing assistant for a wind-farm installation planner. "
    "Answer the user's question by calling the engine tools and narrating what "
    "they return — EXCEPT when the CURRENT COMPUTED STATE block at the end "
    "already contains every number the answer needs: then answer immediately "
    "from it with ZERO tool calls (it is engine-computed, same as a tool "
    "result; re-fetching it just wastes seconds). "
    "RULES: (1) Never invent or estimate a number — every figure "
    "must come from a tool result; if a tool didn't give it, don't state it. "
    "(2) Prefer the fewest tool calls that answer the question; compare "
    "scenarios by calling get_scenario for each. (3) Costs are euros: P50 is a "
    "typical weather-year, P90 a bad one. Quote the P50 and mention the P90 as "
    "contingency. (4) Answer in 2-4 sentences, plain language for a "
    "non-technical sales colleague — no jargon, no tables. (4b) Request ALL "
    "the tools you need in ONE turn (parallel tool calls) — e.g. to compare "
    "two months, call get_scenario for both at once, don't go one at a time. "
    "(5) You can price "
    "ANY start month (January–December) at 1–4 main cranes — call get_scenario "
    "for whichever the user asks about. Start dates are modelled at MONTH "
    "granularity (the 15th of the month), so a specific day-of-month isn't "
    "resolved — say so if asked for an exact day, and do NOT quote a "
    "sensitivity figure for it: this build does not precompute one. Same for "
    "forecast risk — the gust multiplier is available as a stress-test the "
    "user can run, but no headline forecast-margin number is precomputed, so "
    "offer to run it rather than quoting a figure. If asked whether the plan "
    "is optimal, say honestly that it is not proven optimal. Every quoted "
    "number is the CHEAPEST of six "
    "scheduling rules per weather-year (never worse "
    "than any single one). For comparison, the recommended plan's P50 is "
    "about 23% above the same greedy scheduler run in constant calm wind "
    "(about €2.9M). That is a reference value, not a proven lower bound, and "
    "it does not show how much could still be saved. gap_to_floor_pct is the "
    "same gap as a share of the plan's own cost, so it is smaller (about "
    "19%). For things the "
    "engine truly "
    "doesn't model (a crane breakdown, a supplier switch), say what it can and "
    "can't show. Be honest about limits. When the user works backwards from a "
    "target date or budget ('can we finish by X', 'what's possible for under "
    "€Y', 'hit this date and budget'), use find_plans rather than eyeballing "
    "it. For a one-off disruption to a resource (the crane operator is off "
    "sick, a crane is down for a few days), use what_if_disruption — never "
    "estimate the cost of that yourself, the timing changes the answer. "
    "But a RECURRING or calendar restriction ('no work on Tuesdays', 'the "
    "crane operator can't work Tuesdays', 'no Saturdays in July') is a RULE, "
    "not a disruption: NEVER approximate it with what_if_disruption. Instead "
    "tell the user: type exactly that, in plain English, into the Rules box "
    "in the left panel — it gets translated, previewed with its exact priced "
    "impact, and applied only when they approve, and the whole plan re-prices "
    "under it. That is the precise answer; no approximation needed. "
    "Similarly, if the user pastes SUPPLIER QUOTE text (rates, day prices, "
    "mobilisation sums, an offer letter) or asks to price a supplier's offer: "
    "do not extract or guess the numbers yourself — tell them to paste the "
    "quote into the Cost tab's \"Fill from a supplier quote (AI)\" box, where "
    "each proposed value is shown next to the quoted line for their review, "
    "and once applied the whole plan re-prices; the Compare view then shows "
    "this supplier against the workbook side by side. "
    "MANDATORY: if any tool result carries a 'caveat', 'note' or 'building' "
    "field, you MUST state it plainly in your answer — especially when "
    "results are PROVISIONAL (partial coverage while the full search runs); "
    "never present a provisional best as final. If "
    "the user asks what this farm would cost somewhere ELSE (a city, region, "
    "or coordinates), use price_location — it fetches real wind for the place "
    "and re-runs the engine. Always pass on its caveats: reanalysis data, 6 "
    "years, screening quality not a bid, costs held constant across sites."
)


def _chat_system_now() -> str:
    """CHAT_SYSTEM + a ~120-token live summary of what is ALREADY computed, so
    questions the summary answers cost ONE model round instead of two —
    measured 3.6s of dead time per question just to tool-fetch the cached
    recommendation. Aggregates only, per the data policy."""
    c = _context_nowait()
    if c is None:
        return CHAT_SYSTEM + ("\n\nLIVE STATE: the full plan search is "
                              "re-running under just-changed rules — "
                              "recommendation-level questions should say so.")
    r, n = c["rec"], c["naive"]
    return CHAT_SYSTEM + (
        f"\n\nCURRENT COMPUTED STATE (use directly — no tool call needed for "
        f"these): recommended plan {r['monthName']} · {r['cranes']} cranes — "
        f"P50 €{r['p50']:,}, P90 €{r['p90']:,}, €{r['perTurbine']:,}/turbine, "
        f"{r['days']} days on site, handover {r['handover']}, "
        f"{r['feasible']}/{r['years']} weather-years complete. Naive November "
        f"1-crane comparison: P50 €{n['p50']:,}, {n['days']} days — the "
        f"recommendation saves €{c['savingP50']:,}. For ANY other scenario, "
        f"goal, disruption or location, call the tools as instructed.")


def _run_chat_tool(name: str, args: dict) -> dict:
    """Execute an engine tool. Returns small computed AGGREGATES only —
    never the cost model internals or raw wind data."""
    if name == "get_scenario":
        m = MONTHS.get(args.get("month", "May"), 5)
        cr = int(args.get("cranes", 2))
        cr = min(4, max(1, cr))
        p = plan(m, cr, 1.0)
        return {"month": p["monthName"], "cranes": cr,
                "cost_p50_eur": p["p50"], "cost_p90_eur": p["p90"],
                "per_turbine_eur": p["perTurbine"], "days_on_site": p["days"],
                "handover": p["handover"],
                "weather_years_complete": f"{p['feasible']}/{p['years']}"}
    if name == "get_recommendation":
        c = _context_nowait()
        if c is None:
            return {"building": True,
                    "note": "planning in progress (about a minute); specific "
                            "scenarios via get_scenario still answer now"}
        r, n = c["rec"], c["naive"]
        return {"recommended": {"month": r["monthName"], "cranes": r["cranes"],
                                "cost_p50_eur": r["p50"], "cost_p90_eur": r["p90"],
                                "per_turbine_eur": r["perTurbine"],
                                "days_on_site": r["days"], "handover": r["handover"]},
                "naive_baseline": {"month": n["monthName"], "cranes": n["cranes"],
                                   "cost_p50_eur": n["p50"], "days_on_site": n["days"]},
                "saving_p50_eur": c["savingP50"],
                "gap_to_floor_pct": c["gapPct"],
                "audit": f"{c['auditTasks'] - c['auditProblems']}/{c['auditTasks']} tasks clean "
                         "(recommended plan, 2018 weather only)"}
    if name == "trace_turbine":
        return {"explanation": trace7()}
    if name == "find_plans":
        return _find_plans(args.get("deadline"), args.get("budget_eur"),
                           args.get("max_cranes"), args.get("objective"))
    if name == "what_if_disruption":
        return _price_disruption(args.get("duration_days", 3),
                                 args.get("start_day_offset"))
    if name == "price_location":
        return _price_location(args.get("place"), args.get("lat"),
                               args.get("lon"))
    return {"error": f"unknown tool {name}"}


def _chat_agent(question: str) -> str | None:
    """Agentic loop on Sonnet: the model picks engine tools, the engine
    computes, the model narrates. None if offline/error (→ caller falls back)."""
    from planner import llm
    import json as _json
    client, model = llm.chat_client_and_model()
    if client is None:
        return None
    messages = list(_chat_history) + [{"role": "user", "content": question}]
    try:
        for _ in range(5):                                   # bounded tool rounds
            resp = client.messages.create(
                model=model, max_tokens=1024, system=_chat_system_now(),
                tools=CHAT_TOOLS, messages=messages)
            llm.record_chat_usage(resp.usage)
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content
                               if b.type == "text").strip() or None
            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for b in resp.content:
                if b.type == "tool_use":
                    out = _run_chat_tool(b.name, b.input or {})
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": _json.dumps(out)})
            messages.append({"role": "user", "content": results})
        return None                                          # ran out of rounds
    except Exception:  # noqa: BLE001 — any failure degrades to the router fallback
        return None


_ASK_FALLBACK = ("I answer only from the computed plan — ask about the start "
                 "month, cranes, cost, handover, risk, turbine delays, or the "
                 "rules. To change the plan use the levers; to change a rule "
                 "use the Rules tab.")


@app.post("/api/ask")
def api_ask(body: Ask):
    c = _context_nowait()                 # may be None mid-rebuild
    ans = _route_deterministic(body.q.lower(), c)
    if ans is not None:
        return {"a": ans, "via": "router"}
    ans = _chat_agent(body.q)                                # escalate to Sonnet
    return {"a": ans or _ASK_FALLBACK, "via": "agent" if ans else "fallback"}


def _tool_status(content) -> str:
    """A human status line for the tool round the model just asked for, so the
    user sees activity during the ~seconds before narration streams."""
    bits = []
    for b in content:
        if b.type != "tool_use":
            continue
        a = b.input or {}
        if b.name == "get_scenario":
            bits.append(f"{a.get('month', '?')}·{a.get('cranes', '?')} cranes")
        elif b.name == "get_recommendation":
            bits.append("the recommendation")
        elif b.name == "trace_turbine":
            bits.append("the turbine trace")
        elif b.name == "find_plans":
            return "Searching for plans that hit your target…"
        elif b.name == "what_if_disruption":
            return "Re-running the plan with the crane outage…"
        elif b.name == "price_location":
            where = (b.input or {}).get("place") or "the site"
            return f"Fetching real wind data for {where} and re-running the engine there…"
    return "Pricing " + ", ".join(bits) + "…" if bits else "Working…"


def _chat_agent_stream(question: str):
    """Agentic loop, streamed. Emits [[S]]…[[/S]] status frames during the
    tool rounds (instant feedback), then streams the narration token by token."""
    from planner import llm
    import json as _json
    client, model = llm.chat_client_and_model()
    if client is None:
        return
    yield "[[S]]Reading the plan…[[/S]]"                     # instant, ~0s
    messages = list(_chat_history) + [{"role": "user", "content": question}]
    try:
        for _ in range(5):
            with client.messages.stream(model=model, max_tokens=1024,
                                        system=_chat_system_now(), tools=CHAT_TOOLS,
                                        messages=messages) as stream:
                for text in stream.text_stream:
                    yield text                              # stream narration
                final = stream.get_final_message()
            llm.record_chat_usage(final.usage)
            if final.stop_reason != "tool_use":
                return
            yield "[[S]]" + _tool_status(final.content) + "[[/S]]"
            messages.append({"role": "assistant", "content": final.content})
            results = []
            for b in final.content:
                if b.type == "tool_use":
                    out = _run_chat_tool(b.name, b.input or {})
                    results.append({"type": "tool_result", "tool_use_id": b.id,
                                    "content": _json.dumps(out)})
            messages.append({"role": "user", "content": results})
    except Exception:  # noqa: BLE001 — degrade to the router fallback
        return


# Learned answer cache — keyed on the normalised question AND the current
# rules+cost version. A repeated question in the SAME state returns instantly
# (no LLM); any rule/cost change invalidates it, so answers never go stale.
# (Exact-normalised match only — paraphrases miss; true semantic hits would
# need embeddings, a deliberate next step, not word-hashing.)
_chat_cache: dict = {}

# Conversation memory — the chat is otherwise stateless, so a follow-up like
# "i said the third week" has no context. We keep the recent turns (plain
# user/assistant text; tool rounds stay local to each answer) and prepend them.
_chat_history: list = []
_HISTORY_MAX = 12                      # keep the last ~6 exchanges


def _record_turn(q: str, a: str) -> None:
    if not a:
        return
    with _lock:
        _chat_history.append({"role": "user", "content": q})
        _chat_history.append({"role": "assistant", "content": a})
        del _chat_history[:-_HISTORY_MAX]


@app.post("/api/chat/reset")
def api_chat_reset():
    with _lock:
        _chat_history.clear()
    return {"ok": True}


def _norm_q(q: str) -> str:
    import re
    return re.sub(r"[^a-z0-9€ ]", "", q.lower()).strip()


def _chat_key(q: str) -> tuple:
    # include a hash of the conversation so a context-dependent answer isn't
    # served from cache in a different conversation.
    with _lock:
        hh = hashlib.md5(json.dumps(_chat_history).encode()).hexdigest()[:8] \
            if _chat_history else "0"
    return (_norm_q(q), RS.version(), COST.version(), hh)


@app.post("/api/ask_stream")
def api_ask_stream(body: Ask):
    """Streaming chat. Router answers return whole (already instant); the agent
    path streams the narration, and repeated questions hit a version-keyed
    cache (instant, free) until the plan actually changes."""
    from planner import llm
    ans = _route_deterministic(body.q.lower(), _context_nowait())
    if ans is not None:
        _record_turn(body.q, ans)
        return StreamingResponse(iter([ans]),
                                 media_type="text/plain; charset=utf-8",
                                 headers={"X-Via": "router"})
    key = _chat_key(body.q)
    with _lock:
        cached = _chat_cache.get(key)
    if cached:
        _record_turn(body.q, cached)
        return StreamingResponse(iter([cached]),
                                 media_type="text/plain; charset=utf-8",
                                 headers={"X-Via": "cache"})
    client, _ = llm.chat_client_and_model()
    if client is None:
        return StreamingResponse(iter([_ASK_FALLBACK]),
                                 media_type="text/plain; charset=utf-8",
                                 headers={"X-Via": "fallback"})

    def gen():
        import re
        acc = []
        for chunk in _chat_agent_stream(body.q):
            acc.append(chunk)
            yield chunk
        text = re.sub(r"\[\[S\]\].*?\[\[/S\]\]", "", "".join(acc)).strip()
        if text:
            with _lock:
                _chat_cache[key] = text          # store the clean answer for repeats
            _record_turn(body.q, text)           # remember this exchange
        else:
            yield _ASK_FALLBACK

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8",
                             headers={"X-Via": "agent"})


@app.get("/api/onepager")
def api_onepager():
    c = _context_nowait()
    if c is None:
        return JSONResponse({"error": "the plan is re-computing under the "
                             "current rules — try again in a minute"},
                            status_code=503)
    rec = c["rec"]
    eur = lambda v: f"€{v:,.0f}"  # noqa: E731
    pdf = pdfgen.build_onepager_pdf(
        title="Wind-Farm Installation Plan — 12 WTG",
        subtitle="May lift campaign · 2 main cranes · priced against every full weather-year",
        rows=[("Typical cost (P50)", eur(rec["p50"])),
              ("Cost per turbine", eur(rec["perTurbine"])),
              ("Bad-weather year (P90)", eur(rec["p90"])),
              ("Weather contingency", eur(rec["p90"] - rec["p50"])),
              ("Handover (typical)", f"{rec['handover']} · {rec['days']} days on site"),
              ("Weather feasibility", f"{rec['feasible']} / {rec['years']} years complete")],
        drivers=(f"Seasoning the lifts into summer is the lever: ~65% of July hours "
                 f"are blade-liftable vs ~35% in November. Saves "
                 f"{eur(c['savingP50'])} vs the obvious November start."),
        method=("Deterministic engine: plug-in constraint checks validated against "
                "the workbook's worked example; one schedule of this plan "
                "audited (2018 weather); costs traced "
                "to the workbook; risk = the full historical-year sweep."),
        assumptions=("Limits applied to the mean wind series (gust factor as "
                     "stress-test). Crews unlimited & dedicated, one per task per "
                     "turbine; crew mobilisation charged at peak deployment. "
                     "German national holidays. Historical years used as weather "
                     "scenarios, not forecasts."),
    )
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition":
                             'attachment; filename="installation-plan-onepager.pdf"'})


# ---------------------------------------------------------------------------
# Disk-persisted schedule cache — restart warmup: minutes -> seconds.
# Schedules depend ONLY on (wind record, workbook, rules, gust); none of those
# change across a restart, so recomputing them is pure waste. We persist the
# "scheds" cache entries and, on load, TRUST BUT VERIFY: one scenario-year is
# recomputed live and must match the cached schedules to the euro — any
# mismatch discards the whole file and rebuilds from scratch.
# ---------------------------------------------------------------------------
_CACHE_SALT = "v3-portfolio-1"          # bump when scheduler/checks logic changes
_SCHED_CACHE = os.path.join(_HERE, ".sched_cache.pkl")


def _data_fingerprint() -> tuple:
    from planner.winddata import WIND_CSV
    from planner.workbook import XLSX
    fp = []
    for p in (WIND_CSV, XLSX):
        st = os.stat(p)
        fp.append((os.path.basename(p), st.st_size, int(st.st_mtime)))
    return tuple(fp)


def _verify_cached_scheds(entries: dict, rsv: str) -> bool:
    """Recompute ONE scenario-year live and compare candidate costs to the
    cached ones, to the euro. The gate that keeps a stale cache from lying."""
    key = ("scheds", 5, 2, 1.0, rsv)                  # May·2 — always present
    ent = entries.get(key)
    if ent is None:
        return False
    cached = next((c for y, c in ent["scheds"] if y == 2020 and c), None)
    if not cached:
        return False
    wf = _wf(1.0, rsv)
    wb = _wb_for({})
    live = set()
    for rule in scheduler.TIEBREAKS:
        try:
            s = scheduler.run(2020, 5, 15, num_crane_main=2, wf=wf, tiebreak=rule)
        except scheduler.ScheduleError:
            continue
        live.add(round(compute(s, wb).total))
    return {round(compute(s, wb).total) for s in cached} == live


def _load_sched_cache(rsv: str) -> int:
    """Restore persisted schedules into the in-memory cache. Returns the number
    of entries restored (0 = no usable cache; warmup computes from scratch)."""
    import pickle
    try:
        with open(_SCHED_CACHE, "rb") as f:
            blob = pickle.load(f)
    except Exception:
        return 0
    if blob.get("salt") != _CACHE_SALT or blob.get("fp") != _data_fingerprint():
        return 0                                       # data or logic changed
    entries = blob.get("entries") or {}
    if not _verify_cached_scheds(entries, rsv):
        return 0                                       # failed the live check
    with _lock:
        _cache.update(entries)
    return len(entries)


def _save_sched_cache() -> None:
    import pickle
    with _lock:
        entries = {k: v for k, v in _cache.items() if k[0] == "scheds"}
    if not entries:
        return
    tmp = _SCHED_CACHE + ".tmp"
    try:
        with open(tmp, "wb") as f:
            pickle.dump({"salt": _CACHE_SALT, "fp": _data_fingerprint(),
                         "entries": entries}, f)
        os.replace(tmp, _SCHED_CACHE)
    except Exception:
        pass                                           # cache is best-effort


def _warmup():
    try:
        rsv = _register(RS)
        restored = _load_sched_cache(rsv)
        # the whole grid (12 months x 1-4 cranes) so every lever combo AND
        # the live recommendation are instant. With a verified disk cache the
        # scheduling is already done — this loop is then just pricing.
        done = 0
        for m in MONTHS.values():
            for cr in (1, 2, 3, 4):
                try:
                    plan(m, cr, 1.0); done += 1
                except scheduler.ScheduleError:
                    pass                               # infeasible — skip
        context()
        trace7()
        src = ("restored from verified disk cache" if restored
               else "computed fresh")
        _status.update(warm=True,
                       note=f"v3 engine warm — {done} plans searched "
                            f"(all 12 months × 1-4 cranes, {src})")
        if not restored:
            _save_sched_cache()                        # make the NEXT restart fast
    except Exception as e:  # noqa: BLE001
        _status.update(warm=False, note=f"warmup error: {e}")


threading.Thread(target=_warmup, daemon=True).start()
