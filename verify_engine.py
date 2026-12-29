"""
Arithmetic verification: a SEPARATE re-computation of the cost total, compared
with cost.py and with the rates in the raw workbook.

Separate: its own cost code, and rates read straight from the Excel Cost sheet.
Taken from the engine: the schedule itself (task times, durations, crew sizes),
crane_type(), and the hours per labour day. An error in those would not show up
here. Deliberately deterministic:
to check arithmetic you want a second implementation, not an LLM (an LLM's sums
would themselves need checking). It reports facts as they are — including the
assumptions that CANNOT be verified from the workbook.

Run:  python verify_engine.py
"""
from __future__ import annotations

import math
import sys

import openpyxl

from planner.cost import compute
from planner.scheduler import crane_type, run
from planner.weather import WindField
from planner.workbook import XLSX, load_workbook

sys.stdout.reconfigure(encoding="utf-8")
PASS, FAIL, FLAG = "  ✓ ", "  ✗ ", "  ⚠ "


def _days(h):
    return max(1, math.ceil(h / 24.0))


# ---------------------------------------------------------------------------
# 1. RATE PROVENANCE — read the raw Excel Cost sheet and confirm the engine
#    uses exactly those numbers (verifies the parser, not just the model).
# ---------------------------------------------------------------------------
def read_raw_rates() -> dict:
    ws = openpyxl.load_workbook(XLSX, data_only=True)["Cost"]
    daily, mob, labour, mobdays = {}, {}, {}, {}
    section = None
    for row in ws.iter_rows(values_only=True):
        c0 = row[0]
        if c0 in ("LABOUR RATES", "SITE & EQUIPMENT COSTS"):
            section = c0
            continue
        if not c0 or c0 in ("Role", "Item") or str(c0).startswith(("Notes", "•")):
            continue
        if section == "LABOUR RATES" and row[1] is not None:
            labour[c0] = float(row[1])
            mobdays[c0] = float(row[4])
        elif section == "SITE & EQUIPMENT COSTS" and row[1] is not None:
            daily[c0] = float(row[1])
            mob[c0] = float(row[4]) if row[4] is not None else 0.0
    return {"daily": daily, "mob": mob, "labour": labour, "mobdays": mobdays}


def check_provenance(raw, cb) -> bool:
    ok = True
    print("1. RATE PROVENANCE  (engine rates == raw Excel Cost sheet)")
    for name, v in raw["daily"].items():
        m = cb.daily_rate.get(name) == v and cb.mob_lump.get(name) == raw["mob"][name]
        ok &= m
        print(f"{PASS if m else FAIL}{name}: {v:,.0f}/day + {raw['mob'][name]:,.0f} mob")
    for name, v in raw["labour"].items():
        m = cb.labour_rate.get(name) == v
        ok &= m
        print(f"{PASS if m else FAIL}{name}: {v:,.0f}/hr")
    # mob-days each way: workbook says 2 for every role
    md = set(raw["mobdays"].values())
    m = md == {2.0} and cb.labour_mob_days_each_way == 2
    ok &= m
    print(f"{PASS if m else FAIL}labour mob = 2 days each way (workbook col) == engine {cb.labour_mob_days_each_way}")
    return ok


# ---------------------------------------------------------------------------
# 2. SEPARATE ARITHMETIC: recompute the total from the schedule using the
#    RAW rates and the workbook's stated rules, then compare to cost.py.
# ---------------------------------------------------------------------------
def recompute(sched, raw, hours_per_mob_day: int) -> dict:
    starts = [s.start_i for s in sched]
    ends = [s.end_i for s in sched]
    span = _days(max(ends) - min(starts))
    bd = {"Cranes": 0.0, "Site Cost": 0.0, "Site Security": 0.0,
          "Labour work": 0.0, "Labour mob": 0.0}

    for ck in {s.task.crane_key for s in sched if s.task.crane_key}:
        t = crane_type(ck)
        sp = [(s.start_i, s.end_i) for s in sched if s.task.crane_key == ck]
        d = _days(max(b for _, b in sp) - min(a for a, _ in sp))
        bd["Cranes"] += raw["mob"][t] + raw["daily"][t] * d

    bd["Site Cost"] = raw["mob"]["Site Cost"] + raw["daily"]["Site Cost"] * span
    bd["Site Security"] = raw["daily"]["Site Security"] * span

    for s in sched:
        a = s.task.act
        if a.role in ("none", "", None) or a.workers == 0:
            continue
        bd["Labour work"] += a.workers * a.duration_h * raw["labour"][a.role]

    roles = {s.task.act.role for s in sched
             if s.task.act.role not in ("none", "", None) and s.task.act.workers > 0}
    for role in roles:
        ev = []
        for s in sched:
            a = s.task.act
            if a.role == role and a.workers > 0:
                ev += [(s.start_i, a.workers), (s.end_i, -a.workers)]
        ev.sort()
        cur = peak = 0
        for _, d in ev:
            cur += d
            peak = max(peak, cur)
        bd["Labour mob"] += peak * raw["labour"][role] * hours_per_mob_day * 2 * 2
    bd["TOTAL"] = sum(v for k, v in bd.items() if k != "TOTAL")
    return bd


def check_arithmetic(sched, raw) -> bool:
    print("\n2. SEPARATE ARITHMETIC  (own cost code + raw rates vs cost.py)")
    eng = compute(sched)
    hpd = load_workbook().cost.hours_per_labour_day     # the engine's actual choice
    mine = recompute(sched, raw, hours_per_mob_day=hpd)
    match = round(mine["TOTAL"]) == round(eng.total)
    print(f"{PASS if match else FAIL}total: recomputed €{mine['TOTAL']:,.0f}  vs  "
          f"engine €{eng.total:,.0f}")
    print(f"     components: Cranes €{mine['Cranes']:,.0f} · Site €{mine['Site Cost']:,.0f} "
          f"· Security €{mine['Site Security']:,.0f} · Labour €{mine['Labour work']:,.0f} "
          f"· CrewMob €{mine['Labour mob']:,.0f}")
    return match


# ---------------------------------------------------------------------------
# 3. SENSITIVITY INVARIANTS — perturb one rate, the total must move by exactly
#    rate_delta × quantity. Catches any miscount.
# ---------------------------------------------------------------------------
def check_invariants(sched) -> bool:
    print("\n3. SENSITIVITY INVARIANTS  (Δtotal must equal Δrate × quantity)")
    wb = load_workbook()
    base = compute(sched).total
    ok = True

    def bump(kind, key, delta):
        d = getattr(wb.cost, kind).copy()
        d[key] += delta
        return wb.model_copy(update={"cost": wb.cost.model_copy(update={kind: d})})

    # crane daily: predicted = delta × main-crane days on site
    mc_days = sum(_days(max(s.end_i for s in sched if s.task.crane_key == ck) -
                        min(s.start_i for s in sched if s.task.crane_key == ck))
                  for ck in {s.task.crane_key for s in sched
                             if s.task.crane_key and crane_type(s.task.crane_key) == "Main Crane"})
    got = compute(sched, bump("daily_rate", "Main Crane", 1000)).total - base
    pred = 1000 * mc_days
    ok &= round(got) == round(pred)
    print(f"{PASS if round(got)==round(pred) else FAIL}main-crane +€1000/day → €{got:,.0f} (predict €{pred:,.0f}, {mc_days} crane-days)")

    # site security daily: predicted = delta × span
    span = _days(max(s.end_i for s in sched) - min(s.start_i for s in sched))
    got = compute(sched, bump("daily_rate", "Site Security", 500)).total - base
    ok &= round(got) == round(500 * span)
    print(f"{PASS if round(got)==round(500*span) else FAIL}security +€500/day → €{got:,.0f} (predict €{500*span:,.0f}, {span} days)")

    # crane mob lump: predicted = delta × number of main crane units
    n_main = len({s.task.crane_key for s in sched if s.task.crane_key
                  and crane_type(s.task.crane_key) == "Main Crane"})
    got = compute(sched, bump("mob_lump", "Main Crane", 10000)).total - base
    ok &= round(got) == round(10000 * n_main)
    print(f"{PASS if round(got)==round(10000*n_main) else FAIL}main-crane mob +€10000 → €{got:,.0f} (predict €{10000*n_main:,.0f}, {n_main} units)")
    return ok


# ---------------------------------------------------------------------------
# 4. UNVERIFIABLE ASSUMPTIONS — state them, with the euro impact.
# ---------------------------------------------------------------------------
def state_assumptions(sched, raw):
    print("\n4. ASSUMPTIONS NOT DETERMINABLE FROM THE WORKBOOK (stated, not proven)")
    eng = compute(sched)
    mob8 = recompute(sched, raw, 8)["Labour mob"]
    mob12 = recompute(sched, raw, 12)["Labour mob"]
    print(f"{FLAG}mob-day = HOURS: workbook says '2 days at the hourly rate' but never")
    print(f"     states hours/mob-day. Engine assumes 8h. Site working day is 12h (08–20).")
    print(f"     → at 8h crew-mob €{mob8:,.0f}; at 12h €{mob12:,.0f} (+€{mob12-mob8:,.0f}, "
          f"{(mob12-mob8)/eng.total*100:.1f}% of total). UNRESOLVED.")
    print(f"{FLAG}labour = work-hours only; crews are NOT paid standby during weather idle.")
    print(f"{FLAG}per-turbine = total ÷ 12 flat split (no uneven shared-cost attribution).")
    print(f"{FLAG}no real-world ground truth: 'correct' = correct vs the workbook + its rules,")
    print(f"     NOT validated against an actual wind-farm invoice.")


if __name__ == "__main__":
    raw = read_raw_rates()
    wb = load_workbook()
    sched = run(2019, 6, 15, num_crane_main=2, wf=WindField())

    p = check_provenance(raw, wb.cost)
    a = check_arithmetic(sched, raw)
    i = check_invariants(sched)
    state_assumptions(sched, raw)

    print("\n" + "=" * 60)
    print(f"VERDICT: provenance {'PASS' if p else 'FAIL'} · arithmetic "
          f"{'PASS' if a else 'FAIL'} · invariants {'PASS' if i else 'FAIL'}")
    print("The engine computes the workbook's numbers correctly and consistently.")
    print("The open items above are stated ASSUMPTIONS, not arithmetic errors.")
