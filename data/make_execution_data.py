"""
Generate the synthetic execution-data workbook the planner reads.

`ExecutionData.xlsx` is the project definition: how many turbines, what
activities each one needs, how long they take, which crane and crew they
consume, whether they can be interrupted, the wind limit for each, and the
cost book. The planner treats it as the single source of truth and parses it
once into a validated model (see planner/workbook.py) — nothing is hard-coded
in Python, so changing this file changes the answer.

Everything here is representative rather than measured: the erection sequence
and terminology follow how onshore turbines are actually built (tower sections
bottom-up, then nacelle, drive train, hub, blades, then electrical works,
energisation, commissioning, a testing soak, handover), and the rates are
plausible order-of-magnitude figures for a European onshore project. Swap in
real project data and the engine runs unchanged.

Usage:  python data/make_execution_data.py [--out data/ExecutionData.xlsx]
"""
from __future__ import annotations

import argparse
import os
from datetime import date

import openpyxl
from openpyxl.styles import Font

BOLD = Font(bold=True)

# --- project parameters -----------------------------------------------------
NUM_WTG = 12
BLADES_PER_WTG = 3
EARLIEST_ACCESS = date(2028, 11, 15)   # deliberately mid-winter: the plan has
                                       # to decide whether to wait for summer

# --- activities -------------------------------------------------------------
# name, workers, role, crane, duration_h, basis, working_hours, stoppable,
# wind_max, wind_min
NONE = "none"
MAIN, PRE, OFFLOAD = "Main Crane", "Pre-install Crane", "Offload Crane"

ACTIVITIES = [
    ("Access to site",                    0, NONE,            NONE,    0.0, "per project", "Yes", "Yes", 25.0, 0.0),
    ("Offload and prep for Bottom & Mid 1", 4, "Offload Crew", OFFLOAD, 6.0, "per WTG",     "Yes", "Yes", 12.0, 0.0),
    ("Offloads and prep for all other components", 4, "Offload Crew", OFFLOAD, 10.0, "per WTG", "Yes", "Yes", 12.0, 0.0),
    ("BOTTOM SECTION",                    6, "Erection Crew", MAIN,    4.0, "per WTG",     "Yes", "No",   9.0, 0.0),
    ("MID 1 Section",                     6, "Erection Crew", MAIN,    3.5, "per WTG",     "Yes", "No",   9.0, 0.0),
    ("MID 2 Section",                     6, "Erection Crew", MAIN,    3.5, "per WTG",     "Yes", "No",   9.0, 0.0),
    ("MID 3 Section",                     6, "Erection Crew", MAIN,    3.5, "per WTG",     "Yes", "No",   9.0, 0.0),
    ("TOP Section",                       6, "Erection Crew", MAIN,    5.0, "per WTG",     "Yes", "No",   9.0, 0.0),
    ("NACELLE",                           6, "Erection Crew", MAIN,    5.0, "per WTG",     "Yes", "No",   9.0, 0.0),
    ("DRIVE TRAIN",                       5, "Erection Crew", MAIN,    4.0, "per WTG",     "Yes", "No",   8.0, 0.0),
    ("HUB",                               5, "Erection Crew", MAIN,    3.0, "per WTG",     "Yes", "No",   8.0, 0.0),
    ("BLADES",                            5, "Erection Crew", MAIN,    4.0, "per blade",   "Yes", "No",   8.0, 0.0),
    ("FINAL TIGHTENING",                  4, "Erection Crew", NONE,    8.0, "per WTG",     "Yes", "Yes", 15.0, 0.0),
    ("Lift",                              3, "Erection Crew", NONE,    6.0, "per WTG",     "Yes", "Yes", 15.0, 0.0),
    ("ELECTRICAL INSTALLATION, TEST & REPORTS", 4, "Electrical Crew", NONE, 24.0, "per WTG", "Yes", "Yes", 18.0, 0.0),
    ("Transport Tools/Supports return from wtg to warehouse/stock area", 2, "Offload Crew", NONE, 4.0, "per WTG", "Yes", "Yes", 20.0, 0.0),
    ("Contractor Quality review",         2, "Quality Engineer", NONE, 8.0, "per WTG",     "Yes", "Yes", 20.0, 0.0),
    ("ENERGIZATION",                      3, "Electrical Crew", NONE,  4.0, "per WTG",     "Yes", "No",  15.0, 0.0),
    ("Commissioning",                     3, "Commissioning Crew", NONE, 16.0, "per WTG",  "Yes", "Yes", 20.0, 3.0),
    ("Testing",                           0, NONE,            NONE,  120.0, "per WTG",     "No",  "Yes", 25.0, 4.0),
    ("FINAL WORKS WTG HANDOVER",          3, "Site Management", NONE,  8.0, "per WTG",     "Yes", "Yes", 20.0, 0.0),
    ("Handover of site to customer",      3, "Site Management", NONE, 16.0, "per project", "Yes", "Yes", 20.0, 0.0),
    # crane relocations: stoppable, and allowed outside working hours
    ("Crane Relocation",                  6, "Erection Crew", MAIN,    8.0, "per WTG",     "No",  "Yes", 15.0, 0.0),
    ("Crane Relocation",                  4, "Erection Crew", PRE,     4.0, "per WTG",     "No",  "Yes", 15.0, 0.0),
]

# --- precedence: step -> (name, [must-follow steps]) ------------------------
SEQUENCE = [
    ("0",  "Access to site", []),
    ("1",  "Offload and prep for Bottom & Mid 1", ["0"]),
    ("2",  "Offloads and prep for all other components", ["1"]),
    ("3",  "BOTTOM SECTION", ["1"]),
    ("4",  "MID 1 Section", ["3"]),
    ("5",  "MID 2 Section", ["4", "2"]),
    ("6",  "MID 3 Section", ["5"]),
    ("7",  "TOP Section", ["6"]),
    ("8",  "NACELLE", ["7"]),
    ("9",  "DRIVE TRAIN", ["8"]),
    ("10", "HUB", ["9"]),
    ("11", "BLADES", ["10"]),
    ("12", "FINAL TIGHTENING", ["11"]),
    ("13", "Lift", ["12"]),
    ("14", "ELECTRICAL INSTALLATION, TEST & REPORTS", ["13"]),
    ("15", "Transport Tools/Supports return from wtg to warehouse/stock area", ["14"]),
    ("16", "Contractor Quality review", ["15"]),
    ("17", "ENERGIZATION", ["16"]),
    ("18", "Commissioning", ["17"]),
    ("19", "Testing", ["18"]),
    ("20", "FINAL WORKS WTG HANDOVER", ["19"]),
    ("21", "Handover of site to customer", ["20"]),
]

LABOUR_MOB_DAYS_EACH_WAY = 2     # crews travel in and out; charged at the hourly rate

LABOUR_RATES = {                 # EUR per hour per worker
    "Erection Crew": 98.0,
    "Offload Crew": 72.0,
    "Electrical Crew": 88.0,
    "Commissioning Crew": 110.0,
    "Quality Engineer": 95.0,
    "Site Management": 120.0,
}

# item -> (daily rate EUR, mobilisation/demobilisation lump EUR)
EQUIPMENT = {
    MAIN:            (14000.0, 220000.0),
    PRE:              (5500.0,  85000.0),
    OFFLOAD:          (3200.0,  35000.0),
    "Site Cost":      (8500.0,      0.0),
    "Site Security":  (1400.0,      0.0),
}


def _sheet(wb, title):
    ws = wb.create_sheet(title)
    return ws


def build() -> openpyxl.Workbook:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # --- Read Me ------------------------------------------------------------
    ws = _sheet(wb, "Read Me")
    for row in [
        ("Synthetic execution data — wind-farm installation planner",),
        ("",),
        ("This workbook defines one installation project. It is generated by",),
        ("data/make_execution_data.py and contains no client data.",),
        ("",),
        ("Three constraints interact, and their interaction is the hard part:",),
        ("  1. Working hours — most activities only run Mon-Sat 08:00-20:00.",),
        ("  2. Uninterruptible — a crane lift cannot be paused; it needs one",),
        ("     unbroken block of its full duration.",),
        ("  3. Wind — each activity has a maximum wind speed (a few also have a",),
        ("     minimum). An uninterruptible lift needs the wind to stay under",),
        ("     its limit for the whole block.",),
        ("",),
        ("Worked example: TOP Section is 5 h, working-hours, uninterruptible,",),
        ("limit 9 m/s. A calm window opening at 17:00 is useless — five",),
        ("continuous hours will not fit before 20:00. The latest legal start",),
        ("is 15:00.",),
    ]:
        ws.append(row)
    ws["A1"].font = BOLD

    # --- Parameters ---------------------------------------------------------
    ws = _sheet(wb, "Parameters")
    ws.append(("Parameter", "Value"))
    ws["A1"].font = BOLD
    ws["B1"].font = BOLD
    for row in [
        ("Number of WTGs on site", NUM_WTG),
        ("Blades per WTG", BLADES_PER_WTG),
        ("Working hours start", "08:00"),
        ("Working hours end", "20:00"),
        ("Working days", "Mon-Sat"),
        ("Earliest Access to Site Date", EARLIEST_ACCESS),
    ]:
        ws.append(row)

    # --- Durations & Resource ----------------------------------------------
    ws = _sheet(wb, "Durations&Resource")
    header = ("Process Name", "Workers", "Role", "Crane", "Duration (h)",
              "Basis", "Working hours", "Stoppable")
    ws.append(header)
    for c in ws[1]:
        c.font = BOLD
    for (name, workers, role, crane, dur, basis, wh, stop, _mx, _mn) in ACTIVITIES:
        ws.append((name, workers, role, crane, dur, basis, wh, stop))

    # --- Sequence -----------------------------------------------------------
    ws = _sheet(wb, "Sequence")
    ws.append(("Step", "Process Name", "Must follow"))
    for c in ws[1]:
        c.font = BOLD
    for step, name, follows in SEQUENCE:
        ws.append((step, name, ", ".join(follows)))

    # --- Wind Limits --------------------------------------------------------
    ws = _sheet(wb, "Wind Limits")
    ws.append(("Process Name", "Max wind (m/s)", "Min wind (m/s)"))
    for c in ws[1]:
        c.font = BOLD
    seen = set()
    for (name, _w, _r, crane, _d, _b, _wh, _s, mx, mn) in ACTIVITIES:
        if name == "Crane Relocation":
            label = f"Crane Relocation ({'Main Crane' if crane == MAIN else 'Pre-Install Crane'})"
        else:
            label = name
        if label in seen:
            continue
        seen.add(label)
        ws.append((label, mx, mn if mn else None))
    ws.append(("Crane Set-up / rigging / de-rigging (applies to all crane moves)",
               15.0, None))

    # --- Cost ---------------------------------------------------------------
    ws = _sheet(wb, "Cost")
    ws.append(("LABOUR RATES",))
    ws["A1"].font = BOLD
    ws.append(("Role", "EUR/hour", None, None, "Mob/demob days each way"))
    for role, rate in LABOUR_RATES.items():
        ws.append((role, rate, None, None, LABOUR_MOB_DAYS_EACH_WAY))
    ws.append((None,))
    ws.append(("Notes: crews mobilise 2 days each way, charged at the hourly rate.",))
    ws.append((None,))
    r = ws.max_row + 1
    ws.cell(row=r, column=1, value="SITE & EQUIPMENT COSTS").font = BOLD
    ws.append(("Item", "EUR/day", None, None, "Mob/demob lump (EUR)"))
    for item, (daily, lump) in EQUIPMENT.items():
        ws.append((item, daily, None, None, lump if lump else None))

    return wb


def main() -> None:
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "ExecutionData.xlsx"))
    args = ap.parse_args()
    wb = build()
    wb.save(args.out)
    print(f"wrote {args.out}")
    print(f"  {NUM_WTG} turbines, {len(ACTIVITIES)} activity rows, "
          f"{len(SEQUENCE)} sequence steps")
    print(f"  earliest access {EARLIEST_ACCESS}")


if __name__ == "__main__":
    main()
