# -*- coding: utf-8 -*-
"""v3 regression suite — codifies everything the session verified."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from planner.workbook import load_workbook            # noqa: E402
from planner.weather import WindField, validate_worked_example  # noqa: E402
from planner import scheduler                          # noqa: E402
from planner.cost import compute                       # noqa: E402
from planner.risk import sweep                         # noqa: E402
from planner.optimize import optimality_gap            # noqa: E402
from planner.rules import RuleSet, translate           # noqa: E402


@pytest.fixture(scope="module")
def wf():
    return WindField()


@pytest.fixture(scope="module")
def wb():
    return load_workbook()


# ---- data layer -------------------------------------------------------------
def test_workbook_parses_and_validates(wb):
    assert wb.params.num_wtg == 12
    assert wb.by_key("TOP").duration_h == 5.0
    assert wb.by_key("BLADES").wind_max == 8.0
    assert wb.by_key("TESTING").working_hours is False
    # a section can only be lifted after its components are offloaded
    assert "MID1" in wb.by_key("MID2").predecessors
    assert "OFFLOAD_REST" in wb.by_key("MID2").predecessors


def test_lifts_are_uninterruptible_and_wind_capped(wb):
    """The archetype that makes the problem hard: crane lifts need one unbroken
    block inside working hours, under a wind limit."""
    for key in ("BOTTOM", "MID1", "TOP", "NACELLE", "BLADES"):
        a = wb.by_key(key)
        assert a.stoppable is False
        assert a.working_hours is True
        assert 0 < a.wind_max <= 10.0


# ---- kernel (the heart) -----------------------------------------------------
def test_worked_example():
    """A 5 h uninterruptible lift under an 08:00-20:00 window can start no later
    than 15:00 — the structural fact the whole kernel rests on.

    The startable fraction itself is a property of the wind series, so it is
    pinned only to a sane band: it must be scarce (the constraint has to bind)
    but not impossible. On the synthetic series in data/ it is ~13%.
    """
    we = validate_worked_example()
    assert we["latest_legal_start_15h"] is True
    assert 5.0 <= we["top_lift_start_pct"] <= 25.0


# ---- scheduler + audit ------------------------------------------------------
def test_schedule_audits_clean(wf):
    for cranes in (1, 2):
        s = scheduler.run(2018, 5, 15, num_crane_main=cranes, wf=wf)
        assert scheduler.audit(s, wf) == []


def test_multi_rule_never_worse(wf):
    plain = compute(scheduler.run(2015, 11, 15, num_crane_main=1, wf=wf)).total
    best, rule = scheduler.run_best(2015, 11, 15, num_crane_main=1, wf=wf)
    assert compute(best).total <= plain                 # portfolio >= plain greedy


# ---- risk -------------------------------------------------------------------
def test_p90_geq_p50_and_june_cheaper(wf):
    nov = sweep(11, 15, num_crane_main=1, wf=wf)
    jun = sweep(6, 15, num_crane_main=1, wf=wf)
    assert nov.p90_total >= nov.p50_total
    assert jun.p50_total < nov.p50_total                # the headline insight
    assert nov.n_feasible == nov.n_years                # runway guard classifies


# ---- optimiser --------------------------------------------------------------
def test_two_cranes_beat_one_and_three_in_may(wf):
    p = {c: sweep(5, 15, num_crane_main=c, wf=wf) for c in (1, 2, 3)}
    rob = {c: r.p50_total + 0.5 * (r.p90_total - r.p50_total) for c, r in p.items()}
    assert rob[2] < rob[1] and rob[2] < rob[3]          # 2 beats 1 and 3 in May


def test_floor_gap_sane():
    # "floor" is the calm-wind reference cost, not a proven lower bound
    g = optimality_gap(5, 2)
    assert 0 < g["gap_pct"] < 40
    assert g["floor_eur"] < g["actual_p50_eur"]


# ---- the rules system -------------------------------------------------------
def test_saturday_rule_raises_cost(wf):
    rs = RuleSet()
    tr = translate("No work on Saturdays", rs)
    assert tr["spec"]["type"] == "exclude_day" and tr["spec"]["dow"] == 5
    rs.approve(tr["spec"])
    wf2 = WindField(checks=rs.build_checks())
    base = sweep(5, 15, num_crane_main=2, wf=wf).p50_total
    with_rule = sweep(5, 15, num_crane_main=2, wf=wf2).p50_total
    assert with_rule > base                             # fewer hours -> dearer


def test_sunday_rule_is_nochange():
    tr = translate("no lifts on sundays", RuleSet())
    assert tr["spec"] is None and tr["note"] == "nochange"


def test_allow_sundays_reduces_cost(wf):
    rs = RuleSet()
    tr = translate("allow work on Sundays", rs)
    rs.approve(tr["spec"])
    wf2 = WindField(checks=rs.build_checks())
    base = sweep(5, 15, num_crane_main=2, wf=wf).p50_total
    with_rule = sweep(5, 15, num_crane_main=2, wf=wf2).p50_total
    assert with_rule < base                             # more hours -> cheaper


def test_blade_limit_override(wf):
    rs = RuleSet()
    tr = translate("blades only below 7 m/s", rs)
    assert tr["spec"] == {"type": "wind_override", "act": "BLADES", "limit": 7.0,
                          "text": "BLADES lifts limited to gust ≤ 7 m/s."}
    rs.approve(tr["spec"])
    wf2 = WindField(checks=rs.build_checks())
    base = sweep(5, 15, num_crane_main=2, wf=wf).p50_total
    with_rule = sweep(5, 15, num_crane_main=2, wf=wf2).p50_total
    assert with_rule > base


def test_unknown_rule_is_honest():
    tr = translate("no lifting within 2 hours of sunset", RuleSet())
    assert tr["spec"] is None                            # no fake number
    assert "engineer" in tr["note"]


def test_audit_clean_under_user_rule():
    rs = RuleSet()
    rs.approve({"type": "exclude_day", "dow": 5, "label": "Saturday",
                "text": "No work on Saturdays."})
    wf2 = WindField(checks=rs.build_checks())
    s = scheduler.run(2018, 5, 15, num_crane_main=2, wf=wf2)
    assert scheduler.audit(s, wf2) == []                 # audit uses same checks


def test_lower_bound_below_actual():
    # the capacity bound in planner/bounds.py (not the calm-wind reference in
    # optimize.py) must never exceed what the scheduler achieves
    from planner.bounds import cost_lower_bound
    from planner.cost import compute
    wf = WindField()
    for y in (2015, 2020):
        s = scheduler.run(y, 6, 15, num_crane_main=2, wf=wf)
        lb = cost_lower_bound(y, 6, 15, 2, wf, load_workbook())
        assert lb["total"] <= compute(s).total
