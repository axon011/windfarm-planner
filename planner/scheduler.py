"""
Resource-pipelined list scheduler.

Resource model: one crew per task per turbine — run 2 turbines in parallel and
you deploy 2 crews. Crews and cranes are unlimited in supply but cost money to
mobilise, so mobilisation is what binds, not headcount. Therefore:

  * CRANES are the only contended resources — each physical unit is a
    single-server queue (key "Main Crane#u0"); the main crane is round-robin
    across units, each unit with its OWN relocation chain.
  * CREWS never block — every task brings its own crew. Their cost (incl.
    mobilisation at peak deployment) is charged by cost.py.

Scheduling method — MULTI-RULE portfolio (empirically chosen): over the
19 synthetic weather-years the default rule alone costs up to 14.6% more than
the cheapest of the six for Nov / 1 crane, and up to 6.5% more for Jun / 2
cranes, so we run a small portfolio of deterministic tie-break rules and keep the cheapest schedule. `run()` uses one rule (fast, for sweeps); `run_best()` runs the
portfolio (for the final quoted plan).

audit() re-checks a finished schedule: precedence, per-unit crane
serialization, and qualifying-hours compliance. It uses the SAME plug-in checks
as the scheduler, so it can catch placement errors but not an error in a check.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .weather import WindField
from .workbook import CRANE_MAIN, CRANE_PRE, Activity, Workbook, load_workbook


class ScheduleError(Exception):
    pass


@dataclass
class Task:
    id: str
    wtg: int                  # -1 for project-level
    step: int
    act: Activity
    preds: list[str] = field(default_factory=list)
    crane_key: str | None = None


@dataclass
class Scheduled:
    task: Task
    start_i: int
    end_i: int


def crane_type(key: str | None) -> str | None:
    return key.split("#u")[0] if key else None


def _crane_key(act: Activity, w: int, n_main: int) -> str | None:
    if act.crane == CRANE_MAIN:
        return f"{CRANE_MAIN}#u{w % n_main}"
    if act.crane not in ("none", "", None):
        return act.crane
    return None


def build_tasks(wb: Workbook, num_crane_main: int = 1) -> dict[str, Task]:
    n = max(1, num_crane_main)
    tasks: dict[str, Task] = {}
    handovers = []
    blades_per = wb.params.blades_per_wtg

    for w in range(wb.params.num_wtg):
        tid = lambda k: f"{k}#{w}"  # noqa: E731
        for step, act in enumerate(wb.per_wtg):
            preds = [tid(p) for p in act.predecessors]
            ck = _crane_key(act, w, n)
            if act.key == "BLADES":                     # 3 separate lifts
                prev = preds
                for b in range(blades_per):
                    bid = f"BLADES{b + 1}#{w}"
                    tasks[bid] = Task(bid, w, step, act, list(prev), ck)
                    prev = [bid]
                continue
            preds = [f"BLADES{blades_per}#{w}" if p == tid("BLADES") else p
                     for p in preds]
            tasks[tid(act.key)] = Task(tid(act.key), w, step, act, preds, ck)
        handovers.append(tid("HANDOVER_WTG"))

        # main-crane relocation: unit (w % n) moves from its previous turbine
        if w >= n:
            rm = wb.reloc(CRANE_MAIN)
            ck = f"{CRANE_MAIN}#u{w % n}"
            tasks[f"RELOC_MAIN#{w}"] = Task(f"RELOC_MAIN#{w}", w, -1, rm,
                                            [f"BLADES{blades_per}#{w - n}"], ck)
            tasks[f"MID2#{w}"].preds.append(f"RELOC_MAIN#{w}")
        # pre-install crane: single unit
        if w >= 1:
            rp = wb.reloc(CRANE_PRE)
            tasks[f"RELOC_PRE#{w}"] = Task(f"RELOC_PRE#{w}", w, -1, rp,
                                           [f"MID1#{w - 1}"], CRANE_PRE)
            tasks[f"BOTTOM#{w}"].preds.append(f"RELOC_PRE#{w}")

    tasks["HANDOVER_SITE"] = Task("HANDOVER_SITE", -1, 99, wb.site_handover,
                                  handovers)
    return tasks


# ---------------------------------------------------------------------------
# the multi-rule tie-break portfolio (deterministic; keep the cheapest)
# ---------------------------------------------------------------------------
def _is_main(t: Task) -> bool:
    return bool(t.crane_key and CRANE_MAIN in t.crane_key)


TIEBREAKS: dict[str, callable] = {
    "wtg-first":    lambda t: (t.wtg, t.step),
    "step-first":   lambda t: (t.step, t.wtg),
    "spread":       lambda t: (t.step, -t.wtg),
    "crane-first":  lambda t: (0 if _is_main(t) else 1, t.wtg, t.step),
    "longest-first": lambda t: (-t.act.duration_h, t.wtg, t.step),
    "reverse-wtg":  lambda t: (-t.wtg, t.step),
}


def run(start_year: int, start_month: int, start_day: int, *,
        num_crane_main: int = 1, wf: WindField | None = None,
        wb: Workbook | None = None, tiebreak: str = "wtg-first",
        crane_out: tuple | None = None) -> list[Scheduled]:
    """One deterministic schedule with the given tie-break rule.

    crane_out = (offset_days, duration_days): a one-off MAIN-CRANE outage (e.g.
    the operator is off sick) starting `offset_days` into the campaign for
    `duration_days`. Any main-crane lift that would overlap it is pushed to
    after — its knock-on delay is what the re-run prices."""
    wb = wb or load_workbook()
    wf = wf or WindField()
    start_i = wf.start_index_for(start_year, start_month, start_day)
    if start_i is None:
        raise ScheduleError(f"start {start_year}-{start_month:02d} past wind record")
    tb = TIEBREAKS[tiebreak]
    blackout = None
    if crane_out:
        b0 = start_i + int(round(crane_out[0])) * 24
        blackout = (b0, b0 + int(round(crane_out[1])) * 24)

    tasks = build_tasks(wb, num_crane_main)
    done: dict[str, Scheduled] = {}
    crane_free: dict[str, int] = {}

    def earliest(t: Task) -> int:
        e = start_i
        for p in t.preds:
            e = max(e, done[p].end_i)
        if t.crane_key:
            e = max(e, crane_free.get(t.crane_key, start_i))
        return e

    remaining = dict(tasks)
    while remaining:
        ready = [t for t in remaining.values() if all(p in done for p in t.preds)]
        if not ready:
            raise ScheduleError("precedence deadlock")
        t = min(ready, key=lambda x: (earliest(x),) + tuple(tb(x)))
        win = wf.window_for(t.act, earliest(t))
        if win is None:
            raise ScheduleError(f"no feasible window for {t.id} within a year")
        s_i, e_i = win
        # main-crane outage: a lift can't overlap the blackout → push it after
        if blackout and t.crane_key and crane_type(t.crane_key) == "Main Crane":
            b0, b1 = blackout
            guard = 0
            while s_i < b1 and e_i > b0 and guard < 4:
                win = wf.window_for(t.act, b1)
                if win is None:
                    raise ScheduleError(f"no window for {t.id} after crane outage")
                s_i, e_i = win
                guard += 1
        done[t.id] = Scheduled(t, s_i, e_i)
        if t.crane_key:
            crane_free[t.crane_key] = e_i
        del remaining[t.id]
    return list(done.values())


def run_best(start_year: int, start_month: int, start_day: int, *,
             num_crane_main: int = 1, wf: WindField | None = None,
             wb: Workbook | None = None,
             cost_fn=None) -> tuple[list[Scheduled], str]:
    """Multi-rule portfolio: try every tie-break, keep the cheapest schedule.
    cost_fn(scheduled) -> float; defaults to cost.compute().total."""
    if cost_fn is None:
        from .cost import compute
        cost_fn = lambda s: compute(s).total  # noqa: E731
    best, best_cost, best_rule = None, float("inf"), ""
    for name in TIEBREAKS:
        try:
            s = run(start_year, start_month, start_day,
                    num_crane_main=num_crane_main, wf=wf, wb=wb, tiebreak=name)
        except ScheduleError:
            continue
        c = cost_fn(s)
        if c < best_cost:
            best, best_cost, best_rule = s, c, name
    if best is None:
        raise ScheduleError("no rule produced a feasible schedule")
    return best, best_rule


# ---------------------------------------------------------------------------
# audit: re-check a finished schedule with the same plug-in checks
# ---------------------------------------------------------------------------
def audit(scheduled: list[Scheduled], wf: WindField) -> list[str]:
    problems: list[str] = []
    by_id = {s.task.id: s for s in scheduled}

    for s in scheduled:                                   # precedence
        for p in s.task.preds:
            if by_id[p].end_i > s.start_i:
                problems.append(f"{s.task.id} starts before {p} ends")

    crane_keys = {s.task.crane_key for s in scheduled if s.task.crane_key}
    for ck in crane_keys:                                 # per-unit serialization
        spans = sorted((s.start_i, s.end_i, s.task.id)
                       for s in scheduled if s.task.crane_key == ck)
        for (a0, a1, ia), (b0, b1, ib) in zip(spans, spans[1:]):
            if b0 < a1:
                problems.append(f"crane {ck}: {ia} overlaps {ib}")

    import math
    for s in scheduled:                                   # checks compliance
        a = s.task.act
        q = wf.qualifying(a)
        L = math.ceil(a.duration_h)
        if not a.stoppable:
            if s.end_i - s.start_i != L or not q[s.start_i:s.end_i].all():
                problems.append(f"{s.task.id}: uninterruptible block violates checks")
        else:
            if int(q[s.start_i:s.end_i].sum()) < L:
                problems.append(f"{s.task.id}: fewer than {L} qualifying hours in span")
    return problems


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    wf = WindField()
    sched = run(2020, 11, 15, num_crane_main=1, wf=wf)
    span = (max(s.end_i for s in sched) - min(s.start_i for s in sched)) / 24
    print(f"tasks {len(sched)}  span {span:.0f} d  audit:",
          audit(sched, wf) or "OK")
