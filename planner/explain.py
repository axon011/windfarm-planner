"""
Graph-grounded "why" — causal traces through the schedule DAG.

"Why is turbine 7 late?" is a PATH question. Walk backwards from the target,
attributing each start delay to predecessor / crane-queue / weather. 100%
deterministic; an LLM may narrate the extracted chain, never reason it.
"""
from __future__ import annotations

from .scheduler import Scheduled
from .weather import WindField


def build_trace(sched: list[Scheduled], wf: WindField,
                target_id: str | None = None, max_hops: int = 8) -> dict:
    by_id = {s.task.id: s for s in sched}
    t0 = min(s.start_i for s in sched)
    if target_id is None or target_id not in by_id:
        target_id = max(sched, key=lambda s: s.end_i).task.id

    def crane_blocker(s: Scheduled):
        ck = s.task.crane_key
        if not ck:
            return None
        best = None
        for o in sched:
            if o.task.id != s.task.id and o.task.crane_key == ck and o.end_i <= s.start_i:
                if best is None or o.end_i > best.end_i:
                    best = o
        return best

    chain, cur, hops = [], by_id[target_id], 0
    weather_h = queue_h = 0
    while cur is not None and hops < max_hops:
        preds = [by_id[p] for p in cur.task.preds if p in by_id]
        pred = max(preds, key=lambda s: s.end_i) if preds else None
        pred_end = pred.end_i if pred else t0
        blk = crane_blocker(cur)
        blk_end = blk.end_i if blk else t0
        ready = max(pred_end, blk_end, t0)
        weather_h += max(0, cur.start_i - ready)
        q = max(0, blk_end - pred_end)
        queue_h += q
        if blk is not None and blk_end > pred_end:
            cause, nxt = f"queued behind {blk.task.id} on {cur.task.crane_key}", blk
        elif pred is not None:
            cause, nxt = f"followed {pred.task.id}", pred
        else:
            cause, nxt = "project start", None
        chain.append({"task": cur.task.id,
                      "start": str(wf.datetime_at(cur.start_i))[:16],
                      "cause": cause})
        cur, hops = nxt, hops + 1

    return {"target": target_id,
            "finish": str(wf.datetime_at(by_id[target_id].end_i - 1))[:16],
            "chain": chain,
            "weather_wait_days": round(weather_h / 24, 1),
            "queue_wait_days": round(queue_h / 24, 1)}
