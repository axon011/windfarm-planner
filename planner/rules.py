"""
RuleSet — the live, editable constraint checklist + the English->rule translator.

The RuleSet owns which checks are active (base assumptions toggleable,
workbook rules locked, user-added checks appended). translate() turns a
plain-English sentence into a PROPOSED spec — deterministic keyword rules
today, an LLM behind the same interface later. Nothing applies until approved;
the engine prices every proposal with a real re-run first (server layer).

AI adapts the rules; the engine does the maths.
"""
from __future__ import annotations

import hashlib
import json
import re

from .checks import (Check, default_checks, dynamic_check, exclude_day_check,
                     exclude_days_check, holiday_check, wind_override_check,
                     working_hours_check)

_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
         "friday": 4, "saturday": 5, "sunday": 6}
_ACTS = {"blade": "BLADES", "nacelle": "NACELLE", "hub": "HUB", "top": "TOP",
         "drivetrain": "DRIVETRAIN", "drive train": "DRIVETRAIN"}


class RuleSet:
    """The mutable rule state behind the Rules tab."""

    def __init__(self):
        self.holidays_on = True
        self.workdays: tuple = (0, 1, 2, 3, 4, 5)     # Mon–Sat (Parameters sheet)
        self.user_specs: list[dict] = []              # approved user rules

    # ---- engine side ------------------------------------------------------
    def build_checks(self) -> list[Check]:
        checks = [c for c in default_checks() if c.id == "wind_limit"]
        checks.append(working_hours_check(days=self.workdays))
        hc = holiday_check()
        hc.enabled = self.holidays_on
        checks.append(hc)
        for spec in self.user_specs:
            if not spec.get("on", True):
                continue
            c = _check_from_spec(spec)
            if c is not None:
                checks.append(c)
        return checks

    def version(self) -> str:
        blob = json.dumps({"h": self.holidays_on, "w": self.workdays,
                           "u": self.user_specs}, sort_keys=True, default=str)
        return hashlib.md5(blob.encode()).hexdigest()[:10]

    # ---- UI side ----------------------------------------------------------
    def describe(self) -> list[dict]:
        rules = [
            {"id": "wind_limit", "text": "Wind at or below each activity's gust "
             "limit (blades ≤ 8 m/s, upper lifts ≤ 9, offload/bottom ≤ 10).",
             "source": "workbook", "locked": True, "on": True},
            {"id": "working_hours", "text": _wh_text(self.workdays),
             "source": "workbook" if self.workdays == (0, 1, 2, 3, 4, 5) else "user-added",
             "locked": True, "on": True},
            {"id": "uninterruptible", "text": "Uninterruptible lifts need one "
             "unbroken weather window of their full duration.",
             "source": "workbook", "locked": True, "on": True},
            {"id": "access", "text": "Site access opens 15 Nov 2028 — no work before.",
             "source": "workbook", "locked": True, "on": True},
            {"id": "holidays", "text": "No work on German national holidays "
             "(9/year; regional not modelled — location unknown).",
             "source": "assumption", "locked": False, "on": self.holidays_on},
            {"id": "crews", "text": "One crew per task per turbine; crews & "
             "cranes unlimited, mobilisation cost binds.",
             "source": "assumption", "locked": True, "on": True},
        ]
        for i, spec in enumerate(self.user_specs):
            rules.append({"id": f"user{i}", "text": spec["text"],
                          "source": "user-added", "locked": False,
                          "on": spec.get("on", True),
                          "impact": spec.get("impact", "")})
        return rules

    def toggle(self, rule_id: str, on: bool) -> bool:
        if rule_id == "holidays":
            self.holidays_on = on
            return True
        m = re.fullmatch(r"user(\d+)", rule_id)
        if m and int(m.group(1)) < len(self.user_specs):
            self.user_specs[int(m.group(1))]["on"] = on
            return True
        return False

    def approve(self, spec: dict) -> None:
        if spec["type"] == "workdays":
            self.workdays = tuple(spec["days"])
        elif spec["type"] == "holidays_off":
            self.holidays_on = False
        else:
            self.user_specs.append(spec)


def _check_from_spec(spec: dict) -> Check | None:
    if spec["type"] == "exclude_day":
        return exclude_day_check(spec["dow"], spec["label"])
    if spec["type"] == "exclude_days":
        return exclude_days_check(tuple(spec["dows"]), spec.get("target", "all"))
    if spec["type"] == "wind_override":
        return wind_override_check(spec["act"], spec["limit"])
    if spec["type"] == "dynamic":
        return dynamic_check(spec["conditions"], spec.get("target", "all"),
                             spec.get("text", "Dynamic rule."))
    return None


def _wh_text(days: tuple) -> str:
    if days == (0, 1, 2, 3, 4, 5):
        return "Working-hours activities run Mon–Sat, 08:00–20:00 only."
    if days == (0, 1, 2, 3, 4, 5, 6):
        return "Working-hours activities run every day, 08:00–20:00 (Sundays allowed — user rule)."
    return "Working-hours activities run on a custom day set, 08:00–20:00."


# ---------------------------------------------------------------------------
# English -> proposed rule spec.
# HYBRID: deterministic keyword rules first (fast, free, covers the common
# cases); the LLM (llm.py, structured output, hard-validated) only for the
# long tail the keywords can't parse — and only when llm_ok=True (the demo
# server opts in; tests stay deterministic). Either way the spec is priced by
# a real engine re-run and human-approved before anything applies.
# ---------------------------------------------------------------------------
def translate(text: str, rs: RuleSet, llm_ok: bool = False) -> dict:
    """Returns {ok, spec|None, interp, scope, note, translator}."""
    out = _translate_keywords(text, rs)
    out["translator"] = "keyword"
    # fall through to the LLM only when the keywords didn't understand it
    if llm_ok and out.get("spec") is None and out.get("note") not in ("nochange", "lever"):
        got = _translate_via_llm(text, rs)
        if got is not None:
            got["translator"] = "llm"
            return got
    return out


def _translate_via_llm(text: str, rs: RuleSet) -> dict | None:
    from . import llm
    raw = llm.translate_llm(text)
    if raw is None:
        return None
    kind = raw["kind"]
    if kind == "exclude_day":
        names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                 "Saturday", "Sunday"]
        label = names[raw["dow"]]
        if raw["dow"] == 6 and 6 not in rs.workdays:
            return _nochange("Sundays are already non-working (Mon–Sat rule).")
        return {"ok": True,
                "spec": {"type": "exclude_day", "dow": raw["dow"],
                         "label": label, "text": f"No work on {label}s."},
                "interp": raw["interp"],
                "scope": "all working-hours activities · all 12 turbines"}
    if kind == "exclude_days":
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        days_label = "/".join(names[d] for d in raw["dows"])
        scope_txt = ("crane operations" if raw["target"] == "crane" else "work")
        return {"ok": True,
                "spec": {"type": "exclude_days", "dows": raw["dows"],
                         "target": raw["target"],
                         "text": f"No {scope_txt} on {days_label}."},
                "interp": raw["interp"],
                "scope": (f"{scope_txt} on {days_label} · all 12 turbines")}
    if kind == "workdays_include_sunday":
        if 6 in rs.workdays:
            return _nochange("Sundays are already working days.")
        return {"ok": True,
                "spec": {"type": "workdays", "days": (0, 1, 2, 3, 4, 5, 6),
                         "text": "Sundays allowed (7-day working)."},
                "interp": raw["interp"],
                "scope": "all working-hours activities · all 12 turbines"}
    if kind == "holidays_off":
        if not rs.holidays_on:
            return _nochange("Holiday working is already allowed.")
        return {"ok": True,
                "spec": {"type": "holidays_off",
                         "text": "Work allowed on national holidays."},
                "interp": raw["interp"],
                "scope": "9 holidays/year · all working-hours activities"}
    if kind == "wind_override":
        return {"ok": True,
                "spec": {"type": "wind_override", "act": raw["act"],
                         "limit": raw["limit"],
                         "text": f"{raw['act']} lifts limited to gust ≤ "
                                 f"{raw['limit']:g} m/s."},
                "interp": raw["interp"],
                "scope": f"all {raw['act']} lifts, every turbine"}
    if kind == "dynamic":
        scope_txt = ("crane operations" if raw["target"] == "crane" else
                     "all working-hours activities")
        return {"ok": True,
                "spec": {"type": "dynamic", "conditions": raw["conditions"],
                         "target": raw["target"], "text": raw["interp"]},
                "interp": raw["interp"],
                "scope": f"{scope_txt} · composed dynamically from "
                         f"{len(raw['conditions'])} condition(s)"}
    if kind == "nochange":
        return _nochange(raw.get("reason") or raw["interp"])
    return {"ok": True, "spec": None, "interp": raw["interp"],
            "scope": "not yet a registered check type",
            "note": (raw.get("reason") or "This needs a new check in the "
                     "engine — the AI drafts it, an engineer approves it, the "
                     "audit re-checks a schedule under it, then the sweep prices it.")}


def _translate_keywords(text: str, rs: RuleSet) -> dict:
    """The deterministic keyword translator (fast, free, no API)."""
    t = text.lower().strip()
    if not t:
        return {"ok": False}

    # allow Sundays / 7-day working
    if "sunday" in t and any(k in t for k in ("allow", "work on", "include", "permit", "add")):
        if 6 in rs.workdays:
            return _nochange("Sundays are already working days under the current rules.")
        return {"ok": True,
                "spec": {"type": "workdays", "days": (0, 1, 2, 3, 4, 5, 6),
                         "text": "Sundays allowed (7-day working)."},
                "interp": "Extend working days to include Sundays (07-day week, 08:00–20:00).",
                "scope": "all working-hours activities · all 12 turbines"}

    # block a named day — ONLY for simple, unqualified phrasings. A sentence
    # with structure ("alternate days", "starting from", "except", a specific
    # resource, a MONTH or other time qualifier) is beyond a keyword match:
    # fall through to the LLM rather than risk a confidently wrong translation.
    # (live catch: "no work all Tuesday in July" once keyword-matched to ALL
    # Tuesdays — the month qualifier was silently dropped.)
    _complex = ("alternat", "every other", "starting", "except", "unless",
                "only", "between", "after", "before", "operator", "crane",
                "crain", "crew", "shift", "second", "third", "during",
                "week of", "first", "last",
                "january", "february", "march", "april", " in may",
                "june", "july", "august", "september", "october",
                "november", "december", " in jan", " in feb", " in mar",
                " in apr", " in jun", " in jul", " in aug", " in sep",
                " in oct", " in nov", " in dec")
    simple = not any(k in t for k in _complex)
    for name, dow in _DAYS.items():
        if simple and name in t and any(k in t for k in ("no ", "block", "not ", "without", "ban", "stop")):
            if dow == 6 and 6 not in rs.workdays:
                return _nochange("Sundays are already non-working (Mon–Sat rule).")
            label = name.capitalize()
            return {"ok": True,
                    "spec": {"type": "exclude_day", "dow": dow, "label": label,
                             "text": f"No work on {label}s."},
                    "interp": f"Block all site work on {label}s.",
                    "scope": "all working-hours activities · all 12 turbines"}
    if simple and "weekend" in t:
        return {"ok": True,
                "spec": {"type": "exclude_day", "dow": 5, "label": "Saturday",
                         "text": "No work on Saturdays (weekends fully off)."},
                "interp": "Block Saturdays as well as Sundays (full weekend off).",
                "scope": "all working-hours activities · all 12 turbines"}

    # night work
    if "night" in t:
        return _nochange("Working hours already end at 20:00 — night work is excluded.")

    # holidays
    if "holiday" in t:
        if any(k in t for k in ("allow", "work", "include", "ignore")):
            if not rs.holidays_on:
                return _nochange("Holiday working is already allowed (the holiday rule is off).")
            return {"ok": True, "spec": {"type": "holidays_off",
                                         "text": "Work allowed on national holidays."},
                    "interp": "Allow work on German national holidays.",
                    "scope": "9 holidays/year · all working-hours activities"}
        return _nochange("National holidays are already non-working days.")

    # per-activity wind-limit override, e.g. "blades only below 7 m/s"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m/s|ms|meter|metre)?", t)
    for word, key in _ACTS.items():
        if word in t and m:
            limit = float(m.group(1))
            if 2 <= limit <= 25:
                return {"ok": True,
                        "spec": {"type": "wind_override", "act": key, "limit": limit,
                                 "text": f"{key} lifts limited to gust ≤ {limit:g} m/s."},
                        "interp": f"Tighten the {key} lift wind limit to {limit:g} m/s.",
                        "scope": f"all {key} lifts, every turbine"}

    # gust margin is a lever, not a rule
    if any(k in t for k in ("gust", "storm", "margin", "safety factor")):
        return {"ok": True, "spec": None,
                "interp": "That is the gust stress-test lever, not a schedule rule.",
                "scope": "use the ×1.15 / ×1.3 buttons on the plan tab",
                "note": "lever"}

    return {"ok": True, "spec": None,
            "interp": f"Restrict scheduling according to: “{text.strip()}”.",
            "scope": "not yet a registered check type",
            "note": ("This needs a new check in the engine — the AI drafts it, an "
                     "engineer approves it, the audit re-checks a schedule under it, then "
                     "the sweep prices it. No number until then.")}


def _nochange(reason: str) -> dict:
    return {"ok": True, "spec": None, "interp": reason,
            "scope": "no affected activities", "note": "nochange"}
