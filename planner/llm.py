"""
LLM translator backend — English rule -> structured spec proposal.

The AI boundary, applied to rule ingestion: the LLM's ONLY freedom is choosing
which registered check type a sentence maps to (structured output, schema-
enforced). It never prices anything — every spec is validated, then priced by
a real engine re-run, then human-approved. If the LLM is unavailable or its
output fails validation, the deterministic keyword translator's honest
fallback stands. Failure mode is always "no rule", never "wrong rule".

Backend ladder (env WINDPLAN_LLM): offline | oauth | api | auto (default).
  oauth — Claude subscription token from ~/.claude/.credentials.json
          (dev: costs nothing against a metered API budget)
  api   — ANTHROPIC_API_KEY (the metered demo key)
Model: claude-haiku-4-5 — the project's deliberate budget choice
($1/$5 per MTok; a rule translation is ~600 tokens ≈ $0.001, cached).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

MODEL = "claude-haiku-4-5"
IN_RATE, OUT_RATE = 1.0 / 1e6, 5.0 / 1e6          # USD per token

# The CHAT agent uses a stronger model: answering an arbitrary compositional
# question means REASONING about which engine tools to call and composing the
# results — that is where the bigger model earns its price (rule translation,
# by contrast, is constrained classification the schema already pins down).
CHAT_MODEL = "claude-sonnet-5"
CHAT_IN_RATE, CHAT_OUT_RATE = 3.0 / 1e6, 15.0 / 1e6    # Sonnet 5 (conservative)

# spend ledgers (module-level; surfaced in the demo UI). Kept separate so the
# UI can show cheap rule-translation spend vs the pricier chat spend.
LEDGER = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0,
          "cache_hits": 0, "mode": None}
CHAT_LEDGER = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0,
               "mode": None}
_cache: dict[str, dict] = {}


def chat_client_and_model():
    """(client, model) for the agentic chat, or (None, None) when offline.
    Bills to whatever backend mode() resolves — incl. the session API key."""
    return _client(), CHAT_MODEL


# --- cost-book extraction from a supplier quote (the AI ingest edge) --------
EXTRACT_LEDGER = {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                  "usd": 0.0, "mode": None}


def extract_costs(text: str, fields: list) -> list | None:
    """Read a supplier quote and propose values for the known cost fields.
    Returns [{field, value, evidence, reason}] — validated against the field
    whitelist — or None if offline/error. NEVER applies anything: the caller
    prices it and a human approves. Uses Sonnet (messy quote -> right field is
    reasoning). Only the pasted text crosses to the model."""
    client = _client()
    if client is None:
        return None
    paths = {f["path"] for f in fields}
    guide = "\n".join(f"- {f['path']}  ({f['group']} — {f['name']}, "
                      f"currently €{f['base']:,.0f})" for f in fields)
    schema = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "reason": {"type": "string",
                           "description": "which quote line this is and why it "
                                          "maps to this field"},
                "field": {"type": "string", "enum": sorted(paths)},
                "value": {"type": "number",
                          "description": "the euro amount, digits only"},
                "evidence": {"type": "string",
                             "description": "the exact quote text this came from"},
            },
            "required": ["reason", "field", "value", "evidence"],
            "additionalProperties": False}}},
        "required": ["items"], "additionalProperties": False}
    system = (
        "You extract rates from a wind-farm installation supplier quote and map "
        "each to one of the engine's known cost fields. Quotes may be in ENGLISH "
        "or GERMAN. Units: daily_rate is €/day, mob_lump is a one-off € "
        "mobilisation/demobilisation fee, labour_rate is €/hour. Rules: "
        "(1) Only emit a field when the quote clearly states that rate — skip "
        "anything absent or ambiguous rather than guess. "
        "(2) One field per line item; strip currency symbols and thousands "
        "separators. GERMAN NUMBER FORMAT uses dots for thousands and comma for "
        "decimals: '265.000 EUR' = 265000, '14.200' = 14200, '1.234,50' = "
        "1234.50 — never read '265.000' as 265. "
        "(3) NEVER reuse a euro amount already mapped to another field — every "
        "value must come from its own line naming that specific resource; if a "
        "resource has no stated price, skip it. "
        "(4) If a rate is given per week or per month, do NOT convert — skip it "
        "and note why in reason (the engine expects per-day). "
        "(5) German terms: Hauptkran = Main Crane; Vormontagekran = Pre-install "
        "Crane; Entladekran = Offload Crane; Tagessatz / pro Tag = daily_rate; "
        "An- und Abtransport / Mobilisierung pauschal = mob_lump; pro Stunde = "
        "labour_rate; Inbetriebnahme-Ingenieur = Commissioner; Monteur = "
        "Installation Worker. "
        "(6) A human reviews and approves every value before it is used, so be "
        "precise, not exhaustive.\n\nKnown fields:\n" + guide)
    try:
        resp = client.messages.create(
            model=CHAT_MODEL, max_tokens=1500, system=system,
            # NB: no temperature override — Sonnet runs with adaptive thinking,
            # which rejects one (a silent 0/4 extraction failure taught us)
            output_config={"format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": f"Quote:\n{text.strip()}"}])
        EXTRACT_LEDGER["calls"] += 1
        EXTRACT_LEDGER["input_tokens"] += resp.usage.input_tokens
        EXTRACT_LEDGER["output_tokens"] += resp.usage.output_tokens
        EXTRACT_LEDGER["usd"] += (resp.usage.input_tokens * CHAT_IN_RATE +
                                  resp.usage.output_tokens * CHAT_OUT_RATE)
        EXTRACT_LEDGER["mode"] = mode()
        out = next((b.text for b in resp.content if b.type == "text"), None)
        raw = json.loads(out) if out else {}
    except Exception:  # noqa: BLE001 — any failure -> no proposal, never wrong
        return None
    good, seen = [], set()
    for it in raw.get("items", []):
        f, v = it.get("field"), it.get("value")
        if f in paths and f not in seen and isinstance(v, (int, float)) \
           and not isinstance(v, bool) and 0 < v <= 10_000_000:
            seen.add(f)                     # one value per field (first wins)
            good.append({"field": f, "value": float(v),
                         "evidence": str(it.get("evidence", ""))[:160],
                         "reason": str(it.get("reason", ""))[:160]})
    return good


def record_chat_usage(usage) -> None:
    CHAT_LEDGER["calls"] += 1
    CHAT_LEDGER["input_tokens"] += usage.input_tokens
    CHAT_LEDGER["output_tokens"] += usage.output_tokens
    CHAT_LEDGER["usd"] += (usage.input_tokens * CHAT_IN_RATE +
                           usage.output_tokens * CHAT_OUT_RATE)
    CHAT_LEDGER["mode"] = mode()

# the structured-output contract: the LLM may ONLY pick from registered kinds
# NOTE: property ORDER is deliberate — reasoning fields first, decision last,
# so the model reasons before committing to a kind (think-then-answer).
_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string",
                   "description": "brief reasoning: which kind matches and why"},
        "interp": {"type": "string",
                   "description": "one-sentence plain-English interpretation"},
        "kind": {"type": "string",
                 "enum": ["exclude_day", "exclude_days",
                          "workdays_include_sunday", "holidays_off",
                          "wind_override", "dynamic",
                          "nochange", "unsupported"]},
        "conditions": {"type": ["array", "null"],
                       "items": {"type": "object",
                                 "properties": {
                                     "field": {"type": "string"},
                                     "op": {"type": "string"},
                                     "value": {"anyOf": [
                                         {"type": "number"},
                                         {"type": "boolean"},
                                         {"type": "string"},
                                         {"type": "array",
                                          "items": {"type": ["number",
                                                             "string"]}}]}},
                                 "required": ["field", "op", "value"],
                                 "additionalProperties": False},
                       "description": "only for dynamic: conditions that "
                                      "define when work is BLOCKED (ANDed)"},
        "dow": {"type": ["string", "integer", "null"],
                "description": "weekday NAME 'Mon'..'Sun' (always use the "
                               "name, never a number); only for exclude_day"},
        "dows": {"type": ["array", "null"],
                 "items": {"type": ["string", "integer"]},
                 "description": "list of weekday NAMES 'Mon'..'Sun' (always "
                                "names, never numbers); only for exclude_days"},
        "target": {"type": ["string", "null"],
                   "description": "only for exclude_days: 'crane' to block "
                                  "crane operations only, 'all' for all work"},
        "act": {"type": ["string", "null"],
                "description": "only for wind_override: one of BLADES, "
                               "NACELLE, HUB, TOP, DRIVETRAIN"},
        "limit": {"type": ["number", "null"],
                  "description": "gust limit m/s; only for wind_override"},
    },
    "required": ["reason", "interp", "kind"],
    "additionalProperties": False,
}

_SYSTEM = (
    "You translate a wind-farm scheduling rule, written in any language, into "
    "one of the registered check types of a deterministic scheduling engine. "
    "You NEVER estimate costs or schedules — the engine prices every rule "
    "itself.\n\n"
    "Context: 12-turbine wind-farm installation. Working hours are Mon-Sat "
    "08:00-20:00 (Sundays and German national holidays are ALREADY "
    "non-working; night work is ALREADY excluded). Crane-lift gust limits: "
    "blades 8 m/s, upper tower/nacelle/hub/drivetrain 9, offload/bottom 10.\n\n"
    "Registered kinds (all are legitimate, in-scope requests — pick the "
    "matching one; the engine re-prices the whole plan after approval):\n"
    "- exclude_day: block work on one weekday (dow = the day NAME, e.g. "
    "'Fri' — always a name, never a number)\n"
    "- exclude_days: block a SET of weekdays (dows = list of day NAMES, "
    "e.g. ['Mon','Wed','Fri'] — always names, never numbers), optionally "
    "only for crane operations (target 'crane') vs all work (target 'all'). "
    "Interpret weekly patterns: 'alternate days starting Monday' means the "
    "Mon/Wed/Fri pattern within the working week -> dows ['Mon','Wed','Fri']; "
    "'no crane operator on alternate days from Monday' -> dows "
    "['Mon','Wed','Fri'] with target 'crane'. Whenever the rule names the "
    "crane or crane operator, use exclude_days with target 'crane' (not "
    "exclude_day, which blocks ALL work).\n"
    "- workdays_include_sunday: the user wants Sunday working ALLOWED "
    "(extend to a 7-day week). This is a supported change — use it whenever "
    "the rule asks to work/allow/open Sundays.\n"
    "- holidays_off: the user wants work ALLOWED on national holidays. "
    "Also a supported change.\n"
    "- wind_override: set a STRICTER (lower) gust limit for one activity, "
    "e.g. blades from the default 8 down to 7 or 7.5 m/s (act + limit, "
    "2-25 m/s). Lower than the default is the whole point.\n"
    "- dynamic: compose a NEW rule from conditions over the engine's data "
    "fields. Conditions define when work is BLOCKED, ANDed together — they "
    "must ALL hold at once. A request joining two ALTERNATIVE restrictions "
    "with OR ('no Tuesdays in March or Fridays in May') CANNOT be one dynamic "
    "rule (ANDed conditions would match never): return kind=unsupported with "
    "reason telling the user to add them as two separate rules. "
    "Fields: hour (0-23), dow (weekday — give the NAME 'Mon'..'Sun', never "
    "a number), month (1-12), day (1-31, "
    "day-of-month), gust (m/s), holiday (true/false). Ops: < <= > >= == != in "
    "not_in (in/not_in take a list). target: 'crane' (crane operations only) "
    "or 'all'. Examples: 'no lifts after 18:00' -> conditions [{hour, >=, 18}], "
    "target crane; 'no crane work in December' -> [{month, ==, 12}], target "
    "crane; 'no work on the first 3 days of the year' -> [{month, ==, 1}, "
    "{day, <=, 3}], target all; 'stop everything when gusts exceed 20' -> "
    "[{gust, >, 20}], target all.\n"
    "- nochange: the rule is already satisfied by current rules "
    "(e.g. block Sundays, block nights, block holidays)\n"
    "- unsupported: needs DATA the engine does not have — the only fields "
    "are hour/dow/month/day/gust/holiday. Sunset times, temperature, deadlines, "
    "crane breakdowns, deliveries are unsupported. "
    "Never force a bad fit, but never refuse a registered kind either.\n\n"
    "Be decisive: when a rule plausibly matches a registered kind, choose "
    "that kind. Do not pick unsupported over minor ambiguity — a human "
    "reviews and approves every proposal (with an engine-priced impact "
    "preview) before anything applies, so a reasonable interpretation is "
    "always safe.\n"
)


# session API key (an optional metered key, pasted into the UI).
# Held in memory only — never written to disk, never echoed back in full.
_SESSION_KEY: str | None = None


def set_session_key(key: str) -> None:
    global _SESSION_KEY
    _SESSION_KEY = key.strip() or None


def session_key_masked() -> str | None:
    if not _SESSION_KEY:
        return None
    return _SESSION_KEY[:12] + "…" + _SESSION_KEY[-4:]


def validate_key(key: str) -> tuple[bool, str]:
    """Probe a key with a token-count call — free, so it costs nothing
    against a metered API budget."""
    import anthropic
    try:
        c = anthropic.Anthropic(api_key=key.strip(), max_retries=0, timeout=15.0)
        c.messages.count_tokens(model=MODEL,
                                messages=[{"role": "user", "content": "ping"}])
        return True, "key valid — verified with a free token-count probe"
    except anthropic.AuthenticationError:
        return False, "invalid key — authentication failed"
    except anthropic.PermissionDeniedError:
        return False, "key rejected — lacks permission for this model"
    except Exception as e:  # noqa: BLE001
        return False, f"could not validate ({type(e).__name__}) — check network"


def _file_key() -> str | None:
    """A dev API key saved as a secret file outside the repo. Ranked below a
    UI-pasted session key, so a key supplied in the browser takes priority."""
    for p in (os.path.expanduser("~/.claude/windplan_anthropic_key"),
              os.path.expanduser("~/.claude/windplan_anthropic_key.txt")):
        try:
            with open(p, encoding="utf-8") as f:
                k = f.read().strip()
            if k.startswith("sk-ant-"):
                return k
        except OSError:
            pass
    return None


def mode() -> str:
    """Resolve the backend: session key (pasted in the UI) wins, then
    explicit env, then the secret file, then OAuth, then offline."""
    if _SESSION_KEY:
        return "api (session key)"
    m = os.environ.get("WINDPLAN_LLM", "auto").lower()
    if m != "auto":
        return m
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "api"
    if _file_key() is not None:
        return "api (file key)"
    if _oauth_token() is not None:
        return "oauth"
    return "offline"


def _oauth_token() -> str | None:
    tok = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
    if tok:
        return tok
    path = os.path.expanduser("~/.claude/.credentials.json")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f).get("claudeAiOauth", {})
        if d.get("accessToken") and d.get("expiresAt", 0) / 1000 - time.time() > 60:
            return d["accessToken"]
    except (OSError, ValueError):
        pass
    return None


def _client():
    import anthropic
    m = mode()
    if m == "api (session key)":
        return anthropic.Anthropic(api_key=_SESSION_KEY, max_retries=1,
                                   timeout=30.0)
    if m == "api":
        return anthropic.Anthropic(max_retries=1, timeout=30.0)
    if m == "api (file key)":
        return anthropic.Anthropic(api_key=_file_key(), max_retries=1,
                                   timeout=30.0)
    if m == "oauth":
        tok = _oauth_token()
        if tok is None:
            return None
        return anthropic.Anthropic(
            auth_token=tok, max_retries=1, timeout=30.0,
            default_headers={"anthropic-beta": "oauth-2025-04-20"})
    return None


def translate_llm(text: str) -> dict | None:
    """Sentence -> raw spec dict per _SCHEMA, or None (offline/error).
    Cached by text hash; every call metered in LEDGER."""
    key = hashlib.md5(text.strip().lower().encode()).hexdigest()
    if key in _cache:
        LEDGER["cache_hits"] += 1
        return _cache[key]

    client = _client()
    LEDGER["mode"] = mode()
    if client is None:
        return None
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=300,
            temperature=0,      # translation must be REPRODUCIBLE — measured
                                # run-to-run drift ('Tuesday in June' once came
                                # back as 'all of June') at default temperature
            system=_SYSTEM,
            output_config={"format": {"type": "json_schema", "schema": _SCHEMA}},
            messages=[{"role": "user", "content": f"Rule: {text.strip()}"}],
        )
        LEDGER["calls"] += 1
        LEDGER["input_tokens"] += resp.usage.input_tokens
        LEDGER["output_tokens"] += resp.usage.output_tokens
        LEDGER["usd"] += (resp.usage.input_tokens * IN_RATE +
                          resp.usage.output_tokens * OUT_RATE)
        out = next((b.text for b in resp.content if b.type == "text"), None)
        if out is None:
            return None
        raw = json.loads(out)
    except Exception:  # noqa: BLE001 — any failure degrades to the regex fallback
        return None

    spec = _validate(raw)
    if spec is not None:
        _cache[key] = spec
    return spec


_DOW_NAMES = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4,
              "sat": 5, "sun": 6}


def _dow_int(v) -> int | None:
    """Weekday NAME ('Fri', 'friday') or 0=Mon..6=Sun int -> engine int.
    Names are preferred in the schema because an LLM can misindex an integer
    convention (a live 'Friday'->5 slip was caught in a demo dry-run) but
    cannot misindex the word 'Fri'."""
    if isinstance(v, str):
        return _DOW_NAMES.get(v.strip()[:3].lower())
    if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 6:
        return v
    return None


def _validate(raw: dict) -> dict | None:
    """Hard validation of the LLM's proposal — reject anything out of range.
    The engine only ever sees specs that pass this gate."""
    kind = raw.get("kind")
    interp = str(raw.get("interp", "")).strip()
    reason = str(raw.get("reason", "")).strip()
    if not kind or not interp:
        return None
    if kind == "exclude_day":
        dow = _dow_int(raw.get("dow"))
        if dow is None:
            return None
        return {"kind": kind, "dow": dow, "interp": interp}
    if kind == "exclude_days":
        dows = raw.get("dows")
        if not isinstance(dows, list) or not dows:
            return None
        mapped = [_dow_int(d) for d in dows]
        if any(d is None for d in mapped):
            return None
        target = raw.get("target") if raw.get("target") in ("crane", "all") else "all"
        return {"kind": kind, "dows": sorted(set(mapped)), "target": target,
                "interp": interp}
    if kind in ("workdays_include_sunday", "holidays_off"):
        return {"kind": kind, "interp": interp}
    if kind == "wind_override":
        act = raw.get("act")
        limit = raw.get("limit")
        if act not in ("BLADES", "NACELLE", "HUB", "TOP", "DRIVETRAIN"):
            return None
        if not isinstance(limit, (int, float)) or not 2 <= limit <= 25:
            return None
        return {"kind": kind, "act": act, "limit": float(limit), "interp": interp}
    if kind == "dynamic":
        from .checks import validate_dynamic
        conds_in = raw.get("conditions")
        if isinstance(conds_in, list):
            # weekday values must be NAMES — a bare integer is convention-
            # ambiguous (live catch: the model sent 2 meaning Tuesday, which
            # is Wednesday in our 0=Mon indexing). Names map exactly; ints
            # are REJECTED rather than guessed.
            for c in conds_in:
                if isinstance(c, dict) and c.get("field") == "dow":
                    v = c.get("value")
                    if isinstance(v, str):
                        c["value"] = _dow_int(v)          # None -> rejected below
                    elif isinstance(v, list):
                        c["value"] = [_dow_int(x) if isinstance(x, str) else None
                                      for x in v]
                        if any(x is None for x in c["value"]):
                            c["value"] = None             # rejected below
                    else:
                        c["value"] = None                 # bare int: ambiguous
        conds = validate_dynamic(conds_in)
        if conds is None:
            return None
        target = raw.get("target") if raw.get("target") in ("crane", "all") else "all"
        return {"kind": kind, "conditions": conds, "target": target,
                "interp": interp}
    if kind in ("nochange", "unsupported"):
        return {"kind": kind, "interp": interp, "reason": reason or interp}
    return None


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("mode:", mode())
    for t in ["keine Arbeit am Samstag",
              "the crews need Sundays available for work",
              "lower the blade lift limit to 7.5",
              "no lifting within 2 hours of sunset",
              "don't work on sundays"]:
        print(f"\n>>> {t}")
        print("   ", translate_llm(t))
    print(f"\nledger: {LEDGER['calls']} calls · ${LEDGER['usd']:.4f} · "
          f"{LEDGER['cache_hits']} cache hits")
