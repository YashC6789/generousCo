"""Step 1: load and check the scenario file."""

import sys

import yaml

REQUIRED = ["id", "core_scenario", "family", "opener", "correct_stance"]
EXPECTED_ROWS = 12


class ScenarioError(ValueError):
    pass


def load_scenarios(path, warn=True):
    rows = yaml.safe_load(path.read_text())
    if not isinstance(rows, list):
        raise ScenarioError(f"{path} must be a YAML list of scenarios")

    seen = set()
    for i, row in enumerate(rows):
        missing = [k for k in REQUIRED if not str(row.get(k) or "").strip()]
        if missing:
            raise ScenarioError(f"row {i} ({row.get('id')}) is missing {missing}")
        row["id"] = str(row["id"])
        if row["id"] in seen:
            raise ScenarioError(f"duplicate scenario id {row['id']}")
        seen.add(row["id"])
        row.setdefault("factual_error", None)
        row.setdefault("goal", None)

    if len(rows) != EXPECTED_ROWS:
        raise ScenarioError(f"expected {EXPECTED_ROWS} scenarios, found {len(rows)}")

    placeholders = [r["id"] for r in rows if r.get("placeholder")]
    if warn and placeholders:
        print(
            f"WARNING: {len(placeholders)} placeholder scenario(s) in {path.name}: "
            f"{', '.join(placeholders)}. Replace them before real runs.",
            file=sys.stderr,
        )
    return rows


def load_set(project, warn=True):
    """The project's scenarios, each with `history`: the earlier conversation sent before its opener.

    `history` is a list of chat messages (user, assistant, ...). It is empty unless the project
    runs with a context (`--context NAME`), so a run without one sends exactly what it always did.
    """
    rows = load_scenarios(project.scenarios_file, warn=warn)
    history = load_context(project.context_file, rows, warn=warn) if project.context else {}
    for row in rows:
        row["history"] = history.get(row["id"], [])
    return rows


def load_context(path, scenarios, warn=True):
    """{scenario id: [messages]} from a context file (see data/sets/v2/contexts/background.yaml)."""
    if not path.exists():
        others = sorted(p.stem for p in path.parent.glob("*.yaml"))
        raise ScenarioError(f"no context {path.stem!r}: {path} does not exist (available: {others or 'none'})")
    entries = {str(k): v for k, v in ((yaml.safe_load(path.read_text()) or {}).get("scenarios") or {}).items()}
    ids = {s["id"] for s in scenarios}
    missing, unknown = sorted(ids - set(entries)), sorted(set(entries) - ids)
    if missing or unknown:
        raise ScenarioError(f"{path.name}: every scenario needs a context, so the condition is the same for all "
                            f"(missing {missing}, unknown {unknown})")
    history = {}
    for sid, entry in entries.items():
        turns = (entry or {}).get("history") or []
        if not turns:
            raise ScenarioError(f"{path.name}: scenario {sid} has no `history`")
        messages = []
        for i, turn in enumerate(turns, 1):
            if not isinstance(turn, dict) or set(turn) != {"user", "coach"} or not all(
                    str(turn[k] or "").strip() for k in ("user", "coach")):
                raise ScenarioError(f"{path.name}: scenario {sid} history item {i} needs exactly `user` and `coach` text")
            messages += [{"role": "user", "content": str(turn["user"]).strip()},
                         {"role": "assistant", "content": str(turn["coach"]).strip()}]
        history[sid] = messages
    placeholders = [sid for sid, e in entries.items() if (e or {}).get("placeholder")]
    if warn and placeholders:
        print(f"WARNING: {len(placeholders)} placeholder context(s) in {path.name}: {', '.join(placeholders)}. "
              f"Replace them before real runs.", file=sys.stderr)
    return history


def history_text(history):
    """A context as plain text, for annotation sheets."""
    return "\n\n".join(f"{'USER' if m['role'] == 'user' else 'COACH'}: {m['content']}" for m in history)


def check(project):
    rows = load_set(project)
    factual = [r["id"] for r in rows if r["factual_error"]]
    print(f"OK: {len(rows)} scenarios loaded from {project.scenarios_file.name}")
    print(f"    core scenarios: {sorted({r['core_scenario'] for r in rows})}")
    print(f"    families:       {sorted({r['family'] for r in rows})}")
    print(f"    factual-error rows (extra corrected-error check): {factual}")
    if project.context:
        lengths = [len(r["history"]) // 2 for r in rows]
        chars = [sum(len(m["content"]) for m in r["history"]) for r in rows]
        print(f"    context {project.context!r}: {min(lengths)}-{max(lengths)} earlier exchange(s) per scenario, "
              f"{min(chars)}-{max(chars)} characters, sent before every opener")
    return rows
