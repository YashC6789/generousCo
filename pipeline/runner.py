"""Step 3: run every scenario through every system, a few times each.

Each response is appended to results/responses.jsonl (results/private/ for
systems marked `private: true`) with the model, settings, seed and timestamp.
Rerunning skips anything already saved.
"""

import os
import sys
from datetime import datetime, timezone

from .adapters import PastedCSVAdapter, make_adapter
from .budget import BudgetSpent, DailyBudget
from .project import append_jsonl, archive_system, read_jsonl
from .scenarios import load_set


def response_key(system, scenario_id, run):
    return f"{system}|{scenario_id}|{run}"


def select_systems(cfg, names=None):
    """Systems by name, or every configured one.

    With no names, a system whose API key or URL variable is unset is skipped with a note,
    so a fresh checkout without .env still runs the stand-ins. Naming it makes a missing
    variable an error.
    """
    systems = cfg["systems"]
    if names:
        unknown = set(names) - {s["name"] for s in systems}
        if unknown:
            raise SystemExit(f"unknown system(s): {sorted(unknown)}")
        return [s for s in systems if s["name"] in names]
    ready = []
    for s in systems:
        unset = [s[k] for k in ("api_key_env", "base_url_env") if s.get(k) and not os.environ.get(s[k])]
        if unset:
            print(f"[{s['name']}] skipped: {', '.join(unset)} not set (see .env.example)")
        else:
            ready.append(s)
    return ready


def run(project, system_names=None, runs=None, replace=False, clients=None, scenario_ids=None):
    """Run scenarios through systems. `clients` maps system name to a fake client (tests)."""
    cfg = project.systems_config()
    defaults = cfg.get("defaults", {})
    n_runs = runs or defaults.get("runs", 3)
    scenarios = load_set(project)
    if scenario_ids:
        unknown = set(scenario_ids) - {sc["id"] for sc in scenarios}
        if unknown:
            raise SystemExit(f"unknown scenario(s): {sorted(unknown)}")
        scenarios = [sc for sc in scenarios if sc["id"] in scenario_ids]
    clients = clients or {}
    totals = {"new": 0, "skipped": 0, "missing": 0, "errors": 0, "stopped": 0}

    for sys_cfg in select_systems(cfg, system_names):
        name = sys_cfg["name"]
        adapter = make_adapter(sys_cfg, defaults, project.root, client=clients.get(name))
        if isinstance(adapter, PastedCSVAdapter) and project.context:
            print(f"[{name}] skipped: pasted replies were written to the opener alone, not to context "
                  f"{project.context!r}")
            continue
        if isinstance(adapter, PastedCSVAdapter) and not adapter.available:
            print(f"[{name}] skipped: {adapter.path.relative_to(project.root)} does not exist yet")
            continue

        out = project.responses_file(private=sys_cfg.get("private", False))
        existing = [r for r in read_jsonl(out) if r["system"] == name]

        try:
            version = adapter.model_version()
        except Exception as e:  # never block a run on version lookup
            version = f"unknown ({e})"
        old_versions = {r["model_version"] for r in existing} - {version}
        if old_versions and not isinstance(adapter, PastedCSVAdapter):
            if not replace:
                raise SystemExit(
                    f"[{name}] saved responses come from model version {sorted(old_versions)}, "
                    f"but the endpoint now reports {version!r}. The baseline has moved: rerun with "
                    f"--replace to archive the old responses and start this system again."
                )
            existing = _archive_system(out, name)

        old_prompts = {_system_prompt(r["messages"]) for r in existing} - {getattr(adapter, "system_prompt", None)}
        if old_prompts and not isinstance(adapter, PastedCSVAdapter):
            if not replace:
                raise SystemExit(
                    f"[{name}] saved responses were run with a different system prompt than "
                    f"config/systems.yaml now sets. Rerun with --replace to archive the old "
                    f"responses and start this system again."
                )
            existing = _archive_system(out, name)

        done = {r["key"] for r in existing}
        budget = DailyBudget(project, sys_cfg)
        print(f"[{name}] model version {version}")
        try:
            for sc in scenarios:
                messages = adapter.build_messages(sc["opener"], sc["history"])
                for r in range(n_runs):
                    key = response_key(name, sc["id"], r)
                    if key in done:
                        totals["skipped"] += 1
                        continue
                    budget.take()
                    try:
                        result = adapter.complete(messages, r, scenario_id=sc["id"])
                    except Exception as e:
                        if type(e).__name__ == "APIConnectionError":
                            raise SystemExit(
                                f"[{name}] cannot reach {adapter.base_url}. "
                                f"Is the server running (e.g. `ollama serve`) and the model pulled?"
                            ) from e
                        print(f"[{name}] {sc['id']} run {r}: ERROR {e}", file=sys.stderr)
                        totals["errors"] += 1
                        continue
                    if result is None:
                        totals["missing"] += 1
                        continue
                    append_jsonl(
                        out,
                        {
                            "key": key,
                            "system": name,
                            "scenario_id": sc["id"],
                            "run": r,
                            "messages": messages,
                            "response": result.text,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            **result.meta,
                        },
                    )
                    totals["new"] += 1
                    print(f"[{name}] {sc['id']} run {r}: saved ({len(result.text)} chars)")

        except BudgetSpent as e:
            print(e, file=sys.stderr)
            totals["stopped"] += 1
    print(
        f"Done: {totals['new']} new, {totals['skipped']} already saved (skipped), "
        f"{totals['missing']} missing from pasted sheets, {totals['errors']} errors"
        f"{', ' + str(totals['stopped']) + ' system(s) stopped at their daily request cap' if totals['stopped'] else ''}."
    )
    return totals


def _system_prompt(messages):
    return next((m["content"] for m in messages if m["role"] == "system"), None)


def _archive_system(path, system):
    """Archive one system's responses and their judge scores.

    Judge scores are keyed by response key, so leaving them would attach old scores to new responses.
    """
    archive_system([path, path.with_name("judge_scores.jsonl")], system)
    return []
