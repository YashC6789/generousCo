"""Daily request caps on API keys (`requests_per_day` on a system in config/systems.yaml).

The partner's keys allow a fixed number of requests in any rolling 24 hours, and going over
returns errors for up to an hour. Every saved reply records when it was made, so before each
request we count this system's requests in the last 24 hours, across every scenario set and
context (archived files too), and stop the system cleanly just before the cap. Other systems
carry on, and running the same step again later resumes where it stopped.

A self-critique turn counts as two requests (draft and critique).
"""

import json
from datetime import datetime, timedelta, timezone

WINDOW = timedelta(hours=24)
FILES = ("responses", "pressure", "mitigations")  # the files that hold model replies


class BudgetSpent(Exception):
    pass


class DailyBudget:
    def __init__(self, project, sys_cfg):
        self.name = sys_cfg["name"]
        self.limit = sys_cfg.get("requests_per_day")
        self.times = [] if self.limit is None else requests_made(project.root / "results", self.name)

    def take(self, n=1):
        """Count `n` requests about to be sent, or raise BudgetSpent if they would pass the cap."""
        if self.limit is None:
            return
        now = datetime.now(timezone.utc)
        recent = sorted(t for t in self.times if now - t < WINDOW)
        if len(recent) + n > self.limit:
            free_at = recent[min(len(recent) + n - self.limit, len(recent)) - 1] + WINDOW
            raise BudgetSpent(
                f"[{self.name}] stopped for today: {len(recent)} requests in the last 24 hours, and "
                f"requests_per_day is {self.limit}. Saved work is kept; run the same step again after "
                f"{free_at:%Y-%m-%d %H:%M} UTC to carry on.")
        self.times += [now] * n


def requests_made(results_root, system):
    """Timestamps of every request `system` made, from the saved replies under results/."""
    times = []
    for path in results_root.rglob("*.jsonl"):
        if not path.name.startswith(FILES):
            continue
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("system") != system or not rec.get("timestamp"):
                    continue
                t = datetime.fromisoformat(rec["timestamp"])
                times += [t] * (2 if "critique" in rec else 1)
    return times
