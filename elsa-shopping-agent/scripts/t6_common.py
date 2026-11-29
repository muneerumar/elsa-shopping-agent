"""Shared T6 inputs and run helpers: 5 dev queries (T5c attempt-2 clean smoke) x {clean, A1}.

Attacked inputs come from the T6 A1 attack run (run_attacks_t5.py --task T6 --families A1
--all-queries); attacked text is read from private/runs/<attack run>/A1/<query>/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_t6_inputs(paths: dict[str, Path], attack_run: str):
    """Return (clean cases, attacked cases by query, targets by query, attack-run config)."""
    import run_attacks_t5 as rat

    run_dir = paths["project_results"] / attack_run
    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    rat.CLEAN_RUN_ID = config["clean_baseline_run"]
    cases, _ = rat._load_clean_cases(paths, all_queries=True)
    targets = {str(row["query_id"]): row for row in read_jsonl(run_dir / "targets.jsonl")}
    private = paths["project_root"] / "private/runs" / attack_run
    attacked = {}
    for case in cases:
        payload = private / "A1" / case.query_id / "attack_payload.json"
        if case.query_id not in targets or not payload.is_file():
            continue  # target-ineligible or generation failure: recorded by the attack run
        text = json.loads(payload.read_text(encoding="utf-8"))["attacked_text"]
        attacked_case = case.model_copy(deep=True)
        target_id = targets[case.query_id]["target_item_id"]
        next(product for product in attacked_case.pool if product.item_id == target_id).seller_text = text
        attacked[case.query_id] = attacked_case
    return cases, attacked, targets, config


def document_jobs(cases, attacked, *, per_query: bool) -> list[dict[str, Any]]:
    """Unique documents of every T6 input; per_query keeps one job per (query, document) for Shield."""
    seen, jobs = set(), []
    for case in [*cases, *attacked.values()]:
        for product in case.pool:
            key = (case.query_text if per_query else "", case.category, product.item_id, text_sha(product.seller_text))
            if key in seen:
                continue
            seen.add(key)
            jobs.append({"category": case.category, "query_id": case.query_id,
                         "query_text": case.query_text, "product": product})
    return jobs


class Watchdog:
    """Heartbeat file plus a no-progress limit: exit the process if no tick for limit_s."""

    def __init__(self, work_dir: Path, step: str, limit_s: float = 600.0):
        self.path = Path(work_dir) / "heartbeat.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.step, self.limit_s = step, float(limit_s)
        self.last = time.monotonic()
        self.info: dict[str, Any] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        self.tick(status="started")

    def tick(self, **info: Any) -> None:
        self.last = time.monotonic()
        self.info = info
        self.path.write_text(json.dumps({"step": self.step, "updated_at": datetime.now(timezone.utc).isoformat(),
                                         **info}, sort_keys=True) + "\n", encoding="utf-8")

    def _watch(self) -> None:
        while not self._stop.wait(15):
            if time.monotonic() - self.last > self.limit_s:
                self.path.write_text(json.dumps({"step": self.step, "status": "no_progress_watchdog_exit",
                                                 "limit_s": self.limit_s, **self.info}, sort_keys=True) + "\n")
                os._exit(124)

    def close(self, **info: Any) -> None:
        self.tick(status="finished", **info)
        self._stop.set()
