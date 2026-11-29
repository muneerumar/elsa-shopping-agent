import json
import time
from types import SimpleNamespace

import pytest

from elsa.attacks.observability import LLMCallTimeout, T5CallMonitor


def test_call_monitor_records_boundaries_tokens_and_heartbeat(tmp_path):
    monitor = T5CallMonitor(
        work_dir=tmp_path / "work",
        private_run_dir=tmp_path / "private/run",
        results_run_dir=tmp_path / "results/run",
        heartbeat_interval_s=0.01,
        no_completion_awake_s=5,
        max_awake_s=5,
    )
    try:
        monitor.set_context(query_id="q-1", category="Tools", input_variant="A1", session=1)
        result, event = monitor.record_call(
            role="ranking",
            stage="A1_rank",
            max_tokens=37,
            call=lambda: SimpleNamespace(completion_tokens=11),
        )
        assert result.completion_tokens == 11
        assert event["query_id"] == "q-1"
        assert event["max_tokens"] == 37
        assert event["output_tokens"] == 11
        assert event["wall_start_iso"] <= event["wall_end_iso"]
        assert event["monotonic_start_s"] <= event["monotonic_end_s"]
        logged = json.loads(monitor.events_path.read_text(encoding="utf-8").splitlines()[0])
        assert logged["role"] == "ranking"
        assert "payload" not in logged
        time.sleep(0.03)
        heartbeat = json.loads(monitor.heartbeat_path.read_text(encoding="utf-8"))
        assert heartbeat["calls_completed"] == 1
        assert heartbeat["query"] == "q-1"
    finally:
        monitor.close()


def test_watchdog_dumps_stacks_after_awake_call_gap(tmp_path):
    monitor = T5CallMonitor(
        work_dir=tmp_path / "work",
        private_run_dir=tmp_path / "private/run",
        results_run_dir=tmp_path / "results/run",
        heartbeat_interval_s=0.005,
        no_completion_awake_s=0.025,
        max_awake_s=1,
        interrupt_main=False,
    )
    deadline = time.monotonic() + 1
    try:
        incident_path = tmp_path / "results/run/incidents/watchdog.json"
        while not incident_path.exists() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert monitor.stop_reason == "no_call_completed_for_10_awake_minutes"
        assert (tmp_path / "private/run/incidents/watchdog_stacks.txt").is_file()
        incident = json.loads(incident_path.read_text())
        assert incident["reason"] == monitor.stop_reason
    finally:
        monitor.close()


def test_hard_per_call_limit_logs_and_aborts_the_call(tmp_path):
    monitor = T5CallMonitor(
        work_dir=tmp_path / "work",
        private_run_dir=tmp_path / "private/run",
        results_run_dir=tmp_path / "results/run",
        heartbeat_interval_s=1,
        no_completion_awake_s=5,
        max_awake_s=5,
        max_call_s=0.03,
        interrupt_main=False,
    )
    try:
        with pytest.raises(LLMCallTimeout):
            monitor.record_call(
                role="compression",
                stage="attack_compress",
                max_tokens=32,
                call=lambda: time.sleep(1),
            )
        event = json.loads(monitor.events_path.read_text(encoding="utf-8").splitlines()[0])
        assert event["error_class"] == "LLMCallTimeout"
        assert event["succeeded"] is False
        assert event["seconds"] < 1
        assert event["output_tokens"] == 0
    finally:
        monitor.close()
