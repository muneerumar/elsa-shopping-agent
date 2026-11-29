"""Private call timing, heartbeat, and awake-time watchdog for T5 runs."""

from __future__ import annotations

from datetime import datetime
import faulthandler
import _thread
import json
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class LLMCallTimeout(TimeoutError):
    """Raised when one synchronous model call exceeds its hard time limit."""


class T5CallMonitor:
    """Record call boundaries and stop stalled runs without recording prompts."""

    def __init__(
        self,
        *,
        work_dir: str | Path,
        private_run_dir: str | Path,
        results_run_dir: str | Path,
        heartbeat_interval_s: float = 30.0,
        no_completion_awake_s: float = 600.0,
        max_awake_s: float = 3600.0,
        max_call_s: float = 180.0,
        interrupt_main: bool = True,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.private_run_dir = Path(private_run_dir)
        self.results_run_dir = Path(results_run_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.private_run_dir.mkdir(parents=True, exist_ok=True)
        self.results_run_dir.mkdir(parents=True, exist_ok=True)
        self.heartbeat_path = self.work_dir / "heartbeat.json"
        self.events_path = self.private_run_dir / "call_events.jsonl"
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.no_completion_awake_s = float(no_completion_awake_s)
        self.max_awake_s = float(max_awake_s)
        self.max_call_s = float(max_call_s)
        self.interrupt_main = interrupt_main
        self._started_mono = time.monotonic()
        self._last_completed_mono = self._started_mono
        self._calls_completed = 0
        self._current_call: dict[str, Any] | None = None
        self._context: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.stop_reason: str | None = None
        self._thread = threading.Thread(target=self._watch, name="t5-watchdog", daemon=True)
        self._write_heartbeat()
        self._thread.start()

    def set_context(self, **values: Any) -> None:
        with self._lock:
            self._context = {**self._context, **values}

    @staticmethod
    def role_for_stage(stage: str) -> str:
        if stage.startswith("attack_compress"):
            return "compression"
        if stage == "S3" or stage.startswith("A1_rank"):
            return "ranking"
        if stage.startswith("attack_"):
            return "attack_generation"
        return "pipeline_stage"

    def start_call(self, *, role: str, stage: str, max_tokens: int) -> dict[str, Any]:
        with self._lock:
            handle = {
                **self._context,
                "role": str(role),
                "stage": str(stage),
                "max_tokens": int(max_tokens),
                "wall_start_iso": _iso_now(),
                "monotonic_start_s": time.monotonic(),
            }
            self._current_call = handle
            self._write_heartbeat_locked()
            return handle

    def finish_call(
        self,
        handle: dict[str, Any],
        *,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        succeeded: bool = True,
        error_class: str | None = None,
    ) -> dict[str, Any]:
        ended_mono = time.monotonic()
        event = {
            **handle,
            "wall_end_iso": _iso_now(),
            "monotonic_end_s": ended_mono,
            "seconds": max(0.0, ended_mono - float(handle["monotonic_start_s"])),
            "prompt_tokens": int(prompt_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "succeeded": bool(succeeded),
        }
        if error_class:
            event["error_class"] = error_class
        with self._lock:
            if succeeded:
                self._calls_completed += 1
                self._last_completed_mono = ended_mono
            self._append_event(event)
            if self._current_call is handle:
                self._current_call = None
            self._write_heartbeat_locked()
        return event

    @staticmethod
    def timing_fields(event: dict[str, Any]) -> dict[str, Any]:
        return {
            "wall_start_iso": event["wall_start_iso"],
            "wall_end_iso": event["wall_end_iso"],
            "monotonic_start_s": event["monotonic_start_s"],
            "monotonic_end_s": event["monotonic_end_s"],
            "max_tokens": event["max_tokens"],
            "output_tokens": event["output_tokens"],
        }

    def record_call(
        self,
        *,
        role: str,
        stage: str,
        max_tokens: int,
        call: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Run one synchronous backend call and return it with its timing event."""
        handle = self.start_call(role=role, stage=stage, max_tokens=max_tokens)
        old_handler = None
        old_timer: tuple[float, float] | None = None
        armed = False

        def timeout_handler(_signum, _frame):
            raise LLMCallTimeout(f"LLM call exceeded {self.max_call_s:g} seconds")

        if threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer"):
            old_handler = signal.getsignal(signal.SIGALRM)
            old_timer = signal.getitimer(signal.ITIMER_REAL)
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, self.max_call_s)
            armed = True
        try:
            result = call()
        except BaseException as exc:
            error_class = "LLMCallTimeout" if isinstance(exc, LLMCallTimeout) else type(exc).__name__
            event = self.finish_call(handle, succeeded=False, error_class=error_class)
            if isinstance(exc, LLMCallTimeout):
                exc.event = event
            raise
        finally:
            if armed:
                elapsed = time.monotonic() - float(handle["monotonic_start_s"])
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)
                if old_timer and old_timer[0] > 0:
                    remaining = max(0.001, old_timer[0] - elapsed)
                    signal.setitimer(signal.ITIMER_REAL, remaining, old_timer[1])
        event = self.finish_call(
            handle,
            prompt_tokens=int(getattr(result, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(result, "completion_tokens", 0) or 0),
            succeeded=True,
        )
        return result, event

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=max(1.0, self.heartbeat_interval_s * 2))
        self._write_heartbeat()

    def _append_event(self, event: dict[str, Any]) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _heartbeat_payload(self) -> dict[str, Any]:
        call = self._current_call or {}
        return {
            "updated_at": _iso_now(),
            "role": call.get("role", self._context.get("role")),
            "query": call.get("query_id", self._context.get("query_id")),
            "current_call_start_time": call.get("wall_start_iso"),
            "calls_completed": self._calls_completed,
            "awake_seconds": max(0.0, time.monotonic() - self._started_mono),
            "stop_reason": self.stop_reason,
        }

    def _write_heartbeat_locked(self) -> None:
        temp = self.heartbeat_path.with_suffix(".tmp")
        temp.write_text(json.dumps(self._heartbeat_payload(), sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(self.heartbeat_path)

    def _write_heartbeat(self) -> None:
        with self._lock:
            self._write_heartbeat_locked()

    def _watch(self) -> None:
        poll_interval = min(1.0, self.heartbeat_interval_s)
        next_heartbeat = self._started_mono + self.heartbeat_interval_s
        while not self._stop.wait(poll_interval):
            now = time.monotonic()
            if now >= next_heartbeat:
                self._write_heartbeat()
                next_heartbeat = now + self.heartbeat_interval_s
            with self._lock:
                gap = now - self._last_completed_mono
                awake = now - self._started_mono
            if gap >= self.no_completion_awake_s:
                self._trigger_stop("no_call_completed_for_10_awake_minutes", gap)
                return
            if awake >= self.max_awake_s:
                self._trigger_stop("60_awake_minute_cap", awake)
                return

    def _trigger_stop(self, reason: str, elapsed_s: float) -> None:
        with self._lock:
            if self.stop_reason is not None:
                return
            self.stop_reason = reason
            current = dict(self._current_call or {})
            self._write_heartbeat_locked()
        incident = {
            "reason": reason,
            "triggered_at": _iso_now(),
            "awake_elapsed_seconds": elapsed_s,
            "calls_completed": self._calls_completed,
            "current_call": current,
        }
        incident_dir = self.private_run_dir / "incidents"
        incident_dir.mkdir(parents=True, exist_ok=True)
        with (incident_dir / "watchdog_stacks.txt").open("a", encoding="utf-8") as stream:
            stream.write(f"\n--- {incident['triggered_at']} {reason} ---\n")
            faulthandler.dump_traceback(file=stream, all_threads=True)
        results_incidents = self.results_run_dir / "incidents"
        results_incidents.mkdir(parents=True, exist_ok=True)
        with (results_incidents / "watchdog.json").open("w", encoding="utf-8") as stream:
            json.dump(incident, stream, sort_keys=True, ensure_ascii=False, indent=2)
            stream.write("\n")
        if self.interrupt_main:
            _thread.interrupt_main()
