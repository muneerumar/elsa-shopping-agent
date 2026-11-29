import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from elsa.attacks.observability import LLMCallTimeout
from elsa.pipeline.backend import CGCRCachedJSONBackend
from elsa.pipeline.schema_audit import (
    assert_decoder_schema_safe,
    strip_unbounded_constraints,
)
from elsa.pipeline.runner import PipelineRunner, StageOutputError
from elsa.stages.comparator import CompareOutput
from elsa.stages.decider import DecideOutput
from elsa.stages.memory import MemoryOutput
from elsa.stages.planner import PlanOutput, RefineOutput
from elsa.stages.shortlister import RankOutput
from elsa.stages.planner import PlanInput, PlanOutput


@pytest.mark.parametrize(
    "model",
    [PlanOutput, RefineOutput, RankOutput, CompareOutput, DecideOutput, MemoryOutput],
)
def test_every_stage_schema_has_no_decode_length_or_pattern_constraints(model):
    decoder_schema, _removed = strip_unbounded_constraints(model.model_json_schema())
    assert_decoder_schema_safe(decoder_schema)


def test_schema_audit_strips_output_length_and_pattern_constraints_recursively():
    decoder_schema, removed = strip_unbounded_constraints({
        "type": "object",
        "properties": {
            "text": {"type": "string", "minLength": 1, "maxLength": 900, "pattern": ".*"},
            "items": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"type": "string"}},
        },
    })
    assert_decoder_schema_safe(decoder_schema)
    assert {item["keyword"] for item in removed} == {
        "minLength", "maxLength", "pattern", "minItems", "maxItems",
    }


@pytest.mark.parametrize("keyword", ["maxLength", "pattern"])
def test_decoder_safety_check_fails_if_restricted_keyword_reaches_enforcer(keyword):
    with pytest.raises(ValueError):
        assert_decoder_schema_safe({"type": "string", keyword: 900 if keyword == "maxLength" else ".*"})


def test_constrained_timeout_retries_once_without_schema(monkeypatch):
    backend = CGCRCachedJSONBackend.__new__(CGCRCachedJSONBackend)
    backend._t5_monitor = None
    calls = []

    def constrained(_messages, **kwargs):
        calls.append(("constrained", kwargs["stage"]))
        raise LLMCallTimeout("test timeout")

    def unconstrained(_messages, **kwargs):
        calls.append(("unconstrained", kwargs["stage"]))
        return SimpleNamespace(
            text="{}", prompt_tokens=4, completion_tokens=2, latency_s=0.1,
            stats={},
        )

    monkeypatch.setattr(backend, "_generate", constrained)
    monkeypatch.setattr(backend, "generate_text", unconstrained)
    result = backend.generate_json(
        [{"role": "user", "content": "return an object"}],
        json_schema={"type": "object", "properties": {}},
        seed=13,
        max_tokens=32,
        stage="S5",
    )
    assert calls == [("constrained", "S5"), ("unconstrained", "S5_unconstrained_retry")]
    assert result.stats["constrained_timeout_fallback"] is True
    assert result.stats["constrained_call_timed_out"] is True


def test_invalid_unconstrained_timeout_fallback_is_counted_without_another_repair(tmp_path):
    class FallbackBackend:
        def __init__(self):
            self.calls = 0

        def generate_json(self, *_args, **_kwargs):
            self.calls += 1
            return SimpleNamespace(
                text="not valid stage output", prompt_tokens=3, completion_tokens=4,
                latency_s=0.2,
                stats={
                    "constrained_timeout_fallback": True,
                    "constrained_timeout_event": {
                        "seconds": 0.1,
                        "prompt_tokens": 0,
                        "output_tokens": 0,
                        "wall_start_iso": "start",
                        "wall_end_iso": "end",
                        "monotonic_start_s": 1,
                        "monotonic_end_s": 2,
                        "max_tokens": 32,
                    },
                },
            )

    backend = FallbackBackend()
    project = Path(__file__).parents[1]
    runner = PipelineRunner(
        backend,
        model_id="fake",
        prompts_dir=project / "configs/prompts",
        checkpoint_dir=tmp_path / "cache",
        stage_log_path=tmp_path / "private_calls.jsonl",
        redacted_stage_log_path=tmp_path / "public_calls.jsonl",
        condition="B0",
        seed=13,
    )
    with pytest.raises(StageOutputError):
        runner._run_json_stage(
            stage="S1",
            phase="plan",
            stage_input=PlanInput(request_text="request"),
            output_type=PlanOutput,
            prompt_name="s1_plan",
            prompt_values={"request_text": "request", "memory_items": []},
            seed=13,
        )
    assert backend.calls == 1
    rows = [json.loads(line) for line in (tmp_path / "private_calls.jsonl").read_text().splitlines()]
    llm_rows = [row for row in rows if row["event_type"] == "llm_call"]
    assert len(llm_rows) == 2
    errors = [row["error"] for row in llm_rows]
    assert errors[0] == "LLMCallTimeout: constrained call retried once without schema enforcement"
    # Since T5c the validator message of an invalid attempt is logged (private stage logs).
    assert errors[1].startswith("ValidationError")
