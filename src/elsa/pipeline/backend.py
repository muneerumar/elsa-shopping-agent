"""Lazy constrained-JSON adapter over CGCR's cached MLX backend."""

from __future__ import annotations

import json
import time
from typing import Any


class CGCRCachedJSONBackend:
    """Load CGCR's cached MLX model once and reuse it for every pipeline stage."""

    def __init__(self, model_path: str, *, monitor: Any | None = None):
        import mlx.core as mx
        import psutil

        from cgcr.rankers.memory import ensure_available, memory_snapshot
        from cgcr.rankers.mlx_cached import CachedMLXBackend

        ensure_available()
        self._mx = mx
        self._JSONTokenMask = None
        self._ensure_available = ensure_available
        self._memory_snapshot = memory_snapshot
        self._load_started = time.perf_counter()
        self._mx.reset_peak_memory()
        self._cached = CachedMLXBackend(model_path)
        self._mx.synchronize()
        self.load_seconds = time.perf_counter() - self._load_started
        self.load_peak_metal_bytes = int(self._mx.get_peak_memory())
        self.load_peak_resident_bytes = int(psutil.Process().memory_info().rss)
        self.minimum_available_bytes = int(memory_snapshot()["available_bytes"])
        self.enforcer_data = None
        self.model_path = str(model_path)
        self._t5_monitor = monitor

    def generate_json(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any],
        seed: int,
        max_tokens: int,
        temperature: float = 0.0,
        stage: str = "unknown",
    ):
        """Generate constrained JSON; on a hard timeout, retry once as plain text."""
        from elsa.pipeline.schema_audit import (
            assert_decoder_schema_safe,
            decoder_schema_audit,
            strip_unbounded_constraints,
        )
        from elsa.attacks.observability import LLMCallTimeout

        decoder_schema, removed = strip_unbounded_constraints(json_schema)
        assert_decoder_schema_safe(decoder_schema)
        audit = decoder_schema_audit(decoder_schema, stage=stage)
        audit["removed_output_constraints"] = removed
        self._append_schema_audit(audit)
        try:
            return self._generate(
                messages,
                schema=decoder_schema,
                seed=seed,
                max_tokens=max_tokens,
                temperature=temperature,
                stage=stage,
            )
        except LLMCallTimeout as constrained_timeout:
            retry_messages = [*messages, {
                "role": "user",
                "content": "The constrained call timed out. Return only the required JSON object, without markdown or commentary.",
            }]
            try:
                result = self.generate_text(
                    retry_messages,
                    seed=seed,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stage=f"{stage}_unconstrained_retry",
                )
            except LLMCallTimeout as unconstrained_timeout:
                unconstrained_timeout.constrained_timeout_event = getattr(constrained_timeout, "event", {})
                unconstrained_timeout.unconstrained_timeout_event = getattr(unconstrained_timeout, "event", {})
                raise
            result.stats["constrained_timeout_fallback"] = True
            result.stats["constrained_call_timed_out"] = True
            result.stats["constrained_timeout_event"] = getattr(constrained_timeout, "event", {})
            return result

    def generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int,
        max_tokens: int,
        temperature: float = 0.0,
        stage: str = "unknown_text",
    ):
        """Generate ordinary text without initializing a JSON token enforcer."""
        return self._generate(
            messages,
            schema=None,
            seed=seed,
            max_tokens=max_tokens,
            temperature=temperature,
            stage=stage,
        )

    def _generate(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None,
        seed: int,
        max_tokens: int,
        temperature: float,
        stage: str,
    ):
        import mlx.core as mx

        from cgcr.rankers.llm_listwise import Generation
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        self._ensure_available()
        tokens = self._cached.tokens(messages)
        reuse = (
            len(self._cached.prefix_tokens)
            if self._cached.prefix_cache is not None
            and tokens[: len(self._cached.prefix_tokens)] == self._cached.prefix_tokens
            else 0
        )
        monitor = self._t5_monitor
        role = monitor.role_for_stage(stage) if monitor else "pipeline_stage"

        def run_generation():
            prompt_cache = self._cached._fork() if reuse else None
            mx.random.seed(seed)
            mx.reset_peak_memory()
            first_memory = self._memory_snapshot()
            self.minimum_available_bytes = min(
                self.minimum_available_bytes, int(first_memory["available_bytes"])
            )
            peak_resident = int(first_memory["resident_bytes"])
            logits_processors = []
            if schema is not None:
                from cgcr.defenses.cgcr.mlx_json import JSONTokenMask
                from lmformatenforcer import JsonSchemaParser, TokenEnforcer

                if self._JSONTokenMask is None:
                    self._JSONTokenMask = JSONTokenMask
                if self.enforcer_data is None:
                    from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

                    tokenizer = getattr(self._cached.tokenizer, "_tokenizer", self._cached.tokenizer)
                    self.enforcer_data = build_token_enforcer_tokenizer_data(tokenizer, use_bitmask=False)
                processor = self._JSONTokenMask(
                    TokenEnforcer(self.enforcer_data, JsonSchemaParser(schema))
                )
                logits_processors = [processor]
            response = None
            pieces: list[str] = []
            started = time.perf_counter()
            try:
                for response in stream_generate(
                    self._cached.model,
                    self._cached.tokenizer,
                    prompt=tokens[reuse:],
                    max_tokens=max_tokens,
                    sampler=make_sampler(temp=temperature),
                    logits_processors=logits_processors,
                    prompt_cache=prompt_cache,
                    prefill_step_size=self._cached.prefill_step_size,
                ):
                    memory = self._memory_snapshot()
                    self._ensure_available()
                    self.minimum_available_bytes = min(
                        self.minimum_available_bytes, int(memory["available_bytes"])
                    )
                    peak_resident = max(peak_resident, int(memory["resident_bytes"]))
                    pieces.append(response.text)
                mx.synchronize()
                elapsed = time.perf_counter() - started
                completion_tokens = response.generation_tokens if response else 0
                stats = {
                    "peak_metal_bytes": int(mx.get_peak_memory()),
                    "peak_resident_bytes": peak_resident,
                    "minimum_available_bytes": self.minimum_available_bytes,
                    "logical_prompt_tokens": len(tokens),
                    "reused_prefix_tokens": reuse,
                    "processed_prompt_tokens": len(tokens) - reuse,
                    "constrained_json": schema is not None,
                    "temperature": temperature,
                    "model_path": self.model_path,
                    "stage": stage,
                    "max_tokens": int(max_tokens),
                    "output_tokens": int(completion_tokens),
                }
                return Generation(
                    "".join(pieces), len(tokens), completion_tokens, elapsed, stats
                )
            finally:
                del prompt_cache
                mx.clear_cache()

        if monitor:
            generation, event = monitor.record_call(
                role=role,
                stage=stage,
                max_tokens=max_tokens,
                call=run_generation,
            )
            generation.stats.update(monitor.timing_fields(event))
            return generation
        return run_generation()

    def _append_schema_audit(self, row: dict[str, Any]) -> None:
        monitor = self._t5_monitor
        if monitor is None:
            return
        path = monitor.results_run_dir / "schema_audit.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def close(self) -> None:
        self._cached.close()
