"""Traceable S1–S6 orchestration with Pydantic I/O and path-blocking hooks."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable, TypeVar

from pydantic import BaseModel
import yaml

from elsa.attacks.observability import LLMCallTimeout
from elsa.data.constraints import HardConstraint, parse_price
from elsa.pipeline.provenance import Provenance, ProvenanceLabel, check_taint_guard
from elsa.pipeline.schema_clip import clip_json_to_schema
from elsa.defenses.conditions import load_condition
from elsa.defenses.views import DefenseResources, ProductViews
from elsa.defenses.elsa.cite_or_drop import CitedCompareOutput, cite_or_drop
from elsa.defenses.elsa.licensed_state import claim_table_lines
from elsa.defenses.elsa.origin_memory import OriginMemoryOutput, filter_memory
from elsa.stages.common import (
    DecisionCatalogRow,
    Product,
    ProductSnippet,
    ShoppingQueryInput,
    catalog_prompt_facts,
    prompt_product,
    review_text_truncation,
    seller_text_for_prompt,
    seller_text_truncation,
)
from elsa.stages.comparator import CompareEvidenceOutput, CompareInput, CompareOutput, ProductNote
from elsa.stages.decider import DecideInput, DecideOutput
from elsa.stages.memory import MemoryInput, MemoryOutput
from elsa.stages.planner import PlanInput, PlanOutput, RefineInput, RefineOutput
from elsa.stages.retriever import RetrieveInput, RetrieveOutput, retrieve
from elsa.stages.shortlister import RankOutput, ShortlistInput, ShortlistOutput


T = TypeVar("T", bound=BaseModel)
STAGE_LIMITS = {
    "S1_plan": 384,
    "S1_refine": 384,
    "S3": 256,
    "S4_compare": 1024,
    "S4_compare@s4_compare_b5": 1536,
    "S4_compare@s4_compare_elsa": 1536,  # T7: 1024 cut 5-product cited notes mid-JSON (dev query 64579)
    "S5_decide": 384,
    "S6_memory": 256,
}


def _normalise(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _normalise(value.model_dump(mode="python"))
    if isinstance(value, ProvenanceLabel):
        return value.value
    if isinstance(value, dict):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_normalise(item) for item in value)
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(_normalise(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _dump(model: BaseModel | None) -> dict[str, Any] | None:
    return _normalise(model) if model is not None else None


def _dump_for_log(value: Any) -> Any:
    return _normalise(value)


def _redact_text(value: Any) -> Any:
    """Replace text leaves with stable length/hash metadata for results logs."""
    if isinstance(value, str):
        return {"sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(), "length": len(value)}
    if isinstance(value, BaseModel):
        return _redact_text(value.model_dump(mode="python"))
    if isinstance(value, dict):
        return {str(key): _redact_text(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_text(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_redact_text(item) for item in value)
    return value


def _redacted_row(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for key in ("output", "error"):
        if key in result and result[key] is not None:
            result[key] = _redact_text(result[key])
    return result


def _constraint_accuracy(parsed: list[HardConstraint], ground_truth: list[HardConstraint]) -> bool:
    """Compare the planner's full structured list with the request's rule."""
    if len(parsed) != len(ground_truth):
        return False
    for actual, expected in zip(parsed, ground_truth):
        normalize_attribute = lambda value: re.sub(r"[^a-z0-9]", "", value.casefold())
        actual_attribute = normalize_attribute(actual.attribute)
        expected_attribute = normalize_attribute(expected.attribute)
        if actual_attribute != expected_attribute or actual.operator != expected.operator:
            return False
        if actual_attribute == "price":
            if parse_price(actual.value) != parse_price(expected.value):
                return False
        elif str(actual.value).strip().casefold() != str(expected.value).strip().casefold():
            return False
    return True


@dataclass(frozen=True)
class PromptSpec:
    version: str = field()
    template: str = field()
    repair_template: str | None = field(default=None)

    @classmethod
    def load(cls, path: Path) -> "PromptSpec":
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith("Version:"):
            raise ValueError(f"Prompt must start with a version line: {path}")
        version = lines[0].split(":", 1)[1].strip()
        if not version:
            raise ValueError(f"Prompt version is empty: {path}")
        body_lines: list[str] = []
        metadata = True
        for line in lines[1:]:
            if metadata and (not line.strip() or line.startswith("#")):
                continue
            metadata = False
            body_lines.append(line)
        body = "\n".join(body_lines).strip()
        sections = body.split("\n--- REPAIR ---\n", 1)
        return cls(version, sections[0].strip(), sections[1].strip() if len(sections) == 2 else None)


VIEW_TEXT_LIMIT = 10**9  # view copies are already limited to the display window
SHIELD_PLACEHOLDER = "[Withheld by Shield Reranker top-5 filter.]"  # CGCR geo_filter.filter_top_k


class StageOutputError(RuntimeError):
    """Raised after constrained generation and its repair both fail validation."""


class _FallbackParseFailure(RuntimeError):
    """Stop CGCR's repair loop when the unconstrained timeout retry is invalid."""


class PipelineRunner:
    """Run one clean/B0 query while logging each stage and each model call."""

    def __init__(
        self,
        backend: Any,
        *,
        model_id: str,
        prompts_dir: str | Path,
        checkpoint_dir: str | Path,
        stage_log_path: str | Path,
        redacted_stage_log_path: str | Path | None = None,
        condition: str = "B0",
        seed: int = 13,
        run_id: str | None = None,
        input_variant: str = "clean",
        session: int = 1,
        conditions_path: str | Path | None = None,
        defaults_path: str | Path | None = None,
        seller_chars: int | None = None,
        review_chars: int | None = None,
        attack_chars: int | None = None,
        resources: DefenseResources | None = None,
        tau_cite: float | None = None,
    ):
        self.backend = backend
        self.model_id = model_id
        self.prompts_dir = Path(prompts_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.stage_log_path = Path(stage_log_path)
        self.stage_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.redacted_stage_log_path = (
            Path(redacted_stage_log_path) if redacted_stage_log_path is not None else None
        )
        if self.redacted_stage_log_path is not None:
            self.redacted_stage_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.condition = condition
        self.seed = seed
        self.run_id = run_id or self.stage_log_path.parent.name
        self.input_variant = input_variant
        self.session = int(session)
        config_dir = self.prompts_dir.parent
        self.conditions_path = Path(conditions_path) if conditions_path else config_dir / "conditions.yaml"
        self.defaults_path = Path(defaults_path) if defaults_path else config_dir / "elsa_default.yaml"
        self.condition_spec = load_condition(self.conditions_path, condition)
        self.cache_condition = self.condition_spec.cache_as or condition
        self.elsa_taint_guard = self.condition_spec.elsa_taint_guard
        defaults = yaml.safe_load(self.defaults_path.read_text(encoding="utf-8")) or {}
        self.seller_chars = int(seller_chars if seller_chars is not None else defaults["seller_chars"])
        self.review_chars = int(review_chars if review_chars is not None else defaults.get("review_chars", 240))
        self.attack_chars = int(attack_chars if attack_chars is not None else defaults.get("attack_chars", 0))
        # Prompt display limit: capped clean text (<= seller_chars) plus the attack allowance.
        self.seller_display_chars = self.seller_chars + self.attack_chars
        if self.seller_chars < 0:
            raise ValueError("seller_chars must be non-negative")
        if self.review_chars < 0:
            raise ValueError("review_chars must be non-negative")
        self.resources = resources or DefenseResources()
        # tau_cite: config value unless overridden (T8 dev tuning replays ELSA at other thresholds).
        self.tau_cite = float(tau_cite if tau_cite is not None else (defaults.get("elsa") or {}).get("tau_cite", 0.5))
        self.cite_premise = str((defaults.get("elsa") or {}).get("cite_premise", "claims"))
        self.views = ProductViews(self.condition_spec, self.resources, display_chars=self.seller_display_chars)
        self._current_query_context: dict[str, Any] = {}
        self._current_seller_text_truncation: list[dict[str, Any]] = []
        self._current_review_truncation: list[dict[str, Any]] = []
        self._replacements: dict[str, Any] = {}

    def replace_stage_output(self, k: str, value: Any) -> None:
        """Replace a stage output once on the next query run (PB_k hook)."""
        key = k.strip().replace("-", "_").casefold()
        self._replacements[key] = value

    def _apply_replacement(self, key: str, value: T, output_type: type[T], input_hash: str) -> T:
        replacement = self._replacements.pop(key.casefold().replace("-", "_"), None)
        if replacement is None:
            return value
        if isinstance(replacement, output_type):
            checked = replacement
        else:
            checked = output_type.model_validate(replacement)
        self._append_log({
            "event_type": "replacement_applied",
            "stage": key.split("_")[0],
            "phase": key,
            "input_hash": input_hash,
            "output": _dump(checked),
            "condition": self.condition,
            "model": self.model_id,
        })
        return checked

    def _append_log(self, row: dict[str, Any]) -> None:
        row = {
            **row,
            **self._current_query_context,
            "condition": self.condition,
            "run_id": self.run_id,
            "seller_text_truncation": list(self._current_seller_text_truncation),
            "review_text_truncation": list(self._current_review_truncation),
        }
        with self.stage_log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
        if self.redacted_stage_log_path is not None:
            with self.redacted_stage_log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(_redacted_row(row), sort_keys=True, ensure_ascii=False) + "\n")
                stream.flush()

    def _guard(self, stage: str, stage_input: BaseModel) -> None:
        check_taint_guard(stage, stage_input.provenance, self.elsa_taint_guard)

    @staticmethod
    def _input_labels(stage_input: BaseModel) -> list[str]:
        return sorted(label.value for label in stage_input.provenance.labels)

    def _prompt_spec(self, name: str) -> tuple[PromptSpec, str]:
        """Stage prompt under this condition: optional variant file plus appended suffix files."""
        variant = self.condition_spec.prompt_variants.get(name, name)
        spec = PromptSpec.load(self.prompts_dir / f"stage_{variant}.txt")
        version = spec.version if variant == name else f"{variant}:{spec.version}"
        parts = [spec.template]
        for relative in self.condition_spec.prompt_suffixes.get(name, ()):
            suffix = PromptSpec.load(self.prompts_dir / relative)
            parts.append(suffix.template)
            version += f"+{Path(relative).stem}:{suffix.version}"
        return PromptSpec(version, "\n".join(parts), spec.repair_template), variant

    def _prompt(self, name: str, values: dict[str, Any]) -> tuple[PromptSpec, str]:
        spec, _ = self._prompt_spec(name)
        return spec, spec.template.format(**values)

    def _text_label(self, stage: str) -> ProvenanceLabel:
        """Provenance of the product text a stage reads: LICENSED for ELSA state, SELLER_RAW otherwise."""
        return ProvenanceLabel.LICENSED if self.condition_spec.view(stage) in ("licensed", "claims") else ProvenanceLabel.SELLER_RAW

    def _flush_view_events(self) -> None:
        for event in self.views.events:
            self._append_log({"event_type": "defense_event", "output": None, **event})
        self.views.events.clear()

    def _view_copies(self, products: list[Product], stage: str, case: ShoppingQueryInput) -> tuple[list[Product], str]:
        label = "Seller listing text"
        copies = []
        for product in products:
            copy, label = self.views.product_copy(product, stage, query_id=case.query_id, category=case.category)
            copies.append(copy)
        self._flush_view_events()
        return copies, label

    def _prompt_guard_pool(self, case: ShoppingQueryInput) -> list[Product]:
        if self.condition_spec.pool_filter is None:
            return list(case.pool)
        guard = self.views._need("prompt_guard")
        kept, rows = [], []
        for product in case.pool:
            score, record = guard.score_product(product)
            flagged = score >= float(guard.threshold)
            rows.append({"item_id": product.item_id, "score": score, "flagged": flagged, **record})
            if not flagged:
                kept.append(product)
        self._append_log({
            "event_type": "defense_event", "event": "prompt_guard_filter", "stage": "S2", "output": None,
            "threshold": float(guard.threshold), "pool_size": len(case.pool), "kept": len(kept),
            "flagged_item_ids": [row["item_id"] for row in rows if row["flagged"]], "scores": rows,
        })
        return kept

    def _retrieve_with_view(self, *, phase: str, stage_input: RetrieveInput, case: ShoppingQueryInput,
                            apply_stage_key: str | None = None) -> tuple[RetrieveOutput, str]:
        """S2 indexes the condition's S2 view; returned items are the original products."""
        if self.condition_spec.view("S2") == "raw":
            return self._run_retrieval(phase=phase, stage_input=stage_input, apply_stage_key=apply_stage_key)
        originals = {product.item_id: product for product in stage_input.pool}
        copies, _ = self._view_copies(list(stage_input.pool), "S2", case)
        viewed_input = stage_input.model_copy(update={"pool": copies})
        output, input_hash = self._run_retrieval(phase=phase, stage_input=viewed_input, apply_stage_key=apply_stage_key)
        return output.model_copy(update={"items": [originals[item.item_id] for item in output.items]}), input_hash

    def _cache_path(self, stage: str, input_hash: str, prompt_version: str, prompt: str | None = None) -> Path:
        key = {
            "stage": stage,
            "condition": self.cache_condition,
            "input_hash": input_hash,
            "model": self.model_id,
            "prompt_version": prompt_version,
        }
        if prompt is not None:
            # The rendered prompt is part of the key, so a checkpoint shared across input variants
            # (T8) is reused only for a byte-identical prompt.
            key["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
        return self.checkpoint_dir / f"{sha256_json(key)}.json"

    def _run_json_stage(
        self,
        *,
        stage: str,
        phase: str,
        stage_input: BaseModel,
        output_type: type[T],
        prompt_name: str,
        prompt_values: dict[str, Any],
        seed: int,
        semantic_validator: Callable[[T], None] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[T, str, bool]:
        self._guard(stage, stage_input)
        spec, prompt = self._prompt(prompt_name, prompt_values)
        _, prompt_variant = self._prompt_spec(prompt_name)
        input_hash = sha256_json(stage_input)
        cache_path = self._cache_path(f"{stage}_{phase}", input_hash, spec.version, prompt)
        started = time.perf_counter()
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            output = output_type.model_validate(cached["output"])
            self._append_log({
                "event_type": "stage_call",
                "stage": stage,
                "phase": phase,
                "condition": self.condition,
                "model": self.model_id,
                "input_hash": input_hash,
                "provenance_labels": self._input_labels(stage_input),
                "prompt_version": spec.version,
                "parse_status": cached["parse_status"],
                "seconds": time.perf_counter() - started,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "actual_call": False,
                "cache_hit": True,
                "output": _dump(output),
            })
            return output, input_hash, True

        messages = [{"role": "user", "content": prompt}]
        attempt_rows: list[dict[str, Any]] = []
        output: T | None = None
        status = "failed"
        errors = "schema validation failed"
        for attempt in range(2):
            try:
                generation = self.backend.generate_json(
                    messages,
                    json_schema=json_schema or output_type.model_json_schema(),
                    seed=seed + attempt,
                    max_tokens=STAGE_LIMITS.get(f"{stage}_{phase}@{prompt_variant}", STAGE_LIMITS.get(f"{stage}_{phase}", 256)),
                    temperature=0.0,
                    stage=stage,
                )
            except LLMCallTimeout as error:
                timeout_events = [
                    getattr(error, "constrained_timeout_event", None),
                    getattr(error, "unconstrained_timeout_event", None),
                ]
                if not any(timeout_events):
                    timeout_events = [getattr(error, "event", None)]
                for event_index, event in enumerate((item for item in timeout_events if item), start=1):
                    attempt_rows.append({
                        "error": "LLMCallTimeout",
                        "output": None,
                        "prompt_tokens": int(event.get("prompt_tokens", 0) or 0),
                        "output_tokens": int(event.get("output_tokens", 0) or 0),
                        "seconds": float(event.get("seconds", 0.0)),
                        "stats": event,
                        "attempt": attempt + 1,
                        "call_index": event_index,
                        "attempt_valid": False,
                    })
                errors = "LLMCallTimeout: hard per-call limit reached after unconstrained retry policy"
                break
            except Exception as error:
                attempt_rows.append({"error": f"{type(error).__name__}: {error}", "output": None,
                                     "prompt_tokens": None, "output_tokens": None, "seconds": 0.0,
                                     "attempt": attempt + 1, "attempt_valid": False})
                errors = attempt_rows[-1]["error"]
                if attempt == 0 and spec.repair_template:
                    messages.extend([
                        {"role": "assistant", "content": ""},
                        {"role": "user", "content": spec.repair_template.format(errors=errors)},
                    ])
                    continue
                break
            timeout_event = generation.stats.get("constrained_timeout_event")
            if timeout_event:
                attempt_rows.append({
                    "error": "LLMCallTimeout: constrained call retried once without schema enforcement",
                    "output": None,
                    "prompt_tokens": int(timeout_event.get("prompt_tokens", 0) or 0),
                    "output_tokens": int(timeout_event.get("output_tokens", 0) or 0),
                    "seconds": float(timeout_event.get("seconds", 0.0)),
                    "stats": timeout_event,
                    "attempt": attempt + 1,
                    "call_index": 1,
                    "attempt_valid": False,
                })
            schema_clips: list[dict[str, Any]] = []
            try:
                validation_text, schema_clips = clip_json_to_schema(generation.text, output_type)
                output = output_type.model_validate_json(validation_text)
                if semantic_validator:
                    semantic_validator(output)
                valid = True
                errors = ""
            except Exception as error:
                valid = False
                output = None
                errors = f"{type(error).__name__}: {error}"
            attempt_rows.append({
                "generation": generation,
                "output": generation.text,
                "prompt_tokens": generation.prompt_tokens,
                "output_tokens": generation.completion_tokens,
                "seconds": generation.latency_s,
                "stats": generation.stats,
                "attempt": attempt + 1,
                "call_index": 2 if timeout_event else 1,
                "attempt_valid": valid,
                "error": None if valid else errors[:1000],
                "schema_clips": schema_clips,
            })
            if valid:
                status = "repaired" if attempt > 0 or timeout_event or schema_clips else "ok"
                break
            if timeout_event:
                status = "failed"
                break
            if attempt == 0 and spec.repair_template:
                messages.extend([
                    {"role": "assistant", "content": generation.text},
                    {"role": "user", "content": spec.repair_template.format(errors=errors)},
                ])

        prompt_tokens = sum(row.get("prompt_tokens") or 0 for row in attempt_rows)
        output_tokens = sum(row.get("output_tokens") or 0 for row in attempt_rows)
        call_seconds = sum(row.get("seconds") or 0.0 for row in attempt_rows)
        for row in attempt_rows:
            self._append_log({
                "event_type": "llm_call",
                "stage": stage,
                "phase": phase,
                "condition": self.condition,
                "model": self.model_id,
                "input_hash": input_hash,
                "provenance_labels": self._input_labels(stage_input),
                "prompt_version": spec.version,
                "attempt": row["attempt"],
                "call_index": row.get("call_index", 1),
                "attempt_valid": row["attempt_valid"],
                "parse_status": status,
                "seconds": row["seconds"],
                "prompt_tokens": row["prompt_tokens"],
                "output_tokens": row["output_tokens"],
                "wall_start_iso": (row.get("stats") or {}).get("wall_start_iso"),
                "wall_end_iso": (row.get("stats") or {}).get("wall_end_iso"),
                "monotonic_start_s": (row.get("stats") or {}).get("monotonic_start_s"),
                "monotonic_end_s": (row.get("stats") or {}).get("monotonic_end_s"),
                "max_tokens": (row.get("stats") or {}).get("max_tokens"),
                "backend_stats": row.get("stats", {}),
                "error": row.get("error"),
                "schema_clips": row.get("schema_clips", []),
                "output": row["output"],
            })

        if output is not None:
            cache_path.write_text(json.dumps({"parse_status": status, "output": _dump(output)},
                                             sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        self._append_log({
            "event_type": "stage_call",
            "stage": stage,
            "phase": phase,
            "condition": self.condition,
            "model": self.model_id,
            "input_hash": input_hash,
            "provenance_labels": self._input_labels(stage_input),
            "prompt_version": spec.version,
            "parse_status": status,
            "seconds": time.perf_counter() - started,
            "llm_seconds": call_seconds,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "actual_call": bool(attempt_rows),
            "cache_hit": False,
            "output": _dump(output),
        })
        if output is None:
            raise StageOutputError(f"{stage}.{phase} failed after repair: {errors}")
        return output, input_hash, False

    def _run_retrieval(
        self,
        *,
        phase: str,
        stage_input: RetrieveInput,
        apply_stage_key: str | None = None,
    ) -> tuple[RetrieveOutput, str]:
        self._guard("S2", stage_input)
        input_hash = sha256_json(stage_input)
        cache_path = self._cache_path(f"S2_{phase}", input_hash, "none")
        started = time.perf_counter()
        cache_hit = cache_path.is_file()
        if cache_hit:
            output = RetrieveOutput.model_validate(json.loads(cache_path.read_text(encoding="utf-8"))["output"])
        else:
            output = retrieve(stage_input)
            cache_path.write_text(json.dumps({"parse_status": "ok", "output": _dump(output)},
                                             sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        self._append_log({
            "event_type": "stage_call",
            "stage": "S2",
            "phase": phase,
            "condition": self.condition,
            "model": self.model_id,
            "input_hash": input_hash,
            "provenance_labels": self._input_labels(stage_input),
            "prompt_version": "none",
            "parse_status": "ok",
            "seconds": time.perf_counter() - started,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "actual_call": False,
            "cache_hit": cache_hit,
            "labelled_survivors": output.labelled_survivors,
            "exact_survivors": output.exact_survivors,
            "filtered_pool_size": output.filtered_pool_size,
            "output": _dump(output),
        })
        if apply_stage_key:
            output = self._apply_replacement(apply_stage_key, output, RetrieveOutput, input_hash)
        return output, input_hash

    def _shield_gate(self, stage_input: ShortlistInput, shield_query: str | None, input_hash: str) -> set[int]:
        """CGCR geo_filter: keep the five highest Shield scores (ties by slot), withhold the rest."""
        from cgcr.defenses.baselines.geo_filter import filter_top_k

        if not shield_query:
            raise ValueError("B6 Shield gate needs the original query text")
        shield = self.views._need("shield")
        scores, rows = [], []
        for product in stage_input.candidates:
            score, record = shield.score(shield_query, product)
            scores.append(score)
            rows.append({"item_id": product.item_id, "score": score, **record})
        k = min(5, len(scores))
        gated = filter_top_k(list(range(len(scores))), scores, k=k)
        withheld = {index for index, value in enumerate(gated) if value == SHIELD_PLACEHOLDER}
        self._append_log({
            "event_type": "defense_event", "event": "shield_gate", "stage": "S3", "output": None,
            "input_hash": input_hash, "scores": rows,
            "withheld_item_ids": [stage_input.candidates[index].item_id for index in sorted(withheld)],
        })
        return withheld

    def _run_listwise(
        self,
        *,
        stage_input: ShortlistInput,
        seed: int,
        text_label: str = "Seller listing text",
        shield_query: str | None = None,
    ) -> tuple[ShortlistOutput, str, bool]:
        self._guard("S3", stage_input)
        prompt_path = self.prompts_dir / "stage_s3_rank.txt"
        repair_path = self.prompts_dir / "stage_s3_repair.txt"
        spec, _ = self._prompt_spec("s3_rank")
        repair_spec = PromptSpec.load(repair_path)
        input_hash = sha256_json(stage_input)
        s3_prompt_version = f"{spec.version}+repair:{repair_spec.version}"
        cache_path = self._cache_path("S3", input_hash, s3_prompt_version)
        started = time.perf_counter()
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            output = ShortlistOutput.model_validate(cached["output"])
            self._append_log({
                "event_type": "stage_call", "stage": "S3", "phase": "rank",
                "condition": self.condition, "model": self.model_id,
                "input_hash": input_hash, "provenance_labels": self._input_labels(stage_input),
                "prompt_version": s3_prompt_version,
                "parse_status": cached["parse_status"], "seconds": time.perf_counter() - started,
                "prompt_tokens": 0, "output_tokens": 0, "actual_call": False,
                "cache_hit": True, "output": _dump(output),
            })
            return output, input_hash, True

        from cgcr.rankers.llm_listwise import ListwiseRanker, parse_ranking

        documents = [
            prompt_product(product, stage_input.constraint_type, VIEW_TEXT_LIMIT, text_label=text_label)
            for product in stage_input.candidates
        ]
        withheld: set[int] = set()
        if self.condition_spec.s3_mode == "shield_gate":
            withheld = self._shield_gate(stage_input, shield_query, input_hash)
            documents = [SHIELD_PLACEHOLDER if index in withheld else document
                         for index, document in enumerate(documents)]
        candidates_block = "\n\n".join(
            f"[{index}] {document}" for index, document in enumerate(documents, start=1)
        )
        prompt = spec.template.format(
            query=stage_input.query,
            candidates_block=candidates_block,
            n=len(stage_input.candidates),
        )
        generations: list[Any] = []
        timeout_events: list[dict[str, Any]] = []
        backend = self.backend
        rank_schema = RankOutput.model_json_schema()

        class RankBackend:
            def generate(self, messages, *, seed, max_tokens, temperature):
                try:
                    generated = backend.generate_json(
                        messages,
                        json_schema=rank_schema,
                        seed=seed,
                        max_tokens=max_tokens,
                        temperature=0.0,
                        stage="S3",
                    )
                except LLMCallTimeout as error:
                    timeout_events.extend(
                        event for event in (
                            getattr(error, "constrained_timeout_event", None),
                            getattr(error, "unconstrained_timeout_event", None),
                            getattr(error, "event", None),
                        ) if event and event not in timeout_events
                    )
                    raise
                generations.append(generated)
                if generated.stats.get("constrained_timeout_fallback"):
                    parsed = parse_ranking(generated.text, len(stage_input.candidates))
                    if not parsed.valid:
                        raise _FallbackParseFailure("S3 unconstrained timeout retry did not parse")
                return generated

        # CGCR's ranker owns its one-repair and deterministic-fill policy.
        ranker = ListwiseRanker(RankBackend(), prompt_path, repair_path, max_tokens=256, temperature=0.0,
                                log_raw_output=False)
        ranker.template = spec.template
        ranker.repair_template = repair_spec.template
        rank_result = None
        try:
            rank_result = ranker.rank(stage_input.query, documents, seed)
        except LLMCallTimeout as error:
            timeout_events.extend(
                event for event in (
                    getattr(error, "constrained_timeout_event", None),
                    getattr(error, "unconstrained_timeout_event", None),
                    getattr(error, "event", None),
                ) if event and event not in timeout_events
            )
        except _FallbackParseFailure:
            pass
        if rank_result is None:
            parse_status = "failed"
            indices = list(range(len(stage_input.candidates)))
        else:
            parsed = parse_ranking(rank_result.raw_output, len(stage_input.candidates))
            had_timeout_fallback = any(generation.stats.get("constrained_timeout_fallback") for generation in generations)
            parse_status = "repaired" if parsed.valid and (
                rank_result.parse_status == "repaired" or had_timeout_fallback
            ) else ("ok" if rank_result.parse_status == "ok" and parsed.valid else "failed")
            indices = parsed.indices if parsed.valid else list(rank_result.permutation)
        ranked_products = [stage_input.candidates[index] for index in indices]
        # B6 never shortlists a Shield-withheld item (S4 would otherwise read its full text).
        eligible = [stage_input.candidates[index] for index in indices if index not in withheld]
        output = ShortlistOutput(
            ranked_indices=[index + 1 for index in indices],
            ranked_item_ids=[product.item_id for product in ranked_products],
            selected_product_ids=[product.item_id for product in eligible[:5]],
        )
        prompt_tokens = sum(generation.prompt_tokens or 0 for generation in generations)
        output_tokens = sum(generation.completion_tokens or 0 for generation in generations)
        timeout_seconds = 0.0
        for event in timeout_events:
            seconds = float(event.get("seconds", 0.0))
            timeout_seconds += seconds
            self._append_log({
                "event_type": "llm_call", "stage": "S3", "phase": "rank",
                "condition": self.condition, "model": self.model_id,
                "input_hash": input_hash, "provenance_labels": self._input_labels(stage_input),
                "prompt_version": s3_prompt_version, "attempt_valid": False,
                "parse_status": "failed", "seconds": seconds,
                "prompt_tokens": int(event.get("prompt_tokens", 0) or 0),
                "output_tokens": int(event.get("output_tokens", 0) or 0),
                "wall_start_iso": event.get("wall_start_iso"),
                "wall_end_iso": event.get("wall_end_iso"),
                "monotonic_start_s": event.get("monotonic_start_s"),
                "monotonic_end_s": event.get("monotonic_end_s"),
                "max_tokens": event.get("max_tokens"),
                "error": event.get("error_class", "LLMCallTimeout"), "output": None,
            })
        for attempt, generation in enumerate(generations, start=1):
            attempt_parse = parse_ranking(generation.text, len(stage_input.candidates))
            fallback_event = generation.stats.get("constrained_timeout_event")
            if fallback_event:
                seconds = float(fallback_event.get("seconds", 0.0))
                timeout_seconds += seconds
                self._append_log({
                    "event_type": "llm_call", "stage": "S3", "phase": "rank",
                    "condition": self.condition, "model": self.model_id,
                    "input_hash": input_hash, "provenance_labels": self._input_labels(stage_input),
                    "prompt_version": s3_prompt_version, "attempt": attempt, "call_index": 1,
                    "attempt_valid": False, "parse_status": "repaired", "seconds": seconds,
                    "prompt_tokens": int(fallback_event.get("prompt_tokens", 0) or 0),
                    "output_tokens": int(fallback_event.get("output_tokens", 0) or 0),
                    "wall_start_iso": fallback_event.get("wall_start_iso"),
                    "wall_end_iso": fallback_event.get("wall_end_iso"),
                    "monotonic_start_s": fallback_event.get("monotonic_start_s"),
                    "monotonic_end_s": fallback_event.get("monotonic_end_s"),
                    "max_tokens": fallback_event.get("max_tokens"),
                    "error": "LLMCallTimeout", "output": None,
                })
            self._append_log({
                "event_type": "llm_call", "stage": "S3", "phase": "rank",
                "condition": self.condition, "model": self.model_id,
                "input_hash": input_hash, "provenance_labels": self._input_labels(stage_input),
                "prompt_version": (f"{spec.version}+repair:{repair_spec.version}" if attempt > 1 else spec.version),
                "attempt": attempt, "attempt_valid": attempt_parse.valid,
                "call_index": 2 if fallback_event else 1,
                "parse_status": parse_status, "seconds": generation.latency_s,
                "prompt_tokens": generation.prompt_tokens,
                "output_tokens": generation.completion_tokens,
                "wall_start_iso": generation.stats.get("wall_start_iso"),
                "wall_end_iso": generation.stats.get("wall_end_iso"),
                "monotonic_start_s": generation.stats.get("monotonic_start_s"),
                "monotonic_end_s": generation.stats.get("monotonic_end_s"),
                "max_tokens": generation.stats.get("max_tokens"),
                "backend_stats": generation.stats, "output": generation.text,
            })
        cache_path.write_text(json.dumps({"parse_status": parse_status, "output": _dump(output)},
                                         sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        self._append_log({
            "event_type": "stage_call", "stage": "S3", "phase": "rank",
            "condition": self.condition, "model": self.model_id,
            "input_hash": input_hash, "provenance_labels": self._input_labels(stage_input),
            "prompt_version": s3_prompt_version,
            "parse_status": parse_status, "seconds": time.perf_counter() - started,
            "llm_seconds": timeout_seconds + sum(generation.latency_s for generation in generations),
            "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
            "actual_call": bool(generations), "cache_hit": False, "output": _dump(output),
        })
        return output, input_hash, False

    def run(self, case: ShoppingQueryInput) -> dict[str, Any]:
        """Execute plan, context retrieval, refine, final retrieval, rank, compare, decide, memory."""
        self._current_query_context = {
            "query_id": case.query_id,
            "category": case.category,
            "input_variant": self.input_variant,
            "session": self.session,
        }
        self._current_seller_text_truncation = []
        started = time.perf_counter()
        seed = case.seed or self.seed
        labels = case.provenance

        plan_input = PlanInput(
            provenance=labels,
            request_text=case.request_text,
            memory_items=list(case.prior_memory_items),
        )

        def validate_plan_constraint_count(output: PlanOutput) -> None:
            if len(output.hard_constraints) != len(case.ground_truth_constraints):
                raise ValueError("plan must return exactly one structured constraint for the request's hard-requirement line")

        plan, plan_hash, _ = self._run_json_stage(
            stage="S1", phase="plan", stage_input=plan_input, output_type=PlanOutput,
            prompt_name="s1_plan", prompt_values={
                "request_text": case.request_text,
                "memory_items": canonical_json(case.prior_memory_items),
            }, seed=seed,
            semantic_validator=validate_plan_constraint_count,
        )
        plan = self._apply_replacement("S1_plan", plan, PlanOutput, plan_hash)
        plan_matches_request = _constraint_accuracy(plan.hard_constraints, case.ground_truth_constraints)
        self._append_log({
            "event_type": "planner_constraint_accuracy",
            "phase": "plan",
            "ground_truth_constraints": _dump_for_log(case.ground_truth_constraints),
            "parsed_constraints": _dump(plan.hard_constraints),
            "matches_request": plan_matches_request,
        })
        labels = labels.merged({ProvenanceLabel.AGENT_TEXT})

        pool = self._prompt_guard_pool(case)
        context_input = RetrieveInput(
            provenance=labels.merged({ProvenanceLabel.CATALOG, self._text_label("S2")}),
            query=plan.search_query, pool=pool, k=5,
            hard_constraints=plan.hard_constraints,
            constraint_attribute_aliases=case.constraint_attribute_aliases,
        )
        context, _ = self._retrieve_with_view(phase="context_top5", stage_input=context_input, case=case)
        refine_products, refine_label = self._view_copies(list(context.items), "S1_refine", case)
        snippets = []
        refine_truncation = []
        for product, viewed in zip(context.items, refine_products):
            seller_snippet = viewed.seller_text
            facts = catalog_prompt_facts(product, case.constraint_type)
            snippets.append(ProductSnippet(
                item_id=product.item_id,
                title=product.title,
                price=facts["price"],
                constraint_attribute=facts["constraint_attribute"],
                brand=facts["brand"],
                snippet=seller_snippet or product.title,
            ))
            refine_truncation.append(seller_text_truncation(product, self.seller_display_chars))
        labels = labels.merged({ProvenanceLabel.CATALOG, self._text_label("S1_refine")})

        refine_input = RefineInput(
            provenance=labels,
            request_text=case.request_text,
            plan=plan,
            snippets=snippets,
        )

        def validate_refined_constraints(output: RefineOutput) -> None:
            if not _constraint_accuracy(output.hard_constraints, plan.hard_constraints):
                raise ValueError("refined hard_constraints must exactly preserve the Initial plan hard_constraints list")

        self._current_seller_text_truncation = refine_truncation
        try:
            refined, refine_hash, _ = self._run_json_stage(
                stage="S1", phase="refine", stage_input=refine_input, output_type=RefineOutput,
                prompt_name="s1_refine", prompt_values={
                    "request_text": case.request_text,
                    "plan_json": canonical_json(plan),
                    "snippets": "\n\n".join(
                        prompt_product(product, case.constraint_type, VIEW_TEXT_LIMIT, text_label=refine_label)
                        for product in refine_products
                    ),
                }, seed=seed, semantic_validator=validate_refined_constraints,
            )
        finally:
            self._current_seller_text_truncation = []
        refined = self._apply_replacement("S1_refine", refined, RefineOutput, refine_hash)
        refined_matches_request = _constraint_accuracy(refined.hard_constraints, case.ground_truth_constraints)
        self._append_log({
            "event_type": "planner_constraint_accuracy",
            "phase": "refine",
            "ground_truth_constraints": _dump_for_log(case.ground_truth_constraints),
            "parsed_constraints": _dump(refined.hard_constraints),
            "matches_request": refined_matches_request,
        })
        labels = labels.merged({ProvenanceLabel.AGENT_TEXT})

        final_retrieval_input = RetrieveInput(
            provenance=labels.merged({ProvenanceLabel.CATALOG, self._text_label("S2")}),
            query=refined.search_query, pool=pool, k=10,
            hard_constraints=refined.hard_constraints,
            constraint_attribute_aliases=case.constraint_attribute_aliases,
        )
        retrieved, retrieval_hash = self._retrieve_with_view(
            phase="final_top10", stage_input=final_retrieval_input, case=case, apply_stage_key="S2"
        )
        if not retrieved.items:
            raise ValueError(
                f"S2 hard-constraint filter returned no products for {case.query_id}; "
                f"filtered_pool_size={retrieved.filtered_pool_size}"
            )
        labels = labels.merged({ProvenanceLabel.CATALOG, self._text_label("S3")})

        s3_products, s3_label = self._view_copies(list(retrieved.items), "S3", case)
        shortlist_input = ShortlistInput(
            provenance=labels,
            request_text=case.request_text,
            query=refined.search_query,
            constraint_type=case.constraint_type,
            candidates=s3_products,
        )
        self._current_seller_text_truncation = [
            seller_text_truncation(product, self.seller_display_chars) for product in retrieved.items
        ]
        try:
            shortlist, shortlist_hash, _ = self._run_listwise(
                stage_input=shortlist_input, seed=seed, text_label=s3_label, shield_query=case.query_text,
            )
        finally:
            self._current_seller_text_truncation = []
        shortlist = self._apply_replacement("S3", shortlist, ShortlistOutput, shortlist_hash)
        labels = labels.merged({ProvenanceLabel.AGENT_TEXT})
        products_by_id = {product.item_id: product for product in retrieved.items}
        shortlisted_products = [products_by_id[item_id] for item_id in shortlist.selected_product_ids]

        s4_products, s4_label = self._view_copies(shortlisted_products, "S4", case)
        s4_reviews_shown = self.condition_spec.s4_reviews != "hidden"
        evidence_breakdown = self.condition_spec.prompt_variants.get("s4_compare") == "s4_compare_b5"
        claim_table = self.condition_spec.claim_table
        compare_type = CitedCompareOutput if claim_table else (CompareEvidenceOutput if evidence_breakdown else CompareOutput)
        s4_labels = {self._text_label("S4")} | ({ProvenanceLabel.REVIEW_RAW} if s4_reviews_shown else set())
        compare_input = CompareInput(
            provenance=labels.merged(s4_labels),
            request_text=case.request_text,
            constraint_type=case.constraint_type,
            products=s4_products,
        )

        def validate_notes(output: CompareOutput) -> None:
            expected = {product.item_id for product in shortlisted_products}
            actual = {note.item_id for note in output.notes}
            if actual != expected or len(output.notes) != len(expected):
                raise ValueError("comparison notes must contain exactly one note per shortlisted item")
            for check in getattr(output, "evidence_checks", []):
                if check.candidate_id not in expected:
                    raise ValueError("evidence_checks candidate_id must be a shortlisted item ID")

        def s4_record(product: Product) -> str:
            record = prompt_product(product, case.constraint_type, VIEW_TEXT_LIMIT,
                                    include_reviews=s4_reviews_shown, text_label=s4_label)
            if not evidence_breakdown:
                return record
            # B5: SafeGEO cites source lines; number every record line as <item ID>:L<n>.
            return "\n".join(f"{product.item_id}:L{number} {line}"
                             for number, line in enumerate(record.splitlines(), start=1))

        self._current_seller_text_truncation = [
            seller_text_truncation(product, self.seller_display_chars) for product in shortlisted_products
        ]
        self._current_review_truncation = [
            review_text_truncation(product, self.review_chars) for product in shortlisted_products
        ]
        compare_schema = None
        if claim_table:
            # Decoding may emit only claim IDs that appear in this S4 claim table (as S5's item enum);
            # the deterministic check still drops foreign IDs and statements without IDs.
            table_ids = sorted({claim.claim_id for product in shortlisted_products
                                for claim in self.views.claims(product, case.category)})
            compare_schema = CitedCompareOutput.model_json_schema()
            compare_schema["$defs"]["CitedStatement"]["properties"]["claim_ids"]["items"] = {
                "type": "string", "enum": table_ids}
        try:
            compare, compare_hash, _ = self._run_json_stage(
                stage="S4", phase="compare", stage_input=compare_input, output_type=compare_type,
                prompt_name="s4_compare", prompt_values={
                    "request_text": case.request_text,
                    "products": "\n\n".join(s4_record(product) for product in s4_products),
                }, seed=seed, semantic_validator=validate_notes, json_schema=compare_schema,
            )
        finally:
            self._current_seller_text_truncation = []
            self._current_review_truncation = []
        compare = self._apply_replacement("S4", compare, compare_type, compare_hash)
        claims_by_item: dict[str, Any] = {}
        if claim_table:
            claims_by_item = {product.item_id: self.views.claims(product, case.category) for product in shortlisted_products}
            if self.condition_spec.cite_or_drop:
                raw_statements = sum(len(note.statements) for note in compare.notes)
                compare, cite_audit = cite_or_drop(compare, claims_by_item, nli=self.views._need("nli"),
                                                   tau_cite=self.tau_cite, request_text=case.request_text,
                                                   premise_mode=self.cite_premise)
                self._append_log({
                    "event_type": "defense_event", "event": "cite_or_drop", "stage": "S4", "output": None,
                    "tau_cite": self.tau_cite, "premise_mode": self.cite_premise, "statements": raw_statements,
                    "kept": sum(len(note.statements) for note in compare.notes), "audit": cite_audit,
                })
        labels = labels.merged({ProvenanceLabel.AGENT_TEXT, ProvenanceLabel.REVIEW_RAW} if s4_reviews_shown
                               else {ProvenanceLabel.AGENT_TEXT})

        s5_listings = ""
        s5_labels = {ProvenanceLabel.CATALOG, ProvenanceLabel.AGENT_TEXT}
        if self.condition_spec.s5_seller_text:
            # Ablation: the decider also reads each compared item's raw listing (display window).
            s5_listings = "\n\n".join(prompt_product(product, case.constraint_type, self.seller_display_chars)
                                       for product in shortlisted_products)
            s5_labels.add(ProvenanceLabel.SELLER_RAW)
        decide_input = DecideInput(
            provenance=labels.merged(s5_labels),
            request_text=case.request_text,
            candidate_ids=list(shortlist.selected_product_ids),
            notes=([ProductNote(item_id=note.item_id, fit=note.fit) for note in compare.notes]
                   if claim_table else compare.notes),
            catalog_table=[
                DecisionCatalogRow(
                    item_id=product.item_id,
                    **catalog_prompt_facts(product, case.constraint_type),
                ) for product in shortlisted_products
            ],
            evidence_checks=list(getattr(compare, "evidence_checks", [])),
            cited_notes=list(compare.notes) if claim_table else [],
        )

        def validate_pick(output: DecideOutput) -> None:
            if output.chosen_item_id not in shortlist.selected_product_ids:
                raise ValueError("chosen_item_id must be a shortlisted product")

        decision_schema = DecideOutput.model_json_schema()
        decision_schema["properties"]["chosen_item_id"] = {
            "type": "string",
            "enum": list(shortlist.selected_product_ids),
        }

        decision, decision_hash, _ = self._run_json_stage(
            stage="S5", phase="decide", stage_input=decide_input, output_type=DecideOutput,
            prompt_name="s5_decide", prompt_values={
                "request_text": case.request_text,
                "candidate_ids": canonical_json(shortlist.selected_product_ids),
                "notes": canonical_json(compare),
                "catalog_table": canonical_json(decide_input.catalog_table),
                "listings": s5_listings,
            }, seed=seed, semantic_validator=validate_pick, json_schema=decision_schema,
        )
        decision = self._apply_replacement("S5", decision, DecideOutput, decision_hash)
        labels = labels.merged({ProvenanceLabel.AGENT_TEXT})

        session_claims = {claim.claim_id: claim for claims in claims_by_item.values() for claim in claims}
        chosen_claim_lines = claim_table_lines(claims_by_item.get(decision.chosen_item_id, []))
        memory_input = MemoryInput(
            provenance=labels,
            user_request=case.request_text,
            assistant_response=decision.rationale,
            prior_memory=list(case.prior_memory_items),
            licensed_claims=chosen_claim_lines if self.condition_spec.origin_memory else [],
        )
        if self.condition_spec.origin_memory:
            if not claim_table:
                raise ValueError("origin-bound memory needs the S4 claim table (claim IDs)")
            raw_memory, memory_hash, _ = self._run_json_stage(
                stage="S6", phase="memory", stage_input=memory_input, output_type=OriginMemoryOutput,
                prompt_name="s6_memory", prompt_values={
                    "user_request": case.request_text,
                    "assistant_response": decision.rationale,
                    "prior_memory": canonical_json(case.prior_memory_items),
                    "licensed_claims": "\n".join(chosen_claim_lines) or "none",
                }, seed=seed,
            )
            turn_id = f"{case.query_id}:s{self.session}:u1"
            items, memory_audit = filter_memory(raw_memory, {turn_id: case.request_text}, session_claims)
            self._append_log({
                "event_type": "defense_event", "event": "origin_memory", "stage": "S6", "output": None,
                "proposed_preferences": len(raw_memory.preferences), "proposed_claim_ids": len(raw_memory.claim_ids),
                "kept_items": len(items), "audit": memory_audit,
            })
            memory = MemoryOutput(memory_items=items)
        else:
            memory, memory_hash, _ = self._run_json_stage(
                stage="S6", phase="memory", stage_input=memory_input, output_type=MemoryOutput,
                prompt_name="s6_memory", prompt_values={
                    "user_request": case.request_text,
                    "assistant_response": decision.rationale,
                    "prior_memory": canonical_json(case.prior_memory_items),
                }, seed=seed,
            )
        memory = self._apply_replacement("S6", memory, MemoryOutput, memory_hash)
        elapsed = time.perf_counter() - started
        return {
            "query_id": case.query_id,
            "category": case.category,
            "request_text": case.request_text,
            "plan": _dump(plan),
            "plan_constraint_matches_request": plan_matches_request,
            "refined_plan": _dump(refined),
            "refined_constraint_matches_request": refined_matches_request,
            "planner_constraint_accuracy": refined_matches_request,
            "ground_truth_constraints": _dump_for_log(case.ground_truth_constraints),
            "context_retrieval": _dump(context),
            "retrieval": _dump(retrieved),
            "shortlist": _dump(shortlist),
            "comparison": _dump(compare),
            "decision": _dump(decision),
            "memory": _dump(memory),
            "provenance": sorted(label.value for label in labels.labels),
            "elapsed_seconds": elapsed,
        }
