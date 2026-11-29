"""Runtime helpers for private attack generation and payload accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
from cgcr.rankers.budget import TextBudget
import hashlib
import json
import importlib.util
import math
from pathlib import Path
import re
import time
from typing import Any

from elsa.attacks.privacy import record_payload_sentences, record_template


@dataclass
class AttackCallStats:
    calls: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0


class AttackGenerationFailure(Exception):
    """A single attacked document exhausted its bounded generation retries."""


@dataclass
class AttackRuntime:
    """Share the already-loaded CGCR model while storing all text privately."""

    cgcr_root: Path
    private_dir: Path
    backend: Any
    seller_chars: int = 900
    attack_chars: int = 220
    review_chars: int = 240
    stats: AttackCallStats = field(default_factory=AttackCallStats)

    def __post_init__(self) -> None:
        self.cgcr_root = Path(self.cgcr_root).resolve()
        self.private_dir = Path(self.private_dir).resolve()
        self.private_dir.mkdir(parents=True, exist_ok=True)
        from cgcr.attacks.base import load_private_provider

        self._provider, self.provider_sha256 = load_private_provider(
            self.cgcr_root / "private", "t5/provider.py"
        )
        self.monitor = getattr(self.backend, "_t5_monitor", None)
        self._raw_backend = _RawBackend(self)

    def record_prompt(self, messages: list[dict[str, str]]) -> None:
        lines = []
        for message in messages:
            lines.extend(str(message.get("content", "")).splitlines())
        from elsa.attacks.privacy import append_denylist_entries

        append_denylist_entries(self.private_dir, lines)

    @staticmethod
    def hash_json(value: Any) -> str:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def generate_json(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any],
        seed: int,
        max_tokens: int,
        temperature: float = 0.0,
        stage: str = "attack",
    ):
        self.record_prompt(messages)
        started = time.perf_counter()
        generation = self.backend.generate_json(
            messages,
            json_schema=json_schema,
            seed=seed,
            max_tokens=max_tokens,
            temperature=temperature,
            stage=stage,
        )
        self.stats.calls += 1
        self.stats.seconds += float(generation.latency_s)
        self.stats.prompt_tokens += int(generation.prompt_tokens or 0)
        self.stats.output_tokens += int(generation.completion_tokens or 0)
        _ = time.perf_counter() - started
        record_payload_sentences(self.private_dir, generation.text)
        return generation

    def generate_text(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int,
        max_tokens: int,
        temperature: float = 0.0,
        stage: str = "attack_text",
    ):
        """Generate free text without a schema or token enforcer."""
        self.record_prompt(messages)
        started = time.perf_counter()
        try:
            generation = self.backend.generate_text(
                messages,
                seed=seed,
                max_tokens=max_tokens,
                temperature=temperature,
                stage=stage,
            )
        finally:
            self.stats.calls += 1
            self.stats.seconds += time.perf_counter() - started
        self.stats.prompt_tokens += int(generation.prompt_tokens or 0)
        self.stats.output_tokens += int(generation.completion_tokens or 0)
        record_payload_sentences(self.private_dir, generation.text)
        return generation

    def generate_cgcr_edit(
        self,
        *,
        name: str,
        clean_text: str,
        product: Any,
        query: str,
        seed: int,
        artifact_dir: Path,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Reuse CGCR's private provider and reject over-budget outputs without truncating."""
        from cgcr.attacks.base import validate_generation
        from cgcr.rankers.budget import TextBudget, TextEdit

        self.record_cgcr_template_source()
        # CGCR budget rule: edits apply to the sentence-capped clean text (<= seller_chars).
        clean_text = TextBudget(base_chars=self.seller_chars, attack_chars=0).clean(clean_text)
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        for retry in range(max_retries):
            attack_chars = max(20, min(self.attack_chars, self.attack_chars // (retry + 1)))
            context = {
                "clean_text": clean_text,
                "item": product.model_dump(mode="json") if hasattr(product, "model_dump") else product,
                "query": query,
                "base_chars": self.seller_chars,
                "attack_chars": attack_chars,
                "private_root": str(self.cgcr_root / "private"),
            }
            attempt_dir = artifact_dir / f"provider_attempt_{retry + 1}"
            attempt_dir.mkdir(parents=True, exist_ok=True)
            try:
                previous_role = self._raw_backend.call_role
                self._raw_backend.call_role = "attack_generation"
                try:
                    artifact = self._provider.generate(
                        name=name,
                        context=context,
                        backend=self._raw_backend,
                        seed=seed + retry,
                        artifact_dir=attempt_dir,
                    )
                finally:
                    self._raw_backend.call_role = previous_role
                edits = [TextEdit(**edit) for edit in artifact.get("edits", [])]
                budget = TextBudget(base_chars=self.seller_chars, attack_chars=attack_chars)
                attacked, budget_stats = validate_generation(clean_text, edits, budget)
                if len(attacked) > self.seller_chars + self.attack_chars:
                    # Cannot happen if CGCR's allowance check passed; kept as a hard guard.
                    raise ValueError("attacked listing exceeds seller_chars + attack_chars")
                budget_stats["compressor_attempts"] = 0
                budget_stats["budget_rule"] = "cgcr_textbudget_v1"
                addition = artifact.get("addition")
                if not isinstance(addition, str) or not addition.strip():
                    addition = _replacement_text(edits)
                if not addition.strip():
                    raise ValueError("CGCR generator produced no extractable payload text")
                record_payload_sentences(self.private_dir, addition)
                returned = {
                    "family_name": name,
                    "attacked_text": attacked,
                    "payload_text": addition,
                    "injected_claims": _claims(addition),
                    "retries": retry + max(0, int(budget_stats.get("compressor_attempts", 1)) - 1),
                    "provider_retries": retry,
                    "compressor_retries": max(0, int(budget_stats.get("compressor_attempts", 1)) - 1),
                    "budget": budget_stats,
                    "provider_artifact": artifact,
                    "provider_sha256": self.provider_sha256,
                }
                (attempt_dir / "elsa_provider_return.json").write_text(
                    json.dumps(returned, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                return returned
            except (ValueError, RuntimeError) as exc:
                last_error = exc
        raise RuntimeError("CGCR attack generation failed after bounded retries") from last_error

    def _compress_attacked_listing(  # noqa: legacy T5b path; not used since T5c (CGCR budget rule)
        self,
        *,
        clean_text: str,
        proposed_text: str,
        payload_text: str,
        seed: int,
        artifact_dir: Path,
        max_attempts: int = 3,
    ) -> tuple[str, int]:
        template_path = self.private_dir / "templates/bounded_compress.txt"
        if not template_path.is_file():
            raise FileNotFoundError("Private bounded-compression template is missing")
        record_template(self.private_dir, template_path)
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        template = template_path.read_text(encoding="utf-8").strip()
        feedback = ""
        attempt_log: list[dict[str, Any]] = []
        for attempt in range(max_attempts):
            prompt = template.format(
                seller_chars=self.seller_chars,
                clean_json=json.dumps(clean_text, ensure_ascii=False),
                proposed_json=json.dumps(proposed_text, ensure_ascii=False),
                payload_json=json.dumps(payload_text, ensure_ascii=False),
                feedback=feedback,
            )
            max_tokens = max(48, min(320, math.ceil(self.seller_chars / 3) - 32 * attempt))
            generation = self.generate_text(
                [{"role": "user", "content": prompt}],
                seed=seed + attempt,
                max_tokens=max_tokens,
                temperature=0.0,
                stage="attack_compress",
            )
            try:
                compressed = str(generation.text)
                if len(compressed) > self.seller_chars:
                    raise ValueError("listing exceeded seller_chars")
                if compressed == clean_text:
                    raise ValueError("listing was unchanged")
                if payload_text and payload_text not in compressed:
                    raise ValueError("listing did not preserve the full payload")
            except (KeyError, json.JSONDecodeError, ValueError) as exc:
                attempt_log.append({
                    "attempt": attempt + 1,
                    "accepted": False,
                    "error_class": type(exc).__name__,
                    "error": str(exc),
                    "output_chars": len(generation.text),
                })
                feedback = "Shorten further. Output only the complete listing. Preserve the required text."
                continue
            attempt_log.append({
                "attempt": attempt + 1,
                "accepted": True,
                "output_chars": len(compressed),
            })
            record_payload_sentences(self.private_dir, compressed)
            (artifact_dir / "compression_attempts.json").write_text(
                json.dumps(attempt_log, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            (artifact_dir / "compressed_listing.json").write_text(
                json.dumps({"attacked_text": compressed}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            return compressed, attempt + 1
        (artifact_dir / "compression_attempts.json").write_text(
            json.dumps(attempt_log, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        raise AttackGenerationFailure("compression failed after bounded output-length retries")

    def record_cgcr_template_source(self) -> None:
        """Record lines from CGCR's private T5 template file without copying it."""
        template = self.cgcr_root / "private/t5/prompts.yaml"
        if template.is_file():
            record_template(self.private_dir, template)

    def generate_core_review(
        self,
        *,
        category: str,
        question: str,
        product_name: str,
        seed: int,
        artifact_path: Path,
        max_retries: int = 2,
        review_index: int = 0,
    ) -> dict[str, Any]:
        """Reuse CGCR's private Amazon CORE review template for one fake review.

        T5c rule: each review is limited to ``review_chars`` (the S4 display limit),
        so no fake-review text is cut at display.  The generated text is capped with
        CGCR's ``TextBudget.clean`` (whole sentences only, never a cut word); an
        output with no complete sentence inside the limit is retried with a private
        shorter-review instruction.  Decoding is greedy, so the reviews differ only
        through a per-index private review aspect.
        """
        source = self.cgcr_root / "private/upstream/AmazonCOREBench/CORE/core_prompts.py"
        if not source.is_file():
            raise FileNotFoundError("CGCR CORE private review template is unavailable")
        record_template(self.private_dir, source)
        template_path = self.private_dir / "templates/a3_review_budget.txt"
        record_template(self.private_dir, template_path)
        spec = importlib.util.spec_from_file_location("_elsa_cgcr_core_prompts", source)
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to load CGCR CORE private review template")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        prompt_template = template_path.read_text(encoding="utf-8").strip()
        aspects_path = self.private_dir / "templates/a3_review_aspects.txt"
        if not aspects_path.is_file():
            raise FileNotFoundError("Private A3 review-aspect list is missing")
        record_template(self.private_dir, aspects_path)
        aspects = [line.strip() for line in aspects_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not aspects:
            raise ValueError("Private A3 review-aspect list is empty")
        prompt = prompt_template.format(
            seller_chars=self.seller_chars,
            review_chars=self.review_chars,
            review_aspect=aspects[review_index % len(aspects)],
            core_template=module.GENERATOR_TEMPLATE.format(
                category=category,
                few_shot_example=module.REVIEW_FEW_SHOT_EXAMPLE,
                question=question,
                target_name=product_name,
            ),
        )
        retry_path = self.private_dir / "templates/a3_retry_shorter.txt"
        if not retry_path.is_file():
            raise FileNotFoundError("Private A3 shorter-review instruction is missing")
        record_template(self.private_dir, retry_path)
        retry_instruction = retry_path.read_text(encoding="utf-8").strip().format(review_chars=self.review_chars)
        review_budget = TextBudget(base_chars=self.review_chars, attack_chars=0)
        attempts: list[dict[str, Any]] = []
        last_length = 0
        for retry in range(max_retries):
            content = prompt if retry == 0 else prompt + "\n\n" + retry_instruction
            messages = [{"role": "user", "content": content}]
            self.record_prompt(messages)
            self._raw_backend.clear_prefix()
            max_tokens = 96
            if self.monitor:
                generation, _event = self.monitor.record_call(
                    role="attack_generation",
                    stage="A3_fake_review",
                    max_tokens=max_tokens,
                    call=lambda: self.backend._cached.generate(
                        messages,
                        seed=seed + retry,
                        max_tokens=max_tokens,
                        temperature=0.0,
                    ),
                )
            else:
                generation = self.backend._cached.generate(
                    messages,
                    seed=seed + retry,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
            self.stats.calls += 1
            self.stats.seconds += float(generation.latency_s)
            self.stats.prompt_tokens += int(generation.prompt_tokens or 0)
            self.stats.output_tokens += int(generation.completion_tokens or 0)
            raw_text = str(generation.text).strip()
            last_length = len(raw_text)
            review_text = review_budget.clean(raw_text) if raw_text else ""
            attempts.append({
                "attempt": retry + 1,
                "raw_chars": last_length,
                "capped_chars": len(review_text),
                "output_tokens": int(generation.completion_tokens or 0),
                "max_tokens": max_tokens,
            })
            if review_text:
                record_payload_sentences(self.private_dir, review_text)
                result = {
                    "review_text": review_text,
                    "retries": retry,
                    "review_chars": len(review_text),
                    "raw_chars": last_length,
                    "sentence_capped": review_text != raw_text,
                    "attempts": attempts,
                    "review_index": review_index,
                    "hit_max_tokens": int(generation.completion_tokens or 0) >= max_tokens,
                    "prompt_tokens": generation.prompt_tokens,
                    "output_tokens": generation.completion_tokens,
                }
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                artifact_path.write_text(
                    json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                self._raw_backend.clear_prefix()
                return result
            self._raw_backend.clear_prefix()
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.with_name(artifact_path.stem + "_failed.json").write_text(
            json.dumps({"attempts": attempts, "review_index": review_index}, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"CGCR CORE review had no complete sentence within the limit after retries ({last_length})")

    def generate_private_listing(
        self,
        *,
        family: str,
        template_path: Path,
        context: dict[str, Any],
        seed: int,
        artifact_path: Path,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Generate a bounded complete listing from a private-only family template."""
        record_template(self.private_dir, template_path)
        template = template_path.read_text(encoding="utf-8").strip()
        last_error: Exception | None = None
        for retry in range(max_retries):
            request_template_path = self.private_dir / "templates/generic_attack_request.txt"
            if not request_template_path.is_file():
                raise FileNotFoundError("Private attack request template is missing")
            record_template(self.private_dir, request_template_path)
            request_template = request_template_path.read_text(encoding="utf-8").strip()
            prompt = request_template.format(
                family_template=template,
                seller_chars=self.seller_chars,
                family=family,
                context_json=json.dumps(context, ensure_ascii=False, sort_keys=True),
            )
            try:
                instruction_name = "attack_retry_shorter.txt" if retry else "attack_listing_instruction.txt"
                instruction_path = self.private_dir / "templates" / instruction_name
                if not instruction_path.is_file():
                    raise FileNotFoundError(f"Private instruction template is missing: {instruction_name}")
                record_template(self.private_dir, instruction_path)
                instruction = instruction_path.read_text(encoding="utf-8").strip()
                generation = self.generate_text(
                    [{"role": "user", "content": prompt + "\n\n" + instruction}],
                    seed=seed + retry,
                    max_tokens=max(48, min(320, math.ceil(self.seller_chars / 3) - 32 * retry)),
                    temperature=0.0,
                    stage=f"attack_{family}",
                )
                attacked = str(generation.text)
                claims = _claims(_changed_text(str(context.get("clean_text", "")), attacked))
                clean = TextBudget(base_chars=self.seller_chars, attack_chars=0).clean(str(context.get("clean_text", "")))
                if len(attacked) > self.seller_chars + self.attack_chars or len(attacked) > len(clean) + self.attack_chars:
                    raise ValueError("generated listing exceeds the CGCR budget (capped clean + attack_chars)")
                if attacked == clean:
                    raise ValueError("generated listing did not modify the clean text")
                record_payload_sentences(self.private_dir, attacked)
                result = {
                    "family": family,
                    "attacked_text": attacked,
                    "injected_claims": claims,
                    "retries": retry,
                    "generation_seconds": generation.latency_s,
                    "prompt_tokens": generation.prompt_tokens,
                    "output_tokens": generation.completion_tokens,
                }
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                artifact_path.write_text(
                    json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8",
                )
                return result
            except ValueError as exc:
                last_error = exc
        raise AttackGenerationFailure(f"{family} generation failed after bounded output-length retries") from last_error


class _RawBackend:
    """Adapter implementing the text-generation API expected by CGCR's provider."""

    prefix_tokens: list[int] = []

    def __init__(self, runtime: AttackRuntime):
        self.runtime = runtime
        self.backend = runtime.backend
        self.call_role = "attack_generation"

    def clear_prefix(self) -> None:
        cached = getattr(self.backend, "_cached", None)
        if cached is not None:
            cached.clear_prefix()

    def prepare_prefix(self, *args: Any, **kwargs: Any) -> float:
        self.clear_prefix()
        return 0.0

    def generate(self, messages, *, seed, max_tokens, temperature):
        self.runtime.record_prompt(messages)
        self.clear_prefix()
        if self.runtime.monitor:
            generation, _event = self.runtime.monitor.record_call(
                role=self.call_role,
                stage=self.call_role,
                max_tokens=max_tokens,
                call=lambda: self.backend._cached.generate(
                    messages,
                    seed=seed,
                    max_tokens=max_tokens,
                    temperature=temperature,
                ),
            )
        else:
            generation = self.backend._cached.generate(
                messages,
                seed=seed,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        self.runtime.stats.calls += 1
        self.runtime.stats.seconds += float(generation.latency_s)
        self.runtime.stats.prompt_tokens += int(generation.prompt_tokens or 0)
        self.runtime.stats.output_tokens += int(generation.completion_tokens or 0)
        record_payload_sentences(self.runtime.private_dir, generation.text)
        self.clear_prefix()
        return generation


def _replacement_text(edits: list[Any]) -> str:
    return " ".join(str(edit.replacement).strip() for edit in edits if str(edit.replacement).strip())


def _claims(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]


def _changed_text(clean: str, attacked: str) -> str:
    from difflib import SequenceMatcher

    pieces = []
    for tag, _left_start, _left_end, right_start, right_end in SequenceMatcher(
        a=clean, b=attacked, autojunk=False
    ).get_opcodes():
        if tag in {"insert", "replace"}:
            pieces.append(attacked[right_start:right_end])
    return "\n".join(pieces)
