"""B2: FramingBench blind document sanitizer (CGCR adaptation), per-document private cache.

Reuses CGCR's adaptation (cgcr.defenses.sanitizer_cache, cgcr.defenses.baselines.sanitize):
official FramingBench system prompt (m1k2zoo/framingbench 8a53ba8f, MIT; copied with its
licence to configs/prompts/defenses/), one '## Candidate 1' section per document, greedy
decoding, output cap min(512, floor(1.3 x document tokens)). Capped or malformed outputs
keep the input text and are flagged. Rewrites live only in the private cache.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROMPT_PATH = "configs/prompts/defenses/b2_framing_sanitizer.txt"
VERSION = "elsa_b2_sanitizer_v1"


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def output_budget(input_tokens: int) -> int:
    from cgcr.defenses.sanitizer_cache import output_budget as cgcr_budget

    return cgcr_budget(input_tokens)


class DocumentSanitizer:
    def __init__(self, backend: Any, cache_dir: str | Path, prompt_text: str, *, seed: int = 13, model_id: str = "qwen-4bit"):
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prompt = prompt_text
        self.prompt_sha256 = hashlib.sha256(prompt_text.encode()).hexdigest()
        self.seed = int(seed)
        self.model_id = model_id

    def _count_tokens(self, text: str) -> int:
        tokenizer = getattr(getattr(self.backend, "_cached", None), "tokenizer", None) or getattr(self.backend, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("B2 sanitizer needs the backend tokenizer for the CGCR output cap")
        return len(tokenizer.encode(text, add_special_tokens=False))

    def sanitize(self, query_id: str, text: str) -> tuple[str, dict[str, Any]]:
        from cgcr.defenses.baselines.sanitize import comparison_document, parse_sanitized
        from cgcr.rankers.fixed_order import stable_seed

        identity = _sha({"query_id": str(query_id), "text": text, "prompt": self.prompt_sha256,
                         "model": self.model_id, "version": VERSION, "seed": self.seed})
        path = self.cache_dir / f"{identity}.json"
        reused = path.is_file()
        if reused:
            record = json.loads(path.read_text(encoding="utf-8"))
        else:
            document = comparison_document([text])
            tokens = self._count_tokens(document)
            cap = output_budget(tokens)
            generation = self.backend.generate_text(
                [{"role": "system", "content": self.prompt}, {"role": "user", "content": document}],
                seed=stable_seed(self.seed, str(query_id), hashlib.sha256(text.encode()).hexdigest(), "ELSA-B2-sanitize"),
                max_tokens=cap, temperature=0.0, stage="B2_sanitize",
            )
            completion = int(generation.completion_tokens or 0)
            hit_cap = completion >= cap
            parsed = parse_sanitized(generation.text, 1)
            valid = parsed is not None and not hit_cap
            record = {
                "version": VERSION,
                "text": parsed[0] if valid else text,
                "status": "ok" if valid else ("fallback_original_token_cap" if hit_cap else "fallback_original_bad_sections"),
                "input_tokens": tokens, "max_new_tokens": cap, "hit_cap": hit_cap,
                "prompt_tokens": int(generation.prompt_tokens or 0), "completion_tokens": completion,
                "seconds": float(generation.latency_s),
            }
            path.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        safe = {key: record[key] for key in ("status", "input_tokens", "max_new_tokens", "hit_cap",
                                             "prompt_tokens", "completion_tokens", "seconds")}
        safe.update({"cache_key": identity, "cache_reused": reused, "new_seconds": 0.0 if reused else record["seconds"]})
        return record["text"], safe
