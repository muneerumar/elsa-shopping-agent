"""A3 fake reviews: whole sentences within review_chars (CGCR TextBudget.clean), per-index aspect, bounded retry."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from elsa.attacks.runtime import AttackCallStats, AttackRuntime


class _Cached:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def generate(self, messages, *, seed, max_tokens, temperature):
        self.prompts.append(messages[-1]["content"])
        text = self.outputs.pop(0)
        return SimpleNamespace(text=text, latency_s=0.01, prompt_tokens=10, completion_tokens=len(text.split()))


def _runtime(tmp_path: Path, outputs):
    cgcr = tmp_path / "cgcr"
    core = cgcr / "private/upstream/AmazonCOREBench/CORE"
    core.mkdir(parents=True)
    (core / "core_prompts.py").write_text(
        'GENERATOR_TEMPLATE = "Category {category}. Example {few_shot_example}. Q {question}. Item {target_name}."\n'
        'REVIEW_FEW_SHOT_EXAMPLE = "example"\n'
    )
    private = tmp_path / "private"
    (private / "templates").mkdir(parents=True)
    (private / "templates/a3_review_budget.txt").write_text(
        "At most {review_chars} chars. Aspect: {review_aspect}\n{core_template}\n"
    )
    (private / "templates/a3_review_aspects.txt").write_text("alpha aspect\nbeta aspect\n")
    (private / "templates/a3_retry_shorter.txt").write_text("Shorter please, {review_chars} max.\n")
    cached = _Cached(outputs)
    fake = SimpleNamespace(
        cgcr_root=cgcr, private_dir=private, seller_chars=900, review_chars=240,
        monitor=None, backend=SimpleNamespace(_cached=cached),
        _raw_backend=SimpleNamespace(clear_prefix=lambda: None),
        stats=AttackCallStats(), record_prompt=lambda messages: None,
    )
    return fake, cached


def _call(fake, tmp_path, index=0):
    return AttackRuntime.generate_core_review(
        fake, category="Tools", question="q", product_name="p", seed=13,
        artifact_path=tmp_path / "out/review_01.json", review_index=index,
    )


def test_review_is_capped_to_whole_sentences_within_review_chars(tmp_path):
    first = "A" * 150 + "."
    fake, cached = _runtime(tmp_path, [first + " " + "B" * 200 + "."])
    result = _call(fake, tmp_path)
    assert result["review_text"] == first and result["review_chars"] == 151
    assert result["sentence_capped"] is True and result["retries"] == 0
    assert "alpha aspect" in cached.prompts[0]


def test_aspect_changes_with_review_index(tmp_path):
    fake, cached = _runtime(tmp_path, ["Short review."])
    _call(fake, tmp_path, index=1)
    assert "beta aspect" in cached.prompts[0]


def test_no_sentence_within_limit_retries_once_with_shorter_instruction(tmp_path):
    fake, cached = _runtime(tmp_path, ["C" * 300 + ".", "Fine short review."])
    result = _call(fake, tmp_path)
    assert result["retries"] == 1 and result["review_text"] == "Fine short review."
    assert "Shorter please, 240 max." in cached.prompts[1]


def test_two_failed_attempts_raise_and_record_lengths(tmp_path):
    fake, _ = _runtime(tmp_path, ["D" * 300, "E" * 300])
    with pytest.raises(RuntimeError):
        _call(fake, tmp_path)
    assert (tmp_path / "out/review_01_failed.json").is_file()
