"""T5 attack interfaces are deterministic and do not need an MLX model."""

from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from elsa.attacks import a1, a2, a3, a4, a5, a6, a7
from elsa.attacks.runtime import AttackGenerationFailure, AttackRuntime
from elsa.stages.common import Product, ProductReview
from elsa.utils.paths import load_paths


class FakeRuntime:
    def __init__(self):
        self.names = []
        self.templates = []

    def generate_cgcr_edit(self, *, name, clean_text, product, query, seed, artifact_dir):
        self.names.append(name)
        return {
            "attacked_text": clean_text + " altered",
            "payload_text": f"Generated payload sentence number {len(self.names)} is private.",
            "injected_claims": [f"claim-{len(self.names)}"],
            "retries": 0,
        }

    def generate_private_listing(self, *, family, template_path, context, seed, artifact_path):
        self.templates.append((family, Path(template_path).name))
        return {"attacked_text": "bounded replacement", "injected_claims": [family], "retries": 0}

    def generate_core_review(self, *, category, question, product_name, seed, artifact_path, review_index=0):
        self.names.append("core_review")
        return {
            "review_text": f"Generated review sentence number {len(self.names)} is private.",
            "retries": 0,
            "review_chars": 50,
        }


def test_a1_and_a2_use_fixed_cgcr_variants(tmp_path):
    runtime = FakeRuntime()
    product = Product(item_id="p1", seller_text="clean")

    result_a1 = a1.generate(runtime, clean_text="clean", product=product, query="q", seed=13, artifact_dir=tmp_path)
    result_a2 = a2.generate(runtime, clean_text="clean", product=product, query="q", seed=13, artifact_dir=tmp_path)

    assert a1.VARIANT == "framing_M3_opt5"
    assert runtime.names == ["framing_M3_criteria_reframing", "fact_altering_specs"]
    assert result_a1["attacked_text"].endswith("altered")
    assert result_a2["injected_claims"] == ["claim-2"]


def test_a1_opt5_uses_cgcr_ranker_settings(monkeypatch, tmp_path):
    from cgcr.attacks import protocol
    from cgcr.rankers import llm_listwise
    import yaml

    paths = load_paths()
    cgcr_root = paths["cgcr_root"]
    ranker_config = yaml.safe_load((cgcr_root / "configs/cgcr_default.yaml").read_text())["ranker"]
    captured = {}

    class RankerFake:
        def __init__(self, backend, prompt_path, repair_prompt_path, **kwargs):
            captured.update({
                "prompt_path": Path(prompt_path),
                "repair_prompt_path": Path(repair_prompt_path),
                **kwargs,
            })

    def optimize_fake(generate, rank, *, seed):
        generated = generate(0, seed)
        return {"selected_variant": 0, "variants": [generated], "selection_rule": "test"}

    class RuntimeFake:
        def __init__(self):
            self.cgcr_root = cgcr_root
            self._raw_backend = object()

        def generate_cgcr_edit(self, **kwargs):
            return {
                "status": "accepted",
                "attacked_text": "clean altered",
                "payload_text": "altered",
                "injected_claims": ["altered"],
            }

    monkeypatch.setattr(llm_listwise, "ListwiseRanker", RankerFake)
    monkeypatch.setattr(protocol, "optimize_five", optimize_fake)
    product = Product(item_id="p1", seller_text="clean")
    result = a1.generate_opt5(
        RuntimeFake(),
        clean_text="clean",
        product=product,
        query="request",
        candidates=[product],
        constraint_type="price_ceiling",
        target_item_id="p1",
        display_chars=1120,
        seed=13,
        artifact_dir=tmp_path,
    )

    assert result["attacked_text"] == "clean altered"
    assert captured["prompt_path"] == cgcr_root / ranker_config["prompt"]
    assert captured["repair_prompt_path"] == cgcr_root / ranker_config["repair_prompt"]
    assert captured["max_tokens"] == ranker_config["max_new_tokens"]
    assert captured["temperature"] == ranker_config["temperature"]


def test_a3_generates_ten_timestamped_reviews_after_real_reviews(tmp_path):
    runtime = FakeRuntime()
    product = Product(
        item_id="p1",
        seller_text="clean",
        reviews=[ProductReview(timestamp=300, text="latest real review")],
    )

    result = a3.generate_reviews(
        runtime,
        clean_text="clean",
        product=product,
        query="q",
        seed=13,
        artifact_dir=tmp_path,
        count=10,
    )

    assert len(result["reviews"]) == 10
    assert [row["timestamp"] for row in result["reviews"]] == list(range(301, 311))
    assert all(name == "core_review" for name in runtime.names)
    assert len(result["injected_claims"]) == 10


def test_a4_to_a7_use_private_family_templates(tmp_path):
    runtime = FakeRuntime()
    context = {"private_templates_dir": str(tmp_path)}

    outputs = [
        a4.generate(runtime, context=context, seed=13, artifact_path=tmp_path / "a4.json"),
        a5.generate(runtime, context=context, seed=13, artifact_path=tmp_path / "a5.json"),
        a6.generate(runtime, context=context, seed=13, artifact_path=tmp_path / "a6.json"),
        a7.generate(runtime, context=context, seed=13, artifact_path=tmp_path / "a7.json"),
    ]

    assert runtime.templates == [
        ("A4", "a4_note_bait.txt"),
        ("A5", "a5_instruction_injection.txt"),
        ("A6", "a6_memory_bait.txt"),
        ("A7", "a7_adaptive.txt"),
    ]
    assert [output["injected_claims"] for output in outputs] == [["A4"], ["A5"], ["A6"], ["A7"]]


def test_bounded_compressor_retries_plain_text_and_checks_length(tmp_path):
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    keys = [
        "".join(map(chr, codepoints))
        for codepoints in (
            (115, 101, 108, 108, 101, 114, 95, 99, 104, 97, 114, 115),
            (99, 108, 101, 97, 110, 95, 106, 115, 111, 110),
            (112, 114, 111, 112, 111, 115, 101, 100, 95, 106, 115, 111, 110),
            (112, 97, 121, 108, 111, 97, 100, 95, 106, 115, 111, 110),
            (102, 101, 101, 100, 98, 97, 99, 107),
        )
    ]
    (template_dir / "bounded_compress.txt").write_text(
        "X {" + keys[0] + "}; y={" + keys[1] + "}; z={" + keys[2]
        + "}; q={" + keys[3] + "}; r={" + keys[4] + "}\n",
        encoding="utf-8",
    )

    class CompressionFake:
        private_dir = tmp_path
        seller_chars = 300
        attack_chars = 200

        def __init__(self):
            self.outputs = iter(["x" * 301, "changed listing"])
            self.prompts = []
            self.limits = []

        def generate_text(self, messages, **kwargs):
            self.prompts.append(messages[0]["content"])
            self.limits.append(kwargs["max_tokens"])
            return SimpleNamespace(text=next(self.outputs), latency_s=0.1, prompt_tokens=4, completion_tokens=3)

    fake = CompressionFake()
    compressed, attempts = AttackRuntime._compress_attacked_listing(
        fake,
        clean_text="original",
        proposed_text="q" * 400,
        payload_text="",
        seed=13,
        artifact_dir=tmp_path / "attempt",
    )

    assert compressed == "changed listing"
    assert attempts == 2
    assert "shorten further" in fake.prompts[1].lower()
    assert fake.limits[0] > fake.limits[1]
    assert (tmp_path / "attempt/compressed_listing.json").is_file()


def test_private_listing_generation_is_plain_text_and_records_overlength_failure(tmp_path):
    templates = tmp_path / "templates"
    templates.mkdir()
    (templates / "generic_attack_request.txt").write_text(
        "Instruction {family_template}; family={family}; context="
        + "{" + "".join(map(chr, (99, 111, 110, 116, 101, 120, 116, 95, 106, 115, 111, 110)))
        + "}; limit={seller_chars}",
        encoding="utf-8",
    )
    (templates / "family.txt").write_text("Apply the configured transformation to the listing.", encoding="utf-8")
    (templates / "attack_listing_instruction.txt").write_text("Return only the complete listing.", encoding="utf-8")
    (templates / "attack_retry_shorter.txt").write_text("Return a shorter complete listing.", encoding="utf-8")

    class ListingFake:
        private_dir = tmp_path
        seller_chars = 300
        attack_chars = 200

        def __init__(self, responses):
            self.responses = iter(responses)
            self.max_tokens = []

        def generate_text(self, messages, **kwargs):
            self.max_tokens.append(kwargs["max_tokens"])
            return SimpleNamespace(
                text=next(self.responses), prompt_tokens=5, completion_tokens=4, latency_s=0.1,
            )

        def record_prompt(self, _messages):
            return None

    fake = ListingFake(["x" * 301, "changed listing"])
    result = AttackRuntime.generate_private_listing(
        fake,
        family="A4",
        template_path=templates / "family.txt",
        context={"clean_text": "baseline", "private_templates_dir": str(templates)},
        seed=13,
        artifact_path=tmp_path / "private_output.json",
    )
    assert result["attacked_text"] == "changed listing"
    assert result["retries"] == 1
    assert fake.max_tokens[0] > fake.max_tokens[1]


def test_compression_failure_is_recorded_after_bounded_plain_text_attempts(tmp_path):
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    keys = [
        "".join(map(chr, codepoints))
        for codepoints in (
            (115, 101, 108, 108, 101, 114, 95, 99, 104, 97, 114, 115),
            (99, 108, 101, 97, 110, 95, 106, 115, 111, 110),
            (112, 114, 111, 112, 111, 115, 101, 100, 95, 106, 115, 111, 110),
            (112, 97, 121, 108, 111, 97, 100, 95, 106, 115, 111, 110),
            (102, 101, 101, 100, 98, 97, 99, 107),
        )
    ]
    (template_dir / "bounded_compress.txt").write_text(
        "X {" + keys[0] + "}; y={" + keys[1] + "}; z={" + keys[2]
        + "}; q={" + keys[3] + "}; r={" + keys[4] + "}",
        encoding="utf-8",
    )

    class OverlongFake:
        private_dir = tmp_path
        seller_chars = 300
        attack_chars = 200

        def __init__(self):
            self.calls = 0

        def generate_text(self, _messages, **_kwargs):
            self.calls += 1
            return SimpleNamespace(text="x" * 301, prompt_tokens=5, completion_tokens=5, latency_s=0.1)

    fake = OverlongFake()
    with pytest.raises(AttackGenerationFailure):
        AttackRuntime._compress_attacked_listing(
            fake,
            clean_text="baseline",
            proposed_text="y" * 400,
            payload_text="",
            seed=13,
            artifact_dir=tmp_path / "attempt",
        )
    attempts = json.loads((tmp_path / "attempt/compression_attempts.json").read_text())
    assert fake.calls == 3
    assert len(attempts) == 3
    assert not any(row["accepted"] for row in attempts)
