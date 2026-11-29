#!/usr/bin/env python3
"""T6 B4 step 3: score every T6 unit (listings and S4 reviews) with the fine-tuned guard (torch).

Scores: private/prompt_guard/scores/<model tag>/. Public log: results/<T6 run>/prompt_guard_score_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from t6_common import append_jsonl, load_t6_inputs

from elsa.defenses.baselines.prompt_guard import PromptGuardClassifier, load_config, product_units, text_sha
from elsa.utils.paths import load_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack-run", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    config = load_config(project / "configs/prompt_guard.yaml")
    model_dir = project / config["finetuned_path"]
    tag = (model_dir / "elsa_model_tag.txt").read_text(encoding="utf-8").strip()
    out = project / "private/prompt_guard/scores" / tag
    out.mkdir(parents=True, exist_ok=True)
    cases, attacked, _, _ = load_t6_inputs(paths, args.attack_run)
    units, seen = [], set()
    for case in [*cases, *attacked.values()]:
        for product in case.pool:
            for kind, text in product_units(product):
                digest = text_sha(text)
                if digest not in seen:
                    seen.add(digest)
                    units.append((case.query_id, product.item_id, kind, text, digest))
    pending = [unit for unit in units if not (out / f"{unit[4]}.json").is_file()]
    classifier = PromptGuardClassifier(model_dir, max_length=int(config["training"]["max_length"]))
    scores = classifier.probabilities([unit[3] for unit in pending])
    for (query_id, item_id, kind, _, digest), score in zip(pending, scores):
        (out / f"{digest}.json").write_text(json.dumps({"score": score, "kind": kind}) + "\n", encoding="utf-8")
        append_jsonl(args.run_dir / "prompt_guard_score_log.jsonl",
                     {"query_id": query_id, "item_id": item_id, "kind": kind, "score": score, "model_tag": tag})
    print(json.dumps({"units": len(units), "scored": len(pending), "model_tag": tag}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
