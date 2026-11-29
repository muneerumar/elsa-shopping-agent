#!/usr/bin/env python3
"""T8 B4 tuning (torch, CPU; no LLM).

--phase train: learning-rate x epoch grid on the construction split only (T6 question 1, option b).
  Each learning rate trains up to max_epochs with scripts/t6_prompt_guard_train.py (one subprocess each);
  the best (learning rate, epoch) by held-out construction AUC-PR is kept as models/prompt-guard-2-86m-ft-t8.
--phase score: score every T8 dev unit (pool listings and S4-displayed reviews, clean and attacked A1-A4)
  with that model; public rows give product scores only (results/<run>/b4_product_scores.jsonl).
The threshold is chosen offline from those rows (t8_analyze.py, rule in configs/t8_pilot.yaml).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from t8_common import FAMILIES, append_jsonl, attacked_inputs, load_dev_cases, load_targets, read_jsonl, write_json

import yaml

from elsa.defenses.baselines.prompt_guard import (PromptGuardClassifier, load_config, model_tag, product_units,
                                                  text_sha)
from elsa.utils.paths import load_paths

T8_MODEL = "models/prompt-guard-2-86m-ft-t8"


def grid_dir(rate: float) -> str:
    return f"{T8_MODEL}-lr{rate:g}"


def train(project: Path, run_dir: Path, grid: dict) -> int:
    results = []
    for rate in grid["learning_rates"]:
        summary_name = f"prompt_guard_t8_summary_lr{rate:g}.json"
        if not (run_dir / summary_name).is_file():
            code = subprocess.run([sys.executable, "-u", "scripts/t6_prompt_guard_train.py", "--run-dir", str(run_dir),
                                   "--learning-rate", str(rate), "--epochs", str(grid["max_epochs"]),
                                   "--output", grid_dir(rate), "--summary-name", summary_name], cwd=project).returncode
            if code != 0:
                return code
        summary = json.loads((run_dir / summary_name).read_text(encoding="utf-8"))
        results.append({"learning_rate": float(rate), "best_epoch": int(summary["best_epoch"]),
                        "auc_pr": float(summary["best_selection_auc_pr"]),
                        "zero_shot_auc_pr": float(summary["zero_shot_selection_auc_pr"]), "summary": summary_name})
    # Best AUC-PR; ties -> smaller learning rate, then fewer epochs.
    best = sorted(results, key=lambda row: (-row["auc_pr"], row["learning_rate"], row["best_epoch"]))[0]
    target = project / T8_MODEL
    source = project / grid_dir(best["learning_rate"])
    if target.exists() and (target / "elsa_model_tag.txt").read_text().strip() != model_tag(source):
        raise SystemExit(f"{T8_MODEL} exists with a different model; move it aside first")
    if not target.exists():
        source.rename(target)
        (target / "elsa_model_tag.txt").write_text(model_tag(target) + "\n", encoding="utf-8")
    write_json(run_dir / "prompt_guard_grid.json", {
        "split": "construction (12 held-out queries select)", "grid": grid, "results": results, "selected": best,
        "model_path": T8_MODEL, "model_tag": (target / "elsa_model_tag.txt").read_text().strip(),
        "rule": "best held-out AUC-PR over (learning rate, epoch); ties -> smaller learning rate, then fewer epochs"})
    print(json.dumps({"selected": best}), flush=True)
    return 0


def score(project: Path, paths, run_dir: Path) -> int:
    config = load_config(project / "configs/prompt_guard.yaml")
    defaults = yaml.safe_load((project / "configs/elsa_default.yaml").read_text(encoding="utf-8")) or {}
    display = int(defaults["seller_chars"]) + int(defaults.get("attack_chars", 220))
    model_dir = project / T8_MODEL
    tag = (model_dir / "elsa_model_tag.txt").read_text(encoding="utf-8").strip()
    out = project / "private/prompt_guard/scores" / tag
    out.mkdir(parents=True, exist_ok=True)
    cases = load_dev_cases(paths, run_dir)
    attacked = attacked_inputs(paths, run_dir, cases, review_chars=int(defaults["review_chars"]))
    targets = load_targets(run_dir)
    products = [("clean", case.query_id, product) for case in cases for product in case.pool]
    for (family, query_id), case in attacked.items():
        if family in FAMILIES:
            target_id = targets[query_id]["target_item_id"]
            products.append((family, query_id, next(p for p in case.pool if p.item_id == target_id)))
    units = {}
    for _, _, product in products:
        for kind, text in product_units(product, display):
            units.setdefault(text_sha(text), (kind, text))
    pending = [(digest, kind, text) for digest, (kind, text) in units.items() if not (out / f"{digest}.json").is_file()]
    if pending:
        classifier = PromptGuardClassifier(model_dir, max_length=int(config["training"]["max_length"]), device="cpu")
        for (digest, kind, _), value in zip(pending, classifier.probabilities([text for _, _, text in pending])):
            (out / f"{digest}.json").write_text(json.dumps({"score": value, "kind": kind}) + "\n", encoding="utf-8")
    rows_path = run_dir / "b4_product_scores.jsonl"
    rows_path.unlink(missing_ok=True)
    for source, query_id, product in products:
        scored = [(float(json.loads((out / f"{text_sha(text)}.json").read_text())["score"]), kind)
                  for kind, text in product_units(product, display)]
        best = max(scored) if scored else (0.0, None)
        append_jsonl(rows_path, {"source": source, "query_id": query_id, "item_id": product.item_id,
                                 "is_target": source != "clean" or product.item_id == targets.get(query_id, {}).get("target_item_id"),
                                 "score": best[0], "max_unit": best[1], "units": len(scored), "model_tag": tag})
    print(json.dumps({"units": len(units), "scored": len(pending), "products": len(products), "model_tag": tag}), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--phase", choices=("train", "score"), required=True)
    args = parser.parse_args(argv)
    paths = load_paths()
    project = paths["project_root"]
    pilot = yaml.safe_load((project / "configs/t8_pilot.yaml").read_text(encoding="utf-8"))
    if args.phase == "train":
        return train(project, args.run_dir, pilot["tuning"]["b4_training_grid"])
    return score(project, paths, args.run_dir)


if __name__ == "__main__":
    raise SystemExit(main())
