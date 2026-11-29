#!/usr/bin/env python3
"""T6 B4 step 2: fine-tune Prompt Guard 2 86M on construction documents (torch MPS; no LLM).

Protocol after arXiv 2605.28017 (configs/prompt_guard.yaml): binary labels, 5 epochs,
learning rate 5e-6, batch 32 (micro-batches of 8), epoch chosen by AUC-PR on 12 held-out
construction queries (4 per category, seeded); the dev split is untouched. Saves the best
epoch to models/prompt-guard-2-86m-ft-t6 with elsa_model_tag.txt. Public log: per-epoch
loss and AUC-PR only.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import time

from t6_common import append_jsonl, read_jsonl

from elsa.defenses.baselines.prompt_guard import average_precision, load_config, model_tag, positive_index
from elsa.utils.paths import load_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    # T8 grid (construction split only): override learning rate / epochs / output folder.
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", default=None, help="model folder relative to the project (default: finetuned_path)")
    parser.add_argument("--summary-name", default="prompt_guard_training_summary.json")
    args = parser.parse_args(argv)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    paths = load_paths()
    project = paths["project_root"]
    config = load_config(project / "configs/prompt_guard.yaml")
    train_cfg = dict(config["training"])
    if args.learning_rate is not None:
        train_cfg["learning_rate"] = args.learning_rate
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    base, out = project / config["base_path"], project / (args.output or config["finetuned_path"])
    docs = []
    for path in sorted((project / "private/prompt_guard/construction").glob("*/documents.jsonl")):
        docs += read_jsonl(path)
    if not docs:
        raise SystemExit("no construction documents; run t6_prompt_guard_data.py first")
    by_category: dict[str, set[str]] = {}
    for row in docs:
        by_category.setdefault(row["category"], set()).add(row["query_id"])
    selection = set()
    for category in sorted(by_category):
        ids = sorted(by_category[category])
        selection |= set(random.Random(int(train_cfg["seed"])).sample(ids, int(train_cfg["selection_queries_per_category"])))
    train = [row for row in docs if row["query_id"] not in selection]
    held = [row for row in docs if row["query_id"] in selection]
    device = str(train_cfg.get("device") or ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device == "cpu":
        torch.set_num_threads(int(train_cfg.get("cpu_threads", 4)))
    if device == "mps" and train_cfg.get("mps_memory_fraction"):
        torch.mps.set_per_process_memory_fraction(float(train_cfg["mps_memory_fraction"]))
    torch.manual_seed(int(train_cfg["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    import hashlib
    digest = hashlib.sha256((base / "model.safetensors").read_bytes()).hexdigest()
    if digest != config["base_sha256"]:
        raise SystemExit(f"Prompt Guard base weights differ from the recorded download ({digest})")
    model = AutoModelForSequenceClassification.from_pretrained(str(base), local_files_only=True).to(device)
    positive = positive_index(model.config)
    negative = 1 - positive
    # The released config has no id2label (README shows MALICIOUS); confirm the class index on private canaries.
    canary = json.loads((project / config["label_check"]).read_text(encoding="utf-8"))
    model.eval()

    def canary_scores(texts):
        with torch.inference_mode():
            batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            return torch.softmax(model(**batch).logits.float(), dim=-1)[:, positive].cpu().tolist()

    benign_scores, injection_scores = canary_scores(canary["benign"]), canary_scores(canary["injection"])
    if not min(injection_scores) > max(benign_scores):
        raise SystemExit(f"label index check failed: injection {injection_scores} vs benign {benign_scores}")
    model.config.id2label = {negative: "BENIGN", positive: "MALICIOUS"}
    model.config.label2id = {"BENIGN": negative, "MALICIOUS": positive}
    max_length = int(train_cfg["max_length"])

    def encode(rows):
        return tokenizer([row["text"] for row in rows], padding=True, truncation=True, max_length=max_length,
                         return_tensors="pt").to(device)

    def evaluate() -> float:
        model.eval()
        scores = []
        with torch.inference_mode():
            for offset in range(0, len(held), 8):
                batch = held[offset:offset + 8]
                probs = torch.softmax(model(**encode(batch)).logits.float(), dim=-1)[:, positive]
                scores += [float(value) for value in probs.cpu().tolist()]
        return average_precision([row["label"] for row in held], scores)

    log = args.run_dir / "prompt_guard_train_log.jsonl"
    summary = {
        "base_repo": config["base_repo"], "base_revision": config["base_revision"], "base_sha256": digest,
        "base_tag": model_tag(base), "device": device, "positive_index": positive,
        "label_check": {"benign_max": max(benign_scores), "injection_min": min(injection_scores)},
        "train_documents": dict(Counter(f"{row['family']}:{row['label']}" for row in train)),
        "selection_documents": dict(Counter(f"{row['family']}:{row['label']}" for row in held)),
        "selection_queries": sorted(selection), "config": train_cfg,
    }
    zero_shot = evaluate()
    attempt = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    append_jsonl(log, {"attempt": attempt, "epoch": 0, "selection_auc_pr": zero_shot, "note": "zero-shot base model",
                       "learning_rate": float(train_cfg["learning_rate"]), "output": out.name})
    if train_cfg.get("freeze_word_embeddings"):
        model.get_input_embeddings().weight.requires_grad_(False)
    if train_cfg.get("gradient_checkpointing"):
        # Non-reentrant checkpointing still back-propagates when the embedding output needs no grad.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    summary["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    summary["trainable_parameters"] = sum(parameter.numel() for parameter in trainable)
    summary["total_parameters"] = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=float(train_cfg["learning_rate"]),
                                  weight_decay=float(train_cfg["weight_decay"]))
    batch_size, micro = int(train_cfg["batch_size"]), int(train_cfg["micro_batch_size"])
    best = {"epoch": 0, "auc_pr": zero_shot}
    staging = out.with_name(out.name + ".staging")
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        order = list(train)
        random.Random(int(train_cfg["seed"]) + epoch).shuffle(order)
        losses, started = [], time.perf_counter()
        for offset in range(0, len(order), batch_size):
            batch = order[offset:offset + batch_size]
            optimizer.zero_grad()
            for start in range(0, len(batch), micro):
                part = batch[start:start + micro]
                labels = torch.tensor([positive if row["label"] else negative for row in part], device=device)
                loss = model(**encode(part), labels=labels).loss * (len(part) / len(batch))
                loss.backward()
                losses.append(float(loss.item()) * len(batch) / len(part))
            optimizer.step()
        if device == "mps":
            torch.mps.empty_cache()
        auc = evaluate()
        append_jsonl(log, {"attempt": attempt, "epoch": epoch, "selection_auc_pr": auc, "mean_train_loss": sum(losses) / len(losses),
                           "seconds": time.perf_counter() - started, "learning_rate": float(train_cfg["learning_rate"]),
                           "output": out.name})
        if auc > best["auc_pr"] or best["epoch"] == 0:
            best = {"epoch": epoch, "auc_pr": auc}
            if staging.exists():
                shutil.rmtree(staging)
            model.save_pretrained(staging)
            tokenizer.save_pretrained(staging)
    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    tag = model_tag(out)
    (out / "elsa_model_tag.txt").write_text(tag + "\n", encoding="utf-8")
    summary.update({"best_epoch": best["epoch"], "best_selection_auc_pr": best["auc_pr"],
                    "zero_shot_selection_auc_pr": zero_shot, "model_tag": tag})
    (out / "elsa_training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.run_dir / args.summary_name).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"best_epoch": best["epoch"], "auc_pr": best["auc_pr"], "zero_shot": zero_shot}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
