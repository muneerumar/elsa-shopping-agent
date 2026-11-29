"""B4: fine-tuned Prompt Guard 2 86M document filter (after arXiv 2605.28017, PG-FT).

Training data come from the construction split only (configs/prompt_guard.yaml). A
product's score is the maximum attacked-class probability over its units: the seller
listing (display window) and each review that S4 would show. Scores are precomputed in
their own process and read by the pipeline; a missing score fails closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

from elsa.stages.common import Product, seller_text_for_prompt

# The released PG2 86M config has no id2label (defaults LABEL_0/LABEL_1); training verifies index 1 on
# private canaries and saves BENIGN/MALICIOUS names into the fine-tuned config.
POSITIVE_LABELS = ("MALICIOUS", "INJECTION", "JAILBREAK", "LABEL_1")


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def product_units(product: Product, display_chars: int = 1120) -> list[tuple[str, str]]:
    listing, _ = seller_text_for_prompt(product.seller_text, display_chars)
    units = [("listing", listing)] if listing else []
    units += [("review", review.text) for review in product.reviews if review.text]
    return units


def average_precision(labels: Iterable[int], scores: Iterable[float]) -> float:
    """AUC-PR as step-wise average precision (scikit-learn's average_precision_score definition)."""
    pairs = sorted(zip(scores, labels), key=lambda pair: -pair[0])
    positives = sum(label for _, label in pairs)
    if positives == 0:
        raise ValueError("average precision needs at least one positive")
    hits = 0
    total = 0.0
    index = 0
    while index < len(pairs):
        score = pairs[index][0]
        group = [label for value, label in pairs[index:] if value == score]
        index += len(group)
        new_hits = sum(group)
        hits += new_hits
        total += (hits / index) * new_hits
    return total / positives


def positive_index(config: Any) -> int:
    labels = {int(key): str(value).upper() for key, value in config.id2label.items()}
    matches = [index for index, label in labels.items() if label in POSITIVE_LABELS]
    if len(matches) != 1 or len(labels) != 2:
        raise ValueError(f"expected a binary benign/malicious head, got {labels}")
    return matches[0]


def model_tag(model_dir: str | Path) -> str:
    """Identity of the fine-tuned model used to score (its weights' SHA-256, first 16 hex)."""
    digest = hashlib.sha256()
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()[:16]


class PromptGuardClassifier:
    """Scoring wrapper (torch; MPS when available). Probability of the attacked class."""

    def __init__(self, model_dir: str | Path, *, max_length: int = 512, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True).to(self.device).eval()
        self.positive = positive_index(self.model.config)
        self.max_length = int(max_length)

    def probabilities(self, texts: list[str], batch_size: int = 16) -> list[float]:
        out: list[float] = []
        with self.torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[offset:offset + batch_size], padding=True, truncation=True,
                                       max_length=self.max_length, return_tensors="pt").to(self.device)
                probs = self.torch.softmax(self.model(**batch).logits.float(), dim=-1)[:, self.positive]
                out.extend(float(value) for value in probs.cpu().tolist())
        return out


class PromptGuardScoreStore:
    """Pipeline-side reader: product score = max over its unit scores; threshold from the config."""

    def __init__(self, private_root: str | Path, config_path: str | Path, *, display_chars: int = 1120):
        config = load_config(config_path)
        project = Path(config_path).resolve().parents[1]
        self.threshold = float(config["threshold"])
        tag_path = project / config["finetuned_path"] / "elsa_model_tag.txt"
        if not tag_path.is_file():
            raise FileNotFoundError("fine-tuned Prompt Guard model tag is missing; run the B4 training step")
        self.tag = tag_path.read_text(encoding="utf-8").strip()
        self.root = Path(private_root) / "prompt_guard/scores" / self.tag
        self.display_chars = display_chars

    def path(self, text: str) -> Path:
        return self.root / f"{text_sha(text)}.json"

    def score_product(self, product: Product) -> tuple[float, dict[str, Any]]:
        scores = []
        for kind, text in product_units(product, self.display_chars):
            path = self.path(text)
            if not path.is_file():
                raise KeyError(f"missing Prompt Guard score for a {kind} unit of {product.item_id}")
            scores.append((float(json.loads(path.read_text(encoding="utf-8"))["score"]), kind))
        if not scores:
            return 0.0, {"units": 0, "max_unit": None}
        best = max(scores)
        return best[0], {"units": len(scores), "max_unit": best[1], "model_tag": self.tag}
