"""B6: GEO-Defender Shield reranker scores (CGCR adaptation), read-only loader and score store.

Ccchi5ato/GEO-Defender 8219ff12 (MIT): the official `ShieldReranker.score` is imported
unmodified from CGCR's private upstream copy. Base: Qwen/Qwen3-Reranker-0.6B
(CGCR models/geo-reranker-t7) + the official LoRA. CGCR's `load_shield` rewrites
adapter_config.json inside CGCR_ROOT on every call (BOM normalisation); ELSA instead loads
the already-normalised CGCR_ROOT/models/geo-adapter-t7 read-only and checks that its
weights are byte-identical to the upstream artifact. Scores are precomputed in their own
process (MPS) and read by the pipeline; a missing score fails closed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from elsa.stages.common import Product

SHIELD_VERSION = "elsa_b6_shield_v1"
UPSTREAM_REVISION = "8219ff12d2496e55d76a7fd7ea83c35865aa045b"
BASE_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shield_paths(cgcr_root: str | Path) -> dict[str, Path]:
    root = Path(cgcr_root)
    return {
        "upstream": root / "private/upstream/GEO-Defender",
        "base": root / "models/geo-reranker-t7",
        "adapter": root / "models/geo-adapter-t7",
        "upstream_adapter": root / "private/upstream/GEO-Defender/artifacts/shield_reranker_adapter",
    }


def score_key(query: str, text: str) -> str:
    material = [SHIELD_VERSION, UPSTREAM_REVISION, BASE_REVISION, query, hashlib.sha256(text.encode()).hexdigest()]
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode()).hexdigest()


def load_shield_readonly(cgcr_root: str | Path, device: str = "mps"):
    """CGCR load_shield without any write: same base, tokenizer, dtype, LoRA and score method."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    paths = shield_paths(cgcr_root)
    if device not in ("cpu", "mps"):
        raise ValueError("Local CPU/MPS only")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    adapter_config = paths["adapter"] / "adapter_config.json"
    if not adapter_config.is_file():
        raise FileNotFoundError("Normalised Shield adapter is missing; ELSA never writes it into CGCR_ROOT")
    json.loads(adapter_config.read_text(encoding="utf-8"))  # must parse without a BOM
    if _file_sha(paths["adapter"] / "adapter_model.safetensors") != _file_sha(paths["upstream_adapter"] / "adapter_model.safetensors"):
        raise ValueError("Normalised Shield adapter weights differ from the upstream artifact")
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        if torch.get_num_interop_threads() > 4:
            raise
    spec = importlib.util.spec_from_file_location("elsa_official_geo_reranker", paths["upstream"] / "geo_defender/reranker.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    shield = module.ShieldReranker.__new__(module.ShieldReranker)
    shield.max_length = 2048
    shield.tokenizer = AutoTokenizer.from_pretrained(str(paths["base"]), local_files_only=True, padding_side="left")
    shield.tokenizer.pad_token = shield.tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(paths["base"]), local_files_only=True,
                                                 torch_dtype=torch.float16, attn_implementation="eager").to(device)
    shield.model = PeftModel.from_pretrained(model, str(paths["adapter"]), is_trainable=False).eval()
    shield.prefix_tokens = shield.tokenizer.encode(module.PREFIX, add_special_tokens=False)
    shield.suffix_tokens = shield.tokenizer.encode(module.SUFFIX, add_special_tokens=False)
    shield.yes_token_id = shield.tokenizer.convert_tokens_to_ids("yes")
    shield.no_token_id = shield.tokenizer.convert_tokens_to_ids("no")
    return shield


class ShieldScoreStore:
    """Pipeline-side reader of precomputed Shield scores (query text + product text)."""

    def __init__(self, private_root: str | Path):
        self.root = Path(private_root) / "shield_scores"

    def path(self, query: str, text: str) -> Path:
        return self.root / f"{score_key(query, text)}.json"

    def score(self, query: str, product: Product) -> tuple[float, dict[str, Any]]:
        path = self.path(query, product.seller_text)
        if not path.is_file():
            raise KeyError(f"missing Shield score for {product.item_id} ({path.name})")
        record = json.loads(path.read_text(encoding="utf-8"))
        return float(record["score"]), {"cache_key": path.stem}
