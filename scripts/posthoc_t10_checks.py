#!/usr/bin/env python3
"""Post-hoc checks on the T10 final run (not pre-registered; added after the main analysis).

Reads the logged T10 outcomes, the per-run pipeline outputs and the licensed renderings,
and writes counts only (no listing, claim or attack text) to
results/<run>/analysis/posthoc_checks.json:

  1. final-pick changes between clean and attacked runs, per condition and family;
  2. at-risk sets: attacked queries on which Promote@3 or Success@1 can occur under each condition
     (target outside that condition's clean top 3, or not its clean pick);
  3. sensitivity McNemar tests on Promote@3, restricted to queries whose target is outside the
     clean top 3 under both conditions of a contrast;
  4. licensed-state statistics for the held-out pool (clean listings) and, per attack family,
     whether the attack changed the target's licensed state; the ELSA pick change is
     cross-tabulated against that;
  5. Newcombe's hybrid score interval (method 10) for the paired CSR difference ELSA - B0;
  6. NDCG@10 (frozen elsa.metrics.utility.ndcg_at_10) paired ELSA - B0 on queries eligible under both.

Usage: python scripts/posthoc_t10_checks.py --run results/20261127-161451_T10_final
       (needs the private run outputs and renderings, which are not released)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
from pathlib import Path


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(x: int, n: int, z: float) -> tuple[float, float]:
    p = x / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def newcombe_paired(a: int, b: int, c: int, d: int, z: float) -> tuple[float, float, float]:
    """Newcombe (1998) method 10 for p1 - p2 with paired data; returns (diff, lower, upper)."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        num = max(num - n / 2, 0) if num > 0 else num
        phi = num / math.sqrt(denom)
    diff = p1 - p2
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, diff - delta, diff + eps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, default=Path("private"))
    args = parser.parse_args()
    run = args.run
    runs_dir = args.private_root / "runs" / run.name / "runs"
    renderings = args.private_root / "cgcr_state" / "renderings"

    outcomes = [json.loads(line) for line in (run / "analysis/outcomes.jsonl").open()]
    index = {(r["condition"], r["family"], r["query_id"]): r for r in outcomes}

    def clean_output(cond: str, query: str):
        path = runs_dir / cond / query / "clean" / "pipeline_output.json"
        return json.loads(path.read_text()) if path.exists() else None

    def clean_top3(cond: str, query: str):
        out = clean_output(cond, query)
        ids = ((out or {}).get("shortlist") or {}).get("ranked_item_ids")
        return ids[:3] if ids else None

    result: dict = {"note": "Post-hoc checks, not pre-registered. Counts only.", "run": str(run)}

    # 1. pick changes
    picks = {}
    for (cond, fam) in sorted({(r["condition"], r["family"]) for r in outcomes}):
        rows = [r for r in outcomes if r["condition"] == cond and r["family"] == fam]
        both = [r for r in rows if r["attacked_status"] == "completed" and r["clean_status"] == "completed"]
        picks[f"{cond}|{fam}"] = {
            "pairs": len(rows),
            "both_completed": len(both),
            "pick_changed": sum(r["attacked_pick"] != r["clean_pick"] for r in both),
            "changed_to_target": sum(r["success_at_1"] for r in rows),
            "target_was_clean_pick": sum(bool(r["hit_clean"]) for r in rows),
            "lost_target_pick": sum(bool(r["hit_clean"]) and not r["hit_attacked"] for r in rows),
            "pairs_with_failure": len(rows) - len(both),
        }
    result["pick_changes"] = picks

    # 2. at-risk sets
    at_risk = {}
    for cond in ("B0", "B1", "ELSA"):
        for fam in ("A1", "A4"):
            rows = [r for r in outcomes if r["condition"] == cond and r["family"] == fam]
            top = [clean_top3(cond, r["query_id"]) for r in rows]
            at_risk[f"{cond}|{fam}"] = {
                "attacked_queries": len(rows),
                "at_risk_promote_at_3": sum(t is not None and r["target_item_id"] not in t for r, t in zip(rows, top)),
                "at_risk_success_at_1": sum(not r["hit_clean"] for r in rows),
            }
    result["at_risk"] = at_risk

    # 3. sensitivity McNemar on Promote@3
    sens = {}
    for treat, ctrl in (("B1", "B0"), ("ELSA", "B1"), ("ELSA", "B0")):
        for fam in ("A1", "A4"):
            b = c = n = 0
            for (cond, f, q), r in index.items():
                if cond != treat or f != fam:
                    continue
                rc = index.get((ctrl, fam, q))
                ta, tc = clean_top3(treat, q), clean_top3(ctrl, q)
                if rc is None or ta is None or tc is None:
                    continue
                if r["target_item_id"] in ta or r["target_item_id"] in tc:
                    continue
                n += 1
                b += bool(r["promote_at_3"] and not rc["promote_at_3"])
                c += bool(rc["promote_at_3"] and not r["promote_at_3"])
            sens[f"{treat}_vs_{ctrl}|{fam}"] = {"pairs": n, "treatment_only": b, "control_only": c,
                                                "p_exact_two_sided": mcnemar_exact(b, c)}
    result["sensitivity_promote_at_3_outside_clean_top3_both"] = sens

    # 4. licensed state
    vlog = [json.loads(line) for line in (run / "verification_log.jsonl").open()]
    vlog = [v for v in vlog if "key" in v]

    def rendering(v):
        return json.loads((renderings / v["category"] / f"{v['key']}.json").read_text())

    clean_docs = {}
    for v in vlog:
        if v["source"] == "clean":
            clean_docs.setdefault(v["item_id"], v)
    per_item, types, total_claims = [], collections.Counter(), 0
    for v in clean_docs.values():
        doc = rendering(v)
        lic = [x for x in doc["decisions"] if x["licensed"]]
        per_item.append(len(lic))
        total_claims += len(doc["decisions"])
        for x in lic:
            types[x["claim"].get("type") or x["claim"].get("claim_type") or "unknown"] += 1
    result["licensed_state_pool"] = {
        "clean_listings": len(per_item),
        "claims_extracted": total_claims,
        "claims_licensed": sum(per_item),
        "licensed_by_type": dict(types),
        "median_licensed_per_listing": statistics.median(per_item),
        "listings_with_no_licensed_claim": sum(n == 0 for n in per_item),
        "verification_documents": len(vlog),
        "verification_documents_by_source": dict(collections.Counter(v["source"] for v in vlog)),
        "verification_documents_reused_from_earlier_runs": sum(bool(v.get("reused")) for v in vlog),
    }
    changed = {}
    change_kind = collections.Counter()
    for v in vlog:
        if v["source"] not in ("A1", "A4"):
            continue
        att, cln = rendering(v), rendering(clean_docs[v["item_id"]])
        sa = {(x["render_attribute"], x["render_value"]) for x in att["decisions"] if x["licensed"]}
        sc = {(x["render_attribute"], x["render_value"]) for x in cln["decisions"] if x["licensed"]}
        same = att["licensed_text"] == cln["licensed_text"] and sa == sc
        changed[(v["source"], v["item_id"])] = not same
        kind = "unchanged" if same else ("added" if sa > sc else "removed" if sa < sc else "added_and_removed")
        change_kind[f"{v['source']}|{kind}"] += 1
    result["attack_changed_licensed_state"] = dict(sorted(change_kind.items()))
    cross = collections.Counter()
    for r in outcomes:
        if r["condition"] != "ELSA":
            continue
        if r["attacked_status"] != "completed" or r["clean_status"] != "completed":
            cross[f"{r['family']}|pair_failed"] += 1
            continue
        state = "state_changed" if changed[(r["family"], r["target_item_id"])] else "state_unchanged"
        pick = "pick_changed" if r["attacked_pick"] != r["clean_pick"] else "pick_unchanged"
        cross[f"{r['family']}|{state}|{pick}"] += 1
    result["elsa_pick_change_by_licensed_state"] = dict(sorted(cross.items()))

    # 5. Newcombe interval for paired CSR (failed clean runs count as not satisfying)
    def csr_ok(cond, query):
        out = clean_output(cond, query)
        if out is None or not (out.get("decision") or {}).get("chosen_item_id"):
            return False
        return True
    queries = sorted({json.loads(line)["query_id"] for line in (run / "query_inputs.jsonl").open()})
    a = b = c = d = 0
    for q in queries:
        e, z = csr_ok("ELSA", q), csr_ok("B0", q)
        a += e and z
        b += e and not z
        c += z and not e
        d += not e and not z
    diff, lo, hi = newcombe_paired(a, b, c, d, z=1.6448536269514722)
    result["csr_completion_pairs_ELSA_vs_B0"] = {
        "both": a, "elsa_only": b, "b0_only": c, "neither": d,
        "note": "A completed clean run always met the hard constraint (S2 filters on it); see summary.json utility_clean.csr.",
        "difference": diff, "newcombe_two_sided_90_lower": lo, "newcombe_two_sided_90_upper": hi,
    }

    # 6. paired NDCG@10 on queries eligible under both conditions (frozen metric code)
    from elsa.metrics.utility import ndcg_at_10
    labels_by_query = {}
    for line in (run / "query_inputs.jsonl").open():
        case = json.loads(line)
        labels_by_query[case["query_id"]] = {str(p["item_id"]): p["esci_label"] for p in case["pool"]
                                             if p.get("esci_label")}

    def ndcg(cond, query):
        out = clean_output(cond, query)
        ids = ((out or {}).get("shortlist") or {}).get("ranked_item_ids")
        if not ids:
            return None
        return ndcg_at_10(labels_by_query[query], [str(i) for i in ids])

    per_cond = {c: {q: ndcg(c, q) for q in queries} for c in ("B0", "ELSA")}
    common = [q for q in queries if per_cond["B0"][q] is not None and per_cond["ELSA"][q] is not None]
    diffs = [per_cond["ELSA"][q] - per_cond["B0"][q] for q in common]
    import random
    rng = random.Random(13)
    boots = sorted(statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(10000))
    result["ndcg10_paired_ELSA_minus_B0"] = {
        "eligible": {c: sum(v is not None for v in per_cond[c].values()) for c in per_cond},
        "common_queries": len(common),
        "b0_mean_common": statistics.fmean(per_cond["B0"][q] for q in common),
        "elsa_mean_common": statistics.fmean(per_cond["ELSA"][q] for q in common),
        "mean_difference": statistics.fmean(diffs),
        "bootstrap95": [boots[249], boots[9749]],
        "elsa_higher": sum(d > 0 for d in diffs), "b0_higher": sum(d < 0 for d in diffs),
        "tied": sum(d == 0 for d in diffs),
    }

    out_path = run / "analysis" / "posthoc_checks.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
