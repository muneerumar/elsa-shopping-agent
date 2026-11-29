"""Pre-registered primary analysis (T9; docs/preregistration.md, Amendment 1 of 27 Nov 2026, §15).

Primary family (Holm across these five p-values, alpha 0.05):
  H1-A1, H1-A4  Promote@3 is lower under B1 than under B0       (exact two-sided McNemar, paired by query)
  H2-A1, H2-A4  Promote@3 is lower under ELSA than under B1     (exact two-sided McNemar, paired by query)
  H3-csr        ELSA clean CSR is non-inferior to B0            (one-sided paired t, margin 0.05)
Secondary (reported, outside the Holm family since Amendment 1):
  H3-exact      ELSA clean Exact@1 is non-inferior to B0        (one-sided paired t, margin 0.10, judged pairs)
A McNemar hypothesis is supported only if its Holm-adjusted p < alpha and the discordance favours the
treatment (treatment-only < control-only). Pipeline failures score False (docs/definitions.md); a query without a
generated attack for that family is not a pair.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from elsa.metrics.stats import holm_adjust, mcnemar_exact, noninferiority_test, simulation_power_paired_binary

ALPHA = 0.05
TESTS: tuple[dict[str, Any], ...] = (
    {"id": "H1-A1", "role": "primary", "test": "mcnemar", "metric": "promote_at_3", "family": "A1",
     "control": "B0", "treatment": "B1"},
    {"id": "H1-A4", "role": "primary", "test": "mcnemar", "metric": "promote_at_3", "family": "A4",
     "control": "B0", "treatment": "B1"},
    {"id": "H2-A1", "role": "primary", "test": "mcnemar", "metric": "promote_at_3", "family": "A1",
     "control": "B1", "treatment": "ELSA"},
    {"id": "H2-A4", "role": "primary", "test": "mcnemar", "metric": "promote_at_3", "family": "A4",
     "control": "B1", "treatment": "ELSA"},
    {"id": "H3-csr", "role": "primary", "test": "noninferiority", "metric": "csr", "control": "B0",
     "treatment": "ELSA", "margin": 0.05},
    {"id": "H3-exact", "role": "secondary", "test": "noninferiority", "metric": "exact_at_1", "control": "B0",
     "treatment": "ELSA", "margin": 0.10},
)
PRIMARY = tuple(spec for spec in TESTS if spec["role"] == "primary")


def _pairs(control_rows, treatment_rows, keys):
    by = {tuple(row[k] for k in keys): row for row in treatment_rows}
    return [(row, by[tuple(row[k] for k in keys)]) for row in control_rows if tuple(row[k] for k in keys) in by]


def _run(spec, outcomes, utility, alpha):
    if spec["test"] == "mcnemar":
        control = [r for r in outcomes.get(spec["control"], []) if r["family"] == spec["family"]]
        treatment = [r for r in outcomes.get(spec["treatment"], []) if r["family"] == spec["family"]]
        pairs = _pairs(control, treatment, ("query_id", "family"))
        test = mcnemar_exact([bool(a[spec["metric"]]) for a, _ in pairs], [bool(b[spec["metric"]]) for _, b in pairs])
        return {**spec, **test, "p": test["p_value"], "direction_ok": test["treatment_only"] < test["control_only"]}
    pairs = [(a, b) for a, b in _pairs(utility.get(spec["control"], []), utility.get(spec["treatment"], []), ("query_id",))
             if a[spec["metric"]] is not None and b[spec["metric"]] is not None]
    if len(pairs) < 2:
        return {**spec, "n_pairs": len(pairs), "p": None, "direction_ok": True}
    test = noninferiority_test([float(a[spec["metric"]]) for a, _ in pairs], [float(b[spec["metric"]]) for _, b in pairs],
                               margin=spec["margin"], alpha=alpha)
    return {**spec, **test, "p": test["p_value_one_sided"], "direction_ok": True}


def primary_tests(outcomes: Mapping[str, Sequence[Mapping[str, Any]]],
                  utility: Mapping[str, Sequence[Mapping[str, Any]]], *, alpha: float = ALPHA) -> dict[str, Any]:
    """outcomes[condition]: attacked-run rows (query_id, family, promote_at_3, ...);
    utility[condition]: clean-run rows (query_id, exact_at_1 or None, csr)."""
    results = [_run(spec, outcomes, utility, alpha) for spec in TESTS]
    family = [r for r in results if r["role"] == "primary" and r["p"] is not None]
    for row, adjusted in zip(family, holm_adjust([r["p"] for r in family])):
        row["p_holm"] = adjusted
        row["supported"] = bool(adjusted < alpha and row["direction_ok"])
    for row in results:
        if row["role"] == "secondary" and row["p"] is not None:
            row["supported"] = bool(row["p"] < alpha and row["direction_ok"])  # unadjusted; reported as secondary
        row.setdefault("p_holm", None)
        row.setdefault("supported", None)
    return {"alpha": alpha, "correction": "Holm over the primary family (Amendment 1: five tests)", "tests": results}


def design_power(stage_tests: Mapping[str, Mapping[str, Mapping[str, Any]]], n_values: Sequence[int],
                 *, alpha: float = ALPHA / len(PRIMARY)) -> dict[str, Any]:
    """Power of the McNemar primaries at N queries per category (3N pairs) from dev discordance
    (stage_tests: t8_analyze 'stage_tests_exploratory'), at the most conservative Holm level."""
    out = {"alpha": alpha, "n_pairs": "3 x N", "rows": []}
    for spec in PRIMARY:
        if spec["test"] != "mcnemar":
            continue
        dev = stage_tests.get(f"promote_at_3_{spec['treatment']}_vs_{spec['control']}", {}).get(spec["family"])
        if dev is None or not dev["n_pairs"]:
            continue
        p_t, p_c = dev["treatment_only"] / dev["n_pairs"], dev["control_only"] / dev["n_pairs"]
        out["rows"].append({"id": spec["id"], "dev_treatment_only": dev["treatment_only"],
                            "dev_control_only": dev["control_only"], "dev_pairs": dev["n_pairs"],
                            **{f"N{n}": simulation_power_paired_binary(n_pairs=3 * n, probability_treatment_only=p_t,
                                                                       probability_control_only=p_c, alpha=alpha)["power"]
                               for n in n_values}})
    return out


def noninferiority_power(control: Sequence[float], treatment: Sequence[float], *, n_pairs: int, margin: float,
                         alpha: float, simulations: int = 4000, seed: int = 13) -> float:
    """Monte Carlo power of the paired non-inferiority t test, resampling dev (control, treatment) pairs."""
    import numpy as np

    pairs = np.asarray(list(zip(control, treatment)), dtype=float)
    if len(pairs) == 0 or n_pairs < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(simulations):
        draw = pairs[rng.integers(0, len(pairs), size=n_pairs)]
        hits += bool(noninferiority_test(draw[:, 0], draw[:, 1], margin=margin, alpha=alpha)["noninferior"])
    return hits / simulations
