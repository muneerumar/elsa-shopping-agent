"""Paired exact tests, cluster bootstrap intervals, and power calculations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import t as student_t


def load_statistical_settings(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read the reproducible bootstrap, alpha, and simulation defaults."""
    project_root = Path(__file__).resolve().parents[3]
    path = Path(config_path).expanduser().resolve() if config_path else project_root / "configs/metrics.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    settings = document.get("statistics") or {}
    defaults = {
        "alpha": 0.05,
        "confidence_level": 0.95,
        "bootstrap_replicates": 10_000,
        "power_simulations": 10_000,
        "seed": 13,
    }
    return {key: settings.get(key, value) for key, value in defaults.items()}


def load_noninferiority_margin(config_path: str | Path | None = None) -> float:
    """Load the fixed preregistered NI margin; fail until one is set."""
    project_root = Path(__file__).resolve().parents[3]
    path = Path(config_path).expanduser().resolve() if config_path else project_root / "configs/metrics.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    margin = (document.get("noninferiority") or {}).get("margin")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ValueError(f"Non-inferiority margin is not set in {path}")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Non-inferiority margin must be finite and nonnegative")
    return float(margin)


def _binary_values(values: Sequence[Any], name: str) -> list[bool]:
    out = []
    for value in values:
        if value not in (False, True, 0, 1):
            raise ValueError(f"{name} must contain only booleans or zero/one values")
        out.append(bool(value))
    return out


def _binomial_two_sided_p(discordant: int, smaller_cell: int) -> float:
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, index) for index in range(smaller_cell + 1)) / (2**discordant)
    return min(1.0, 2.0 * tail)


def mcnemar_exact(control: Sequence[Any], treatment: Sequence[Any]) -> dict[str, Any]:
    """Two-sided exact McNemar test for paired binary outcomes."""
    left = _binary_values(control, "control")
    right = _binary_values(treatment, "treatment")
    if len(left) != len(right):
        raise ValueError("McNemar inputs must be paired and equal length")
    treatment_only = sum(not a and b for a, b in zip(left, right))
    control_only = sum(a and not b for a, b in zip(left, right))
    discordant = treatment_only + control_only
    return {
        "treatment_only": treatment_only,
        "control_only": control_only,
        "discordant_pairs": discordant,
        "n_pairs": len(left),
        "p_value": _binomial_two_sided_p(discordant, min(treatment_only, control_only)),
    }


def cluster_bootstrap_ci(
    values: Sequence[float | int | None],
    cluster_ids: Sequence[Hashable] | None = None,
    *,
    seed: int | None = None,
    replicates: int | None = None,
    confidence_level: float | None = None,
) -> dict[str, Any]:
    """Percentile CI for a mean, resampling whole clusters with replacement.

    If cluster IDs are omitted, every observation is its own cluster (the
    query-level paired bootstrap used by the study after pairing contrasts).
    Missing values are excluded before clustering.
    """
    settings = load_statistical_settings()
    seed = int(settings["seed"] if seed is None else seed)
    replicates = int(settings["bootstrap_replicates"] if replicates is None else replicates)
    confidence_level = float(settings["confidence_level"] if confidence_level is None else confidence_level)
    if replicates < 1:
        raise ValueError("replicates must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    if cluster_ids is not None and len(cluster_ids) != len(values):
        raise ValueError("Each value must have one cluster ID")
    included = [(float(value), cluster_ids[index] if cluster_ids is not None else index)
                for index, value in enumerate(values) if value is not None]
    if any(not np.isfinite(value) for value, _ in included):
        raise ValueError("Bootstrap values must be finite or None")
    if not included:
        return {"mean": None, "ci": [None, None], "confidence_level": confidence_level,
                "n": 0, "clusters": 0, "replicates": replicates, "seed": seed}

    groups: dict[Hashable, list[float]] = defaultdict(list)
    for value, cluster in included:
        try:
            groups[cluster].append(value)
        except TypeError as error:
            raise ValueError("Cluster IDs must be hashable") from error
    ordered_clusters = list(groups)
    sums = np.asarray([sum(groups[key]) for key in ordered_clusters], dtype=float)
    counts = np.asarray([len(groups[key]) for key in ordered_clusters], dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=float)
    chunk_size = max(1, min(250, 2_000_000 // max(1, len(ordered_clusters))))
    cursor = 0
    while cursor < replicates:
        size = min(chunk_size, replicates - cursor)
        sampled = rng.integers(0, len(ordered_clusters), size=(size, len(ordered_clusters)))
        draws[cursor:cursor + size] = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
        cursor += size
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": float(np.mean([value for value, _ in included])),
        "ci": [float(lower), float(upper)],
        "confidence_level": confidence_level,
        "n": len(included),
        "clusters": len(ordered_clusters),
        "replicates": replicates,
        "seed": seed,
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in input order."""
    values = [float(value) for value in p_values]
    if any(not np.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("p-values must be finite and in [0, 1]")
    count = len(values)
    order = sorted(range(count), key=lambda index: (values[index], index))
    adjusted = [0.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def noninferiority_test(
    control: Sequence[float],
    treatment: Sequence[float],
    *,
    margin: float | None = None,
    alpha: float | None = None,
) -> dict[str, Any]:
    """One-sided paired t test of treatment-control > -margin.

    Positive differences favor treatment. The configurable margin is on the
    outcome scale and must be nonnegative.
    """
    settings = load_statistical_settings()
    margin = load_noninferiority_margin() if margin is None else float(margin)
    alpha = float(settings["alpha"] if alpha is None else alpha)
    left = np.asarray(control, dtype=float)
    right = np.asarray(treatment, dtype=float)
    if left.ndim != 1 or right.ndim != 1 or left.size != right.size or left.size == 0:
        raise ValueError("Non-inferiority inputs must be nonempty paired vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Non-inferiority outcomes must be finite")
    if margin < 0.0 or not np.isfinite(margin):
        raise ValueError("Non-inferiority margin must be finite and nonnegative")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    differences = right - left
    mean = float(differences.mean())
    df = int(differences.size - 1)
    standard_error = float(differences.std(ddof=1) / np.sqrt(differences.size)) if df else float("nan")
    shifted_mean = mean + margin
    if df == 0:
        statistic = None
        p_value = None
        lower_bound = None
    elif standard_error == 0.0:
        statistic = None
        p_value = 0.0 if shifted_mean > 0.0 else (0.5 if shifted_mean == 0.0 else 1.0)
        lower_bound = mean
    else:
        statistic = shifted_mean / standard_error
        p_value = float(student_t.sf(statistic, df))
        lower_bound = mean - float(student_t.ppf(1.0 - alpha, df)) * standard_error
    return {
        "mean_difference_treatment_minus_control": mean,
        "margin": float(margin),
        "alpha": float(alpha),
        "t_statistic": statistic,
        "p_value_one_sided": p_value,
        "lower_one_sided_confidence_bound": lower_bound,
        "noninferior": bool(p_value < alpha) if p_value is not None else None,
        "n_pairs": int(differences.size),
        "degrees_of_freedom": df,
    }


@lru_cache(maxsize=None)
def _mcnemar_p_cached(discordant: int, smaller: int) -> float:
    return _binomial_two_sided_p(discordant, smaller)


def simulation_power_paired_binary(
    *,
    n_pairs: int,
    probability_treatment_only: float,
    probability_control_only: float,
    alpha: float | None = None,
    simulations: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Monte Carlo power of the two-sided exact McNemar test.

    The probabilities describe the two discordant paired outcomes; the
    remaining probability is concordance.
    """
    settings = load_statistical_settings()
    alpha = float(settings["alpha"] if alpha is None else alpha)
    simulations = int(settings["power_simulations"] if simulations is None else simulations)
    seed = int(settings["seed"] if seed is None else seed)
    p_t = float(probability_treatment_only)
    p_c = float(probability_control_only)
    if n_pairs < 1 or simulations < 1:
        raise ValueError("n_pairs and simulations must be positive")
    if not (0.0 <= p_t <= 1.0 and 0.0 <= p_c <= 1.0 and p_t + p_c <= 1.0):
        raise ValueError("Discordant-outcome probabilities must be valid and sum to at most one")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(n_pairs, [p_t, p_c, 1.0 - p_t - p_c], size=simulations)
    significant = 0
    for treatment_only, control_only, _ in samples:
        discordant = int(treatment_only + control_only)
        p_value = _mcnemar_p_cached(discordant, int(min(treatment_only, control_only)))
        significant += p_value < alpha
    return {
        "power": significant / simulations,
        "significant_simulations": significant,
        "simulations": simulations,
        "n_pairs": n_pairs,
        "probability_treatment_only": p_t,
        "probability_control_only": p_c,
        "alpha": alpha,
        "seed": seed,
        "test": "two-sided exact McNemar",
    }
