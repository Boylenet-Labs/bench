"""Deterministic paired statistics engine using pure Python stdlib."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

BootstrapStatistic = Literal["median_diff", "median_ratio", "mean_diff"]
ZeroMethod = Literal["wilcox", "pratt"]


class OperatingRegion(StrEnum):
    """Four-state practical and statistical decision region."""

    WIN_STAT_AND_PRACTICAL = "WIN_STAT_AND_PRACTICAL"
    WIN_STAT_MARGINAL = "WIN_STAT_MARGINAL"
    INCONCLUSIVE = "INCONCLUSIVE"
    REGRESSION_CONFIRMED = "REGRESSION_CONFIRMED"


def _validate_series(values: Sequence[float], name: str) -> list[float]:
    if not values:
        raise ValueError(f"{name} must be non-empty")
    out: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"{name}[{idx}] must be a finite real number, got {type(val).__name__}"
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{name}[{idx}] must be finite, got {val!r}")
        out.append(fval)
    return out


def _validate_pair(
    baseline: Sequence[float], candidate: Sequence[float]
) -> tuple[list[float], list[float]]:
    base = _validate_series(baseline, "baseline")
    cand = _validate_series(candidate, "candidate")
    if len(base) != len(cand):
        raise ValueError(
            f"Paired series length mismatch: baseline={len(base)} vs candidate={len(cand)}"
        )
    return base, cand


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (Hyndman & Fan Type 7) on pre-sorted values."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def median(values: Sequence[float]) -> float:
    """Compute sample median."""
    data = sorted(_validate_series(values, "values"))
    return _quantile_sorted(data, 0.5)


def iqr(values: Sequence[float]) -> float:
    """Compute interquartile range (Q75 - Q25, Type 7 linear interpolation)."""
    data = sorted(_validate_series(values, "values"))
    return _quantile_sorted(data, 0.75) - _quantile_sorted(data, 0.25)


def mad(values: Sequence[float], *, scale: float = 1.0) -> float:
    """Compute median absolute deviation from the median (optional normal consistency scale)."""
    if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be a finite positive float")
    data = _validate_series(values, "values")
    med = _quantile_sorted(sorted(data), 0.5)
    abs_dev = sorted(abs(x - med) for x in data)
    return float(scale) * _quantile_sorted(abs_dev, 0.5)


@dataclass(frozen=True, slots=True)
class SummaryStats:
    """Robust descriptive statistics for a numeric series."""

    n: int
    median: float
    iqr: float
    mad: float
    q25: float
    q75: float
    min_val: float
    max_val: float
    mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "median": self.median,
            "iqr": self.iqr,
            "mad": self.mad,
            "q25": self.q25,
            "q75": self.q75,
            "min": self.min_val,
            "max": self.max_val,
            "mean": self.mean,
        }


def describe(values: Sequence[float]) -> SummaryStats:
    """Return robust summary statistics for a numeric sample."""
    data = sorted(_validate_series(values, "values"))
    q25 = _quantile_sorted(data, 0.25)
    med = _quantile_sorted(data, 0.5)
    q75 = _quantile_sorted(data, 0.75)
    abs_dev = sorted(abs(x - med) for x in data)
    return SummaryStats(
        n=len(data),
        median=med,
        iqr=q75 - q25,
        mad=_quantile_sorted(abs_dev, 0.5),
        q25=q25,
        q75=q75,
        min_val=data[0],
        max_val=data[-1],
        mean=math.fsum(data) / len(data),
    )


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Deterministic paired bootstrap confidence interval."""

    statistic: BootstrapStatistic
    estimate: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_pairs: int
    n_resamples: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "n_pairs": self.n_pairs,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
        }


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 0,
    statistic: BootstrapStatistic = "median_diff",
) -> BootstrapCI:
    """Compute a seeded paired bootstrap percentile confidence interval.

    Sign convention:
      - ``median_diff`` / ``mean_diff``: ``candidate - baseline``
      - ``median_ratio``: ``candidate / baseline`` (requires positive baseline)
    """
    base, cand = _validate_pair(baseline, candidate)
    if isinstance(n_resamples, bool) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(ci_level, bool) or not math.isfinite(ci_level) or not (0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be strictly between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    n = len(base)
    if statistic == "median_diff":
        paired = [c - b for b, c in zip(base, cand, strict=True)]
        estimate = _quantile_sorted(sorted(paired), 0.5)
    elif statistic == "mean_diff":
        paired = [c - b for b, c in zip(base, cand, strict=True)]
        estimate = math.fsum(paired) / n
    elif statistic == "median_ratio":
        if any(b <= 0.0 for b in base):
            raise ValueError("median_ratio requires strictly positive baseline values")
        paired = [c / b for b, c in zip(base, cand, strict=True)]
        estimate = _quantile_sorted(sorted(paired), 0.5)
    else:
        raise ValueError(f"Unsupported bootstrap statistic: {statistic!r}")

    rng = random.Random(seed)
    randrange = rng.randrange
    samples: list[float] = []
    if statistic == "mean_diff":
        for _ in range(n_resamples):
            total = 0.0
            for _j in range(n):
                total += paired[randrange(n)]
            samples.append(total / n)
    else:
        for _ in range(n_resamples):
            resample = [paired[randrange(n)] for _j in range(n)]
            resample.sort()
            samples.append(_quantile_sorted(resample, 0.5))

    samples.sort()
    alpha = 1.0 - ci_level
    return BootstrapCI(
        statistic=statistic,
        estimate=estimate,
        ci_low=_quantile_sorted(samples, alpha / 2.0),
        ci_high=_quantile_sorted(samples, 1.0 - alpha / 2.0),
        ci_level=ci_level,
        n_pairs=n,
        n_resamples=n_resamples,
        seed=seed,
    )


def _rank_abs_with_ties(abs_values: Sequence[float]) -> tuple[list[float], list[int]]:
    """Assign 1-based average ranks to non-negative magnitudes and return tie group sizes."""
    n = len(abs_values)
    order = sorted(range(n), key=abs_values.__getitem__)
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        val = abs_values[order[i]]
        while j < n and abs_values[order[j]] == val:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        count = j - i
        if count > 1:
            tie_counts.append(count)
        i = j
    return ranks, tie_counts


def _wilcoxon_exact_two_sided(t_stat: int, n: int) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value via subset-sum DP (no ties)."""
    max_sum = n * (n + 1) // 2
    target = min(t_stat, max_sum - t_stat)
    ways = [0] * (target + 1)
    ways[0] = 1
    running_max = 0
    for rank in range(1, n + 1):
        new_max = min(target, running_max + rank)
        for s in range(new_max, rank - 1, -1):
            ways[s] += ways[s - rank]
        running_max = new_max
    tail = sum(ways)
    total = 1 << n
    return min(1.0, (2.0 * tail) / total)


@dataclass(frozen=True, slots=True)
class WilcoxonResult:
    """Result of a two-sided Wilcoxon signed-rank test."""

    statistic: float
    w_plus: float
    w_minus: float
    p_value: float
    n_total: int
    n_effective: int
    n_zeros: int
    method: str
    has_ties: bool
    zero_method: ZeroMethod

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "w_plus": self.w_plus,
            "w_minus": self.w_minus,
            "p_value": self.p_value,
            "n_total": self.n_total,
            "n_effective": self.n_effective,
            "n_zeros": self.n_zeros,
            "method": self.method,
            "has_ties": self.has_ties,
            "zero_method": self.zero_method,
        }


def _wilcoxon_exact_tied_two_sided(doubled_ranks: Sequence[int], w2_plus_obs: int) -> float:
    """Exact two-sided conditional Wilcoxon signed-rank p-value with doubled integer ranks."""
    total_r2 = sum(doubled_ranks)
    obs_dev = abs(2 * w2_plus_obs - total_r2)
    ways: dict[int, int] = {0: 1}
    for r2 in doubled_ranks:
        updates = list(ways.items())
        for prev_sum, count in updates:
            ns = prev_sum + r2
            ways[ns] = ways.get(ns, 0) + count
    tail = sum(count for s, count in ways.items() if abs(2 * s - total_r2) >= obs_dev)
    total = 1 << len(doubled_ranks)
    return min(1.0, tail / total)


def wilcoxon_signed_rank(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    zero_method: ZeroMethod = "wilcox",
    exact_threshold: int = 20,
    exact_ties: bool = False,
    exact_ties_max_n: int = 7,
    continuity_correction: bool = False,
) -> WilcoxonResult:
    """Compute a two-sided paired Wilcoxon signed-rank test (exact or asymptotic)."""
    base, cand = _validate_pair(baseline, candidate)
    if zero_method not in {"wilcox", "pratt"}:
        raise ValueError(f"Unsupported zero_method: {zero_method!r}")
    if isinstance(exact_threshold, bool) or exact_threshold < 0:
        raise ValueError("exact_threshold must be a non-negative integer")
    if isinstance(exact_ties_max_n, bool) or exact_ties_max_n < 0:
        raise ValueError("exact_ties_max_n must be a non-negative integer")

    diffs = [c - b for b, c in zip(base, cand, strict=True)]
    n_total = len(diffs)
    n_zeros = sum(1 for d in diffs if d == 0.0)
    nonzero_diffs = [d for d in diffs if d != 0.0]
    n_eff = len(nonzero_diffs)

    if n_eff == 0:
        return WilcoxonResult(
            statistic=0.0,
            w_plus=0.0,
            w_minus=0.0,
            p_value=1.0,
            n_total=n_total,
            n_effective=0,
            n_zeros=n_zeros,
            method="degenerate_all_zero",
            has_ties=False,
            zero_method=zero_method,
        )

    if zero_method == "wilcox":
        abs_vals = [abs(d) for d in nonzero_diffs]
        ranks, tie_counts = _rank_abs_with_ties(abs_vals)
        w_plus = math.fsum(r for d, r in zip(nonzero_diffs, ranks, strict=True) if d > 0.0)
        w_minus = math.fsum(r for d, r in zip(nonzero_diffs, ranks, strict=True) if d < 0.0)
        has_ties = bool(tie_counts)
        t_stat = min(w_plus, w_minus)

        if not has_ties and n_eff <= exact_threshold:
            p_value = _wilcoxon_exact_two_sided(round(t_stat), n_eff)
            return WilcoxonResult(
                statistic=t_stat,
                w_plus=w_plus,
                w_minus=w_minus,
                p_value=p_value,
                n_total=n_total,
                n_effective=n_eff,
                n_zeros=n_zeros,
                method="exact",
                has_ties=False,
                zero_method=zero_method,
            )

        tied_limit = exact_threshold if exact_ties else exact_ties_max_n
        if has_ties and n_eff <= tied_limit:
            doubled_ranks = [round(r * 2.0) for r in ranks]
            w2_plus_obs = sum(
                dr for d, dr in zip(nonzero_diffs, doubled_ranks, strict=True) if d > 0.0
            )
            p_value = _wilcoxon_exact_tied_two_sided(doubled_ranks, w2_plus_obs)
            return WilcoxonResult(
                statistic=t_stat,
                w_plus=w_plus,
                w_minus=w_minus,
                p_value=p_value,
                n_total=n_total,
                n_effective=n_eff,
                n_zeros=n_zeros,
                method="exact_ties",
                has_ties=True,
                zero_method=zero_method,
            )

        mean = n_eff * (n_eff + 1) / 4.0
        var = n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0
        var -= sum(t * t * t - t for t in tie_counts) / 48.0
        method = "asymptotic_ties" if has_ties else "asymptotic"
    else:
        abs_vals = [abs(d) for d in diffs]
        ranks, all_tie_counts = _rank_abs_with_ties(abs_vals)
        w_plus = math.fsum(r for d, r in zip(diffs, ranks, strict=True) if d > 0.0)
        w_minus = math.fsum(r for d, r in zip(diffs, ranks, strict=True) if d < 0.0)
        nonzero_abs = [abs(d) for d in nonzero_diffs]
        _, nonzero_tie_counts = _rank_abs_with_ties(nonzero_abs)
        has_ties = bool(all_tie_counts)
        t_stat = min(w_plus, w_minus)

        pratt_limit = exact_threshold if exact_ties else exact_ties_max_n
        use_exact_pratt = n_eff <= pratt_limit and (exact_ties or n_total <= pratt_limit)
        if use_exact_pratt:
            nz_doubled_ranks = [
                round(r * 2.0) for d, r in zip(diffs, ranks, strict=True) if d != 0.0
            ]
            w2_plus_obs = sum(
                dr for d, dr in zip(nonzero_diffs, nz_doubled_ranks, strict=True) if d > 0.0
            )
            p_value = _wilcoxon_exact_tied_two_sided(nz_doubled_ranks, w2_plus_obs)
            return WilcoxonResult(
                statistic=t_stat,
                w_plus=w_plus,
                w_minus=w_minus,
                p_value=p_value,
                n_total=n_total,
                n_effective=n_eff,
                n_zeros=n_zeros,
                method="exact_pratt",
                has_ties=has_ties,
                zero_method=zero_method,
            )

        mean = n_total * (n_total + 1) / 4.0 - n_zeros * (n_zeros + 1) / 4.0
        var = (
            n_total * (n_total + 1) * (2 * n_total + 1) / 24.0
            - n_zeros * (n_zeros + 1) * (2 * n_zeros + 1) / 24.0
            - sum(t * t * t - t for t in nonzero_tie_counts) / 48.0
        )
        method = "asymptotic_pratt"

    if var <= 0.0:
        return WilcoxonResult(
            statistic=t_stat,
            w_plus=w_plus,
            w_minus=w_minus,
            p_value=1.0,
            n_total=n_total,
            n_effective=n_eff,
            n_zeros=n_zeros,
            method=method,
            has_ties=has_ties,
            zero_method=zero_method,
        )

    diff_from_mean = abs(w_plus - mean)
    if continuity_correction:
        diff_from_mean = max(0.0, diff_from_mean - 0.5)
    z_score = diff_from_mean / math.sqrt(var)
    p_value = math.erfc(z_score / math.sqrt(2.0))
    return WilcoxonResult(
        statistic=t_stat,
        w_plus=w_plus,
        w_minus=w_minus,
        p_value=min(1.0, max(0.0, p_value)),
        n_total=n_total,
        n_effective=n_eff,
        n_zeros=n_zeros,
        method=method,
        has_ties=has_ties,
        zero_method=zero_method,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment."""
    if not p_values:
        return []
    validated: list[float] = []
    for idx, pval in enumerate(p_values):
        if isinstance(pval, bool) or not isinstance(pval, (int, float)):
            raise ValueError(
                f"p_values[{idx}] must be a float in [0, 1], got {type(pval).__name__}"
            )
        fp = float(pval)
        if not math.isfinite(fp) or not (0.0 <= fp <= 1.0):
            raise ValueError(f"p_values[{idx}] must be finite and in [0, 1], got {pval!r}")
        validated.append(fp)

    m = len(validated)
    order = sorted(range(m), key=validated.__getitem__)
    adjusted = [0.0] * m
    running_max = 0.0
    for k, idx in enumerate(order):
        candidate = min(1.0, (m - k) * validated[idx])
        running_max = max(running_max, candidate)
        adjusted[idx] = running_max
    return adjusted


@dataclass(frozen=True, slots=True)
class PracticalThreshold:
    """Explicit statistical and practical significance criteria."""

    min_abs_effect: float = 0.0
    min_rel_effect: float = 0.02
    alpha: float = 0.05
    higher_is_better: bool = True
    ci_excludes_zero: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_abs_effect, bool)
            or not math.isfinite(self.min_abs_effect)
            or self.min_abs_effect < 0.0
        ):
            raise ValueError("min_abs_effect must be finite and >= 0")
        if (
            isinstance(self.min_rel_effect, bool)
            or not math.isfinite(self.min_rel_effect)
            or self.min_rel_effect < 0.0
        ):
            raise ValueError("min_rel_effect must be finite and >= 0")
        if (
            isinstance(self.alpha, bool)
            or not math.isfinite(self.alpha)
            or not (0.0 < self.alpha < 1.0)
        ):
            raise ValueError("alpha must be strictly between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_abs_effect": self.min_abs_effect,
            "min_rel_effect": self.min_rel_effect,
            "alpha": self.alpha,
            "higher_is_better": self.higher_is_better,
            "ci_excludes_zero": self.ci_excludes_zero,
        }


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Full paired benchmark comparison record."""

    name: str
    baseline: SummaryStats
    candidate: SummaryStats
    bootstrap_ci: BootstrapCI
    wilcoxon: WilcoxonResult
    improvement_median: float
    improvement_rel: float | None
    higher_is_better: bool
    p_holm: float | None
    region: OperatingRegion
    threshold: PracticalThreshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "bootstrap_ci": self.bootstrap_ci.to_dict(),
            "wilcoxon": self.wilcoxon.to_dict(),
            "improvement_median": self.improvement_median,
            "improvement_rel": self.improvement_rel,
            "higher_is_better": self.higher_is_better,
            "p_holm": self.p_holm,
            "region": self.region.value,
            "threshold": self.threshold.to_dict(),
        }


def classify_operating_region(
    *,
    median_diff: float,
    ci_low: float,
    ci_high: float,
    baseline_median: float,
    p_value: float,
    threshold: PracticalThreshold,
    p_holm: float | None = None,
    enforce_practical_on_regression: bool = False,
) -> OperatingRegion:
    """Classify a paired comparison into one of four canonical operating regions."""
    direction = 1.0 if threshold.higher_is_better else -1.0
    improvement = direction * median_diff
    imp_ci_low = min(direction * ci_low, direction * ci_high)
    imp_ci_high = max(direction * ci_low, direction * ci_high)

    p_used = p_value if p_holm is None else p_holm
    stat_sig = p_used < threshold.alpha
    if not stat_sig:
        return OperatingRegion.INCONCLUSIVE

    if improvement > 0.0 and (not threshold.ci_excludes_zero or imp_ci_low > 0.0):
        abs_ok = improvement >= threshold.min_abs_effect
        if threshold.min_rel_effect > 0.0:
            if baseline_median == 0.0:
                rel_ok = False
            else:
                rel_ok = (improvement / abs(baseline_median)) >= threshold.min_rel_effect
        else:
            rel_ok = True
        return (
            OperatingRegion.WIN_STAT_AND_PRACTICAL
            if (abs_ok and rel_ok)
            else OperatingRegion.WIN_STAT_MARGINAL
        )

    if improvement < 0.0 and (not threshold.ci_excludes_zero or imp_ci_high < 0.0):
        if enforce_practical_on_regression:
            harm = -improvement
            abs_ok = harm >= threshold.min_abs_effect
            if threshold.min_rel_effect > 0.0:
                # From a 0.0 baseline (e.g. 0 -> 5.8 errors_per_s), any strictly
                # positive harm represents infinite relative regression.
                rel_ok = (
                    harm > 0.0
                    if baseline_median == 0.0
                    else (harm / abs(baseline_median)) >= threshold.min_rel_effect
                )
            else:
                rel_ok = True
            if not (abs_ok and rel_ok):
                return OperatingRegion.INCONCLUSIVE
        return OperatingRegion.REGRESSION_CONFIRMED

    return OperatingRegion.INCONCLUSIVE


def compare_paired(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    name: str = "comparison",
    threshold: PracticalThreshold | None = None,
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 0,
    zero_method: ZeroMethod = "wilcox",
    exact_threshold: int = 20,
    exact_ties: bool = False,
    continuity_correction: bool = False,
    enforce_practical_on_regression: bool = False,
) -> PairedComparison:
    """Run full paired statistical comparison for a single workload/metric."""
    thresh = PracticalThreshold() if threshold is None else threshold
    base_stats = describe(baseline)
    cand_stats = describe(candidate)
    boot = paired_bootstrap_ci(
        baseline,
        candidate,
        n_resamples=n_resamples,
        ci_level=ci_level,
        seed=seed,
        statistic="median_diff",
    )
    wilcox = wilcoxon_signed_rank(
        baseline,
        candidate,
        zero_method=zero_method,
        exact_threshold=exact_threshold,
        exact_ties=exact_ties,
        continuity_correction=continuity_correction,
    )
    direction = 1.0 if thresh.higher_is_better else -1.0
    improvement_median = direction * boot.estimate
    improvement_rel = (
        None if base_stats.median == 0.0 else improvement_median / abs(base_stats.median)
    )
    region = classify_operating_region(
        median_diff=boot.estimate,
        ci_low=boot.ci_low,
        ci_high=boot.ci_high,
        baseline_median=base_stats.median,
        p_value=wilcox.p_value,
        threshold=thresh,
        p_holm=None,
        enforce_practical_on_regression=enforce_practical_on_regression,
    )
    return PairedComparison(
        name=name,
        baseline=base_stats,
        candidate=cand_stats,
        bootstrap_ci=boot,
        wilcoxon=wilcox,
        improvement_median=improvement_median,
        improvement_rel=improvement_rel,
        higher_is_better=thresh.higher_is_better,
        p_holm=None,
        region=region,
        threshold=thresh,
    )


def compare_batch(
    entries: Sequence[tuple[str, Sequence[float], Sequence[float], PracticalThreshold | None]],
    *,
    default_threshold: PracticalThreshold | None = None,
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 0,
    zero_method: ZeroMethod = "wilcox",
    exact_threshold: int = 20,
    continuity_correction: bool = False,
) -> list[PairedComparison]:
    """Compare multiple paired series and classify each using Holm-Bonferroni p_holm."""
    fallback = PracticalThreshold() if default_threshold is None else default_threshold
    raw: list[PairedComparison] = []
    for idx, (name, base, cand, item_thresh) in enumerate(entries):
        raw.append(
            compare_paired(
                base,
                cand,
                name=name,
                threshold=fallback if item_thresh is None else item_thresh,
                n_resamples=n_resamples,
                ci_level=ci_level,
                seed=seed + idx,
                zero_method=zero_method,
                exact_threshold=exact_threshold,
                continuity_correction=continuity_correction,
            )
        )
    adjusted = holm_bonferroni([item.wilcoxon.p_value for item in raw])
    out: list[PairedComparison] = []
    for item, p_holm in zip(raw, adjusted, strict=True):
        region = classify_operating_region(
            median_diff=item.bootstrap_ci.estimate,
            ci_low=item.bootstrap_ci.ci_low,
            ci_high=item.bootstrap_ci.ci_high,
            baseline_median=item.baseline.median,
            p_value=item.wilcoxon.p_value,
            threshold=item.threshold,
            p_holm=p_holm,
        )
        out.append(
            PairedComparison(
                name=item.name,
                baseline=item.baseline,
                candidate=item.candidate,
                bootstrap_ci=item.bootstrap_ci,
                wilcoxon=item.wilcoxon,
                improvement_median=item.improvement_median,
                improvement_rel=item.improvement_rel,
                higher_is_better=item.higher_is_better,
                p_holm=p_holm,
                region=region,
                threshold=item.threshold,
            )
        )
    return out
