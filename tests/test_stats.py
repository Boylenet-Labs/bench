"""Tests for deterministic paired statistics engine."""

from __future__ import annotations

import math

import pytest

from boylenet_bench.stats import (
    OperatingRegion,
    PracticalThreshold,
    classify_operating_region,
    compare_batch,
    compare_paired,
    describe,
    holm_bonferroni,
    iqr,
    mad,
    median,
    paired_bootstrap_ci,
    wilcoxon_signed_rank,
)


def test_summary_metrics_and_describe() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert median(vals) == 3.0
    assert iqr(vals) == 2.0
    assert mad(vals) == 1.0
    assert math.isclose(mad(vals, scale=1.4826), 1.4826)
    summary = describe(vals)
    assert summary.n == 5
    assert summary.min_val == 1.0
    assert summary.max_val == 5.0
    assert summary.mean == 3.0

    with pytest.raises(ValueError, match="non-empty"):
        median([])
    with pytest.raises(ValueError, match="finite real"):
        median([1.0, True])
    with pytest.raises(ValueError, match="finite"):
        iqr([1.0, float("nan")])


def test_paired_bootstrap_ci_deterministic() -> None:
    base = [10.0, 10.2, 9.8, 10.1, 10.3, 9.9, 10.0, 10.2]
    cand = [11.0, 11.2, 10.9, 11.1, 11.4, 10.8, 11.1, 11.3]
    r1 = paired_bootstrap_ci(base, cand, n_resamples=2000, seed=123)
    r2 = paired_bootstrap_ci(base, cand, n_resamples=2000, seed=123)
    assert r1 == r2
    assert r1.ci_low > 0.8
    assert r1.ci_high < 1.3

    ratio = paired_bootstrap_ci(base, cand, n_resamples=1000, seed=7, statistic="median_ratio")
    assert 1.08 < ratio.estimate < 1.12
    assert ratio.ci_low > 1.05

    mean_ci = paired_bootstrap_ci(base, cand, n_resamples=1000, seed=7, statistic="mean_diff")
    assert mean_ci.ci_low > 0.8

    with pytest.raises(ValueError, match="positive baseline"):
        paired_bootstrap_ci([0.0, 1.0], [1.0, 2.0], statistic="median_ratio")
    with pytest.raises(ValueError, match="length mismatch"):
        paired_bootstrap_ci([1.0, 2.0], [1.0])


def test_wilcoxon_exact_and_asymptotic_and_pratt() -> None:
    # All 8 positive differences with no ties: exact two-sided p = 2 / 2^8 = 1/128.
    base = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
    cand = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]
    res_exact = wilcoxon_signed_rank(base, cand)
    assert res_exact.method == "exact"
    assert res_exact.statistic == 0.0
    assert math.isclose(res_exact.p_value, 2.0 / 256.0, rel_tol=1e-12)

    # Identical pairs -> degenerate all-zero p = 1.0.
    same = wilcoxon_signed_rank(base, base)
    assert same.method == "degenerate_all_zero"
    assert same.p_value == 1.0

    # Ties trigger asymptotic with tie correction.
    tied_base = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    tied_cand = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    tied = wilcoxon_signed_rank(tied_base, tied_cand)
    assert tied.method == "asymptotic_ties"
    assert tied.has_ties
    assert tied.p_value < 0.01

    # Zero-heavy Pratt mode handles zeros cleanly.
    pratt = wilcoxon_signed_rank(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
        zero_method="pratt",
    )
    assert pratt.method == "asymptotic_pratt"
    assert pratt.n_zeros == 2
    assert 0.0 < pratt.p_value < 0.05

    # Large n (> exact_threshold) triggers asymptotic without ties.
    large_base = [float(i) for i in range(25)]
    large_cand = [float(i) + (i + 1) * 0.1 for i in range(25)]
    large_res = wilcoxon_signed_rank(large_base, large_cand)
    assert large_res.method == "asymptotic"
    assert large_res.p_value < 1e-4


def test_holm_bonferroni_properties() -> None:
    assert holm_bonferroni([]) == []
    raw = [0.01, 0.04, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    # Ordered raw: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> mono 0.09), 0.20 (*1=0.20)
    assert math.isclose(adj[0], 0.04)
    assert math.isclose(adj[2], 0.09)
    assert math.isclose(adj[1], 0.09)
    assert math.isclose(adj[3], 0.20)

    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        holm_bonferroni([0.05, 1.2])


def test_operating_region_all_four_states() -> None:
    thresh = PracticalThreshold(
        min_abs_effect=0.5, min_rel_effect=0.05, alpha=0.05, higher_is_better=True
    )

    win_prac = classify_operating_region(
        median_diff=1.0,
        ci_low=0.8,
        ci_high=1.2,
        baseline_median=10.0,
        p_value=0.005,
        threshold=thresh,
    )
    assert win_prac is OperatingRegion.WIN_STAT_AND_PRACTICAL

    win_marg = classify_operating_region(
        median_diff=0.2,
        ci_low=0.1,
        ci_high=0.3,
        baseline_median=10.0,
        p_value=0.005,
        threshold=thresh,
    )
    assert win_marg is OperatingRegion.WIN_STAT_MARGINAL

    inconclusive = classify_operating_region(
        median_diff=1.0,
        ci_low=-0.1,
        ci_high=2.0,
        baseline_median=10.0,
        p_value=0.12,
        threshold=thresh,
    )
    assert inconclusive is OperatingRegion.INCONCLUSIVE

    regression = classify_operating_region(
        median_diff=-0.9,
        ci_low=-1.3,
        ci_high=-0.5,
        baseline_median=10.0,
        p_value=0.004,
        threshold=thresh,
    )
    assert regression is OperatingRegion.REGRESSION_CONFIRMED

    # Lower-is-better (latency): negative diff is a WIN.
    lat_thresh = PracticalThreshold(
        min_abs_effect=1.0, min_rel_effect=0.1, alpha=0.05, higher_is_better=False
    )
    lat_win = classify_operating_region(
        median_diff=-2.0,
        ci_low=-2.5,
        ci_high=-1.5,
        baseline_median=10.0,
        p_value=0.002,
        threshold=lat_thresh,
    )
    assert lat_win is OperatingRegion.WIN_STAT_AND_PRACTICAL


def test_compare_paired_and_batch_holm() -> None:
    strong_base = [100.0 + i * 0.1 for i in range(10)]
    strong_cand = [112.0 + i * 0.2 for i in range(10)]
    weak_base = [100.0 + i * 0.1 for i in range(10)]
    weak_cand = [100.05, 100.12, 100.28, 100.20, 100.41, 100.55, 100.62, 100.58, 100.82, 100.91]

    single = compare_paired(
        strong_base,
        strong_cand,
        name="throughput",
        threshold=PracticalThreshold(min_rel_effect=0.05),
        n_resamples=1000,
        seed=0,
    )
    assert single.region is OperatingRegion.WIN_STAT_AND_PRACTICAL
    assert single.p_holm is None

    batch = compare_batch(
        [
            ("strong", strong_base, strong_cand, PracticalThreshold(min_rel_effect=0.05)),
            ("marginal", weak_base, weak_cand, PracticalThreshold(min_rel_effect=0.05)),
            ("flat", strong_base, strong_base, PracticalThreshold(min_rel_effect=0.05)),
        ],
        n_resamples=1000,
        seed=0,
    )
    by_name = {item.name: item for item in batch}
    assert by_name["strong"].p_holm is not None
    assert by_name["strong"].region is OperatingRegion.WIN_STAT_AND_PRACTICAL
    assert by_name["flat"].region is OperatingRegion.INCONCLUSIVE
    assert by_name["marginal"].p_holm is not None
    assert by_name["marginal"].p_holm >= by_name["marginal"].wilcoxon.p_value
