"""Tests for Replay v0.1 comparison, exact tied stats, thermal gate, bisect, and CLI."""

from __future__ import annotations

import itertools
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from boylenet_bench.adapters import parse_llama_bench
from boylenet_bench.cli import main
from boylenet_bench.receipts import (
    BenchmarkTrial,
    HardwareMetadata,
    NvmlThermalSummary,
    ReceiptEnvelope,
    SkippedReason,
    TrialStatus,
    dump_json_strict,
    loads_json_strict,
)
from boylenet_bench.replay import (
    EXIT_INCONCLUSIVE,
    EXIT_OK,
    EXIT_REGRESSION,
    EXIT_THERMAL_REJECT,
    EXIT_USAGE,
    BisectPlanConfig,
    ThermalGateConfig,
    ThermalSample,
    _default_subprocess_runner,
    compare_receipts,
    evaluate_thermal_gate,
    infer_higher_is_better,
    mann_whitney_u,
    plan_bisect,
    render_replay_markdown,
    run_bisect,
    run_with_thermal_gate,
    unpaired_bootstrap_ci,
)
from boylenet_bench.stats import OperatingRegion, wilcoxon_signed_rank

REPO_ROOT = Path(__file__).resolve().parent.parent


def _receipt(
    *,
    run_id: str,
    git_sha: str,
    variant: str,
    trials: list[BenchmarkTrial],
) -> ReceiptEnvelope:
    return ReceiptEnvelope(
        run_id=run_id,
        created_utc="2026-12-20T00:00:00Z",
        git_sha=git_sha,
        hardware=HardwareMetadata(
            device_model="Synthetic Reference GPU",
            device_vendor="nvidia",
            device_count=1,
            vram_total_mib=24576.0,
        ),
        trials=tuple(trials),
    )


def _metric_trials(
    variant: str,
    workload: str,
    metric_map: dict[str, list[float]],
    *,
    seeds: list[int] | None = None,
    include_skip: bool = False,
) -> list[BenchmarkTrial]:
    lengths = {len(v) for v in metric_map.values()}
    assert len(lengths) == 1
    n = next(iter(lengths))
    trials: list[BenchmarkTrial] = []
    for i in range(n):
        trials.append(
            BenchmarkTrial(
                trial_id=f"{variant}-{workload}-{i}",
                variant=variant,
                workload=workload,
                status=TrialStatus.OK,
                seed=None if seeds is None else seeds[i],
                metrics={k: vals[i] for k, vals in metric_map.items()},
            )
        )
    if include_skip:
        trials.append(
            BenchmarkTrial(
                trial_id=f"{variant}-{workload}-thermal-skip",
                variant=variant,
                workload=workload,
                status=TrialStatus.REJECTED,
                skipped_reason=SkippedReason.REJECTED_THERMAL_THROTTLE,
                metrics={},
            )
        )
    return trials


def _brute_force_mw_exact_two_sided(base: list[float], cand: list[float]) -> float:
    combined = base + cand
    n1 = len(base)
    n_tot = len(combined)
    # Doubled average ranks
    order = sorted(range(n_tot), key=combined.__getitem__)
    r2 = [0] * n_tot
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and combined[order[j]] == combined[order[i]]:
            j += 1
        avg2 = i + 1 + j
        for k in range(i, j):
            r2[order[k]] = avg2
        i = j
    mu2 = n1 * (n_tot + 1)
    obs_dev = abs(sum(r2[:n1]) - mu2)
    total = 0
    extreme = 0
    for idx_tuple in itertools.combinations(range(n_tot), n1):
        total += 1
        if abs(sum(r2[idx] for idx in idx_tuple) - mu2) >= obs_dev:
            extreme += 1
    return extreme / total


def test_f1_exact_tied_mann_whitney_and_wilcoxon() -> None:
    # F1a: [10,10,11] vs [5,6,7,8] -> exact p = 2/35 = 0.057142857..., NOT 0.032313
    base = [10.0, 10.0, 11.0]
    cand = [5.0, 6.0, 7.0, 8.0]
    res = mann_whitney_u(base, cand)
    assert res.method == "exact_ties"
    assert res.has_ties is True
    assert math.isclose(res.p_value, 2.0 / 35.0, rel_tol=1e-12)
    assert res.p_value > 0.05

    # Cross-check against brute-force permutation enumeration with multiple ties
    b2 = [1.0, 2.0, 2.0, 4.0]
    c2 = [2.0, 3.0, 4.0, 5.0]
    res2 = mann_whitney_u(b2, c2)
    assert res2.method == "exact_ties"
    assert math.isclose(res2.p_value, _brute_force_mw_exact_two_sided(b2, c2), rel_tol=1e-12)

    # F1b: tied n=5 Wilcoxon -> exact two-sided p >= 0.0625, NOT 0.042168
    w_res = wilcoxon_signed_rank([10.0] * 5, [9.0, 9.0, 8.0, 7.0, 6.0])
    assert w_res.method == "exact_ties"
    assert w_res.has_ties is True
    assert math.isclose(w_res.p_value, 2.0 / 32.0, rel_tol=1e-12)
    assert w_res.p_value >= 0.0625

    # N6: exact Pratt signed-rank DP at small n ([0]*6 vs [0,1,2,3,4,5] -> p = 2/32 = 0.0625)
    p_res = wilcoxon_signed_rank(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        zero_method="pratt",
    )
    assert p_res.method == "exact_pratt"
    assert p_res.n_zeros == 1
    assert math.isclose(p_res.p_value, 2.0 / 32.0, rel_tol=1e-12)

    # Untied exact textbook check: [1,2,3] vs [4,5,6] => U=0, p = 0.1
    untied = mann_whitney_u([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert untied.method == "exact"
    assert untied.u_stat == pytest.approx(0.0)
    assert untied.p_value == pytest.approx(0.1)


def test_f2_adapted_five_rep_llama_bench_regression_confirms_exit_2() -> None:
    import json

    base_lb = parse_llama_bench(
        json.dumps(
            [
                {
                    "cpu_info": "Synthetic CPU",
                    "gpu_info": "",
                    "backends": "CPU",
                    "n_prompt": 0,
                    "n_gen": 128,
                    "samples_ts": [100.1, 100.3, 99.8, 100.5, 99.6],
                }
            ]
        ),
        variant="base",
    )
    cand_lb = parse_llama_bench(
        json.dumps(
            [
                {
                    "cpu_info": "Synthetic CPU",
                    "gpu_info": "",
                    "backends": "CPU",
                    "n_prompt": 0,
                    "n_gen": 128,
                    "samples_ts": [49.9, 50.2, 49.7, 50.4, 50.0],
                }
            ]
        ),
        variant="cand",
    )
    assert all(t.seed is None for t in base_lb.trials)
    assert all(t.seed is None for t in cand_lb.trials)
    report = compare_receipts(base_lb, cand_lb, practical_pct=3.0, n_resamples=1000, seed=0)
    assert report.results[0].mode == "unpaired"
    assert report.results[0].test_name == "mann_whitney_u"
    assert report.results[0].test_method_detail == "exact"
    assert report.overall_region is OperatingRegion.REGRESSION_CONFIRMED
    assert report.exit_code == EXIT_REGRESSION


def test_f11_infer_higher_is_better_tokenized_and_fail_closed() -> None:
    for higher in (
        "throughput_tok_s",
        "tokens_per_second",
        "requests_per_second",
        "samples_per_sec",
        "predicted_per_second",
        "bytes_per_s",
        "bandwidth_mib_s",
        "gib_s",
        "mib_s",
        "gflops",
        "gops",
        "gb_s",
        "ops_per_s",
        "ops",
        "avg_op",
        "min_op",
        "speedup",
    ):
        assert infer_higher_is_better(higher) is True, higher

    for lower in (
        "duration_ms",
        "time_s",
        "elapsed_sec",
        "runtime_seconds",
        "peak_mib",
        "vram_gib",
        "alloc_bytes",
        "energy_j",
        "power_w",
        "ms_per_step",
        "latency_per_sample",
        "time_per_seq",
        "energy_per_sample",
        "joules_per_sec",
        "errors_per_s",
        "https_failures",
        "ttft_custom",
        "tpot",
        "p99",
        "cycles",
        "cache_misses",
    ):
        assert infer_higher_is_better(lower) is False, lower

    assert infer_higher_is_better("my_custom_index") is None

    # Unknown metric fails closed in compare_receipts unless explicitly overridden
    b = _receipt(
        run_id="b",
        git_sha="aaa",
        variant="b",
        trials=_metric_trials("b", "w", {"mystery_metric": [1.0, 1.1, 0.9, 1.2, 1.0]}),
    )
    c = _receipt(
        run_id="c",
        git_sha="bbb",
        variant="c",
        trials=_metric_trials("c", "w", {"mystery_metric": [2.0, 2.1, 1.9, 2.2, 2.0]}),
    )
    with pytest.raises(ValueError, match="Unknown optimization direction"):
        compare_receipts(b, c, n_resamples=200)


def test_mann_whitney_asymptotic_and_unpaired_bootstrap() -> None:
    base = [10.0, 10.0, 10.2, 10.1, 9.9, 10.0, 10.3, 10.1, 9.8, 10.0]
    cand = [12.0, 12.1, 12.0, 12.2, 11.9, 12.1, 12.3, 12.0, 12.2, 12.1]
    res_asym = mann_whitney_u(base, cand, exact_max_pairs=10)
    assert res_asym.method == "asymptotic_ties"
    assert res_asym.p_value < 1e-3

    b1 = unpaired_bootstrap_ci(
        [10.0, 10.1, 10.2], [12.0, 12.1, 12.2, 12.3], n_resamples=500, seed=9
    )
    b2 = unpaired_bootstrap_ci(
        [10.0, 10.1, 10.2], [12.0, 12.1, 12.2, 12.3], n_resamples=500, seed=9
    )
    assert b1 == b2
    assert b1.n_baseline == 3
    assert b1.n_candidate == 4
    assert b1.ci_low > 1.5


def test_compare_receipts_regions_holm_and_f10_practical_regression() -> None:
    seeds = list(range(8))
    base = _receipt(
        run_id="base",
        git_sha="111111111111",
        variant="base",
        trials=_metric_trials(
            "base",
            "decode",
            {
                "throughput_tok_s": [100.0, 101.0, 99.5, 100.5, 100.2, 99.8, 100.8, 100.1],
                "latency_ms": [10.0, 9.9, 10.1, 10.0, 10.2, 9.8, 10.0, 10.1],
            },
            seeds=seeds,
            include_skip=True,
        ),
    )
    reg_cand = _receipt(
        run_id="reg",
        git_sha="222222222222",
        variant="cand",
        trials=_metric_trials(
            "cand",
            "decode",
            {
                "throughput_tok_s": [88.0, 89.0, 87.5, 88.5, 88.2, 87.8, 88.8, 88.1],
                "latency_ms": [11.5, 11.4, 11.6, 11.5, 11.7, 11.3, 11.5, 11.6],
            },
            seeds=seeds,
        ),
    )
    reg_report = compare_receipts(base, reg_cand, practical_pct=3.0, n_resamples=1000, seed=0)
    assert reg_report.overall_region is OperatingRegion.REGRESSION_CONFIRMED
    assert reg_report.exit_code == EXIT_REGRESSION
    assert reg_report.bisect_exit_code == EXIT_REGRESSION
    assert reg_report.baseline_non_ok_counts == {"REJECTED_THERMAL_THROTTLE": 1}
    assert all(r.mode == "paired" for r in reg_report.results)
    md = render_replay_markdown(reg_report)
    assert "REGRESSION_CONFIRMED" in md
    assert "p_holm" in md
    assert "REJECTED_THERMAL_THROTTLE" in md

    # F10: statistically significant -0.1% shift under practical_pct=3.0 is NOT REGRESSION_CONFIRMED
    tiny_base = _receipt(
        run_id="tb",
        git_sha="aaa",
        variant="b",
        trials=_metric_trials(
            "b",
            "decode",
            {"throughput_tok_s": [1000.0 + i * 0.01 for i in range(12)]},
            seeds=list(range(12)),
        ),
    )
    tiny_cand = _receipt(
        run_id="tc",
        git_sha="bbb",
        variant="c",
        trials=_metric_trials(
            "c",
            "decode",
            {"throughput_tok_s": [999.0 + i * 0.01 for i in range(12)]},
            seeds=list(range(12)),
        ),
    )
    tiny_report = compare_receipts(tiny_base, tiny_cand, practical_pct=3.0, n_resamples=1000)
    assert tiny_report.results[0].p_holm < 0.05
    assert tiny_report.overall_region is OperatingRegion.INCONCLUSIVE
    assert tiny_report.exit_code == EXIT_OK
    assert tiny_report.bisect_exit_code == EXIT_INCONCLUSIVE
    assert tiny_report.results[0].note == "stat_sig_negative_below_practical_threshold"

    # N4: regression from 0.0 baseline (0 -> ~5.8 errors_per_s) MUST return REGRESSION_CONFIRMED
    zero_base = _receipt(
        run_id="zb",
        git_sha="aaa",
        variant="b",
        trials=_metric_trials("b", "w", {"errors_per_s": [0.0] * 6}),
    )
    nonzero_cand = _receipt(
        run_id="zc",
        git_sha="bbb",
        variant="c",
        trials=_metric_trials("c", "w", {"errors_per_s": [5.5, 5.7, 5.8, 5.9, 6.0, 6.2]}),
    )
    zero_report = compare_receipts(zero_base, nonzero_cand, practical_pct=3.0, n_resamples=500)
    assert zero_report.overall_region is OperatingRegion.REGRESSION_CONFIRMED
    assert zero_report.exit_code == EXIT_REGRESSION

    # Holm-Bonferroni flip test: 2 metrics where raw p < 0.05 flips to p_holm >= 0.05
    hb = _receipt(
        run_id="hb",
        git_sha="1",
        variant="b",
        trials=_metric_trials(
            "b",
            "w",
            {
                "throughput_tok_s": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                "bandwidth_gb_s": [20.0, 20.0, 20.0, 20.0, 20.0, 20.0],
            },
            seeds=list(range(6)),
        ),
    )
    hc = _receipt(
        run_id="hc",
        git_sha="2",
        variant="c",
        trials=_metric_trials(
            "c",
            "w",
            {
                # All 6 positive untied -> exact two-sided p = 2/64 = 0.03125; *2 Holm = 0.0625
                "throughput_tok_s": [11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                "bandwidth_gb_s": [21.0, 22.0, 23.0, 24.0, 25.0, 26.0],
            },
            seeds=list(range(6)),
        ),
    )
    holm_rep = compare_receipts(hb, hc, practical_pct=3.0, n_resamples=500)
    assert all(r.p_value < 0.05 for r in holm_rep.results)
    assert all(r.p_holm >= 0.05 for r in holm_rep.results)
    assert holm_rep.overall_region is OperatingRegion.INCONCLUSIVE

    # Win practical (>3%) and win marginal (<3%)
    win_cand = _receipt(
        run_id="win",
        git_sha="444444444444",
        variant="cand",
        trials=_metric_trials(
            "cand",
            "decode",
            {
                "throughput_tok_s": [110.0, 111.0, 109.5, 110.5, 110.2, 109.8, 110.8, 110.1],
                "latency_ms": [9.0, 8.9, 9.1, 9.0, 9.2, 8.8, 9.0, 9.1],
            },
            seeds=seeds,
        ),
    )
    win_report = compare_receipts(base, win_cand, practical_pct=3.0, n_resamples=1000, seed=0)
    assert win_report.overall_region is OperatingRegion.WIN_STAT_AND_PRACTICAL
    assert win_report.exit_code == EXIT_OK

    marg_cand = _receipt(
        run_id="marg",
        git_sha="555555555555",
        variant="cand",
        trials=_metric_trials(
            "cand",
            "decode",
            {
                "throughput_tok_s": [101.0, 102.0, 100.5, 101.5, 101.2, 100.8, 101.8, 101.1],
                "latency_ms": [9.9, 9.8, 10.0, 9.9, 10.1, 9.7, 9.9, 10.0],
            },
            seeds=seeds,
        ),
    )
    marg_report = compare_receipts(base, marg_cand, practical_pct=3.0, n_resamples=1000, seed=0)
    assert marg_report.overall_region is OperatingRegion.WIN_STAT_MARGINAL
    assert marg_report.exit_code == EXIT_OK


def test_f8_f14_f18_variant_isolation_seed_conflict_and_md_escaping() -> None:
    # F8: refuse multi-variant receipt unless filtered or grouped by variant
    mixed = _receipt(
        run_id="mix",
        git_sha="1",
        variant="base",
        trials=_metric_trials("base", "w", {"tok_s": [100.0, 101.0, 99.0, 100.5, 100.2]})
        + _metric_trials("cand", "w", {"tok_s": [50.0, 51.0, 49.0, 50.5, 50.2]}),
    )
    single_c = _receipt(
        run_id="c",
        git_sha="2",
        variant="cand",
        trials=_metric_trials("cand", "w", {"tok_s": [99.0, 100.0, 98.0, 100.2, 99.5]}),
    )
    with pytest.raises(ValueError, match="multiple OK variants"):
        compare_receipts(mixed, single_c, n_resamples=200)

    filtered = compare_receipts(mixed, single_c, variant="cand", n_resamples=200)
    assert filtered.results[0].mode == "unpaired"
    assert filtered.results[0].baseline.median == pytest.approx(50.2)

    grouped = compare_receipts(mixed, mixed, group_by_variant=True, n_resamples=200)
    assert {r.variant for r in grouped.results} == {"base", "cand"}

    # F14: explicit pairing="paired" refuses conflicting seeds
    s1 = _receipt(
        run_id="s1",
        git_sha="1",
        variant="b",
        trials=_metric_trials("b", "w", {"tok_s": [10.0, 11.0, 12.0]}, seeds=[1, 2, 3]),
    )
    s2 = _receipt(
        run_id="s2",
        git_sha="2",
        variant="c",
        trials=_metric_trials("c", "w", {"tok_s": [12.0, 13.0, 14.0]}, seeds=[4, 5, 6]),
    )
    with pytest.raises(ValueError, match="mismatched"):
        compare_receipts(s1, s2, pairing="paired", n_resamples=200)

    # F18: escape pipe/backtick/newline in Markdown table cells
    evil_b = _receipt(
        run_id="eb",
        git_sha="1",
        variant="b",
        trials=_metric_trials("b", "cmd|foo`bar\nbaz", {"time_s": [1.0, 1.0, 1.0, 1.0, 1.0]}),
    )
    evil_c = _receipt(
        run_id="ec",
        git_sha="2",
        variant="c",
        trials=_metric_trials("c", "cmd|foo`bar\nbaz", {"time_s": [2.0, 2.0, 2.0, 2.0, 2.0]}),
    )
    md = render_replay_markdown(compare_receipts(evil_b, evil_c, n_resamples=200))
    assert r"cmd\|foo'bar baz" in md


def test_f3_f20a_thermal_gate_controls_and_wrapper() -> None:
    cfg = ThermalGateConfig(max_start_temp_c=50.0, require_pstate="P8", max_peak_temp_c=82.0)

    clean_pre = ThermalSample(
        temp_c=42.0, pstate="P8", sw_thermal_slowdown=False, hw_thermal_slowdown=False
    )
    clean_post = ThermalSample(
        temp_c=71.0, pstate="P0", sw_thermal_slowdown=False, hw_thermal_slowdown=False
    )
    ok = evaluate_thermal_gate(cfg, pre_sample=clean_pre, post_samples=(clean_post,))
    assert ok.passed is True
    assert ok.recommended_status is TrialStatus.OK
    assert ok.recommended_skipped_reason is None

    # F3: missing hw_thermal_slowdown fails closed symmetrically with sw_thermal_slowdown
    hw_missing = evaluate_thermal_gate(
        cfg, pre_sample=ThermalSample(temp_c=42.0, pstate="P8", sw_thermal_slowdown=False)
    )
    assert hw_missing.passed is False
    assert any("hw_thermal_slowdown missing" in r for r in hw_missing.reasons)

    # F20a: strict bool check in ThermalSample.from_dict rejects int 0 / 2
    with pytest.raises(ValueError, match="must be a bool"):
        ThermalSample.from_dict({"temp_c": 42.0, "sw_thermal_slowdown": 2})
    with pytest.raises(ValueError, match="must be a bool"):
        ThermalSample.from_dict({"temp_c": 42.0, "hw_thermal_slowdown": 0})

    # Hot pre-sample skipped
    hot = evaluate_thermal_gate(
        cfg,
        pre_sample=ThermalSample(
            temp_c=61.0, pstate="P8", sw_thermal_slowdown=False, hw_thermal_slowdown=False
        ),
    )
    assert hot.passed is False
    assert hot.recommended_status is TrialStatus.SKIPPED
    assert hot.recommended_skipped_reason is SkippedReason.SKIPPED_THERMAL

    # Missing pstate, sw, and hw fail closed (3 reasons)
    missing = evaluate_thermal_gate(cfg, pre_sample=ThermalSample(temp_c=42.0))
    assert missing.passed is False
    assert len(missing.reasons) == 3

    # SW thermal slowdown rejected
    sw_throttled = evaluate_thermal_gate(
        cfg,
        pre_sample=clean_pre,
        post_samples=(
            ThermalSample(temp_c=78.0, sw_thermal_slowdown=True, hw_thermal_slowdown=False),
        ),
    )
    assert sw_throttled.passed is False
    assert sw_throttled.recommended_status is TrialStatus.REJECTED
    assert sw_throttled.recommended_skipped_reason is SkippedReason.REJECTED_THERMAL_THROTTLE

    # NVML summary throttle rejected
    nvml_bad = NvmlThermalSummary(
        start_temp_c=43.0,
        end_temp_c=76.0,
        peak_temp_c=84.0,
        throttle_events=2,
        throttle_reasons=("sw_thermal_slowdown",),
    )
    nvml_verdict = evaluate_thermal_gate(cfg, pre_sample=clean_pre, nvml_summary=nvml_bad)
    assert nvml_verdict.passed is False
    assert nvml_verdict.recommended_skipped_reason is SkippedReason.REJECTED_THERMAL_THROTTLE

    # Wrapper skips workload on impure pre-sample
    called = False

    def _never_run() -> str:
        nonlocal called
        called = True
        return "ran"

    verdict, result = run_with_thermal_gate(
        cfg,
        sample_fn=lambda: ThermalSample(
            temp_c=65.0, pstate="P0", sw_thermal_slowdown=False, hw_thermal_slowdown=False
        ),
        workload_fn=_never_run,
    )
    assert verdict.passed is False
    assert called is False
    assert result is None

    # Wrapper detects post-run throttle honestly
    samples = iter([clean_pre, ThermalSample(temp_c=80.0, sw_thermal_slowdown=True)])
    verdict2, result2 = run_with_thermal_gate(
        cfg,
        sample_fn=lambda: next(samples),
        workload_fn=lambda: "measured",
    )
    assert verdict2.passed is False
    assert verdict2.recommended_skipped_reason is SkippedReason.REJECTED_THERMAL_THROTTLE
    assert result2 == "measured"


def test_f5_f5b_f6_f12_f13_bisect_safety_and_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    repo.mkdir()
    wt_root.mkdir()

    # F5: relative paths are resolved and stored as absolute paths
    monkeypatch.chdir(tmp_path)
    rel_cfg = BisectPlanConfig(
        repo_path=Path("repo"),
        good_ref="  origin/main  ",
        bad_ref="  HEAD  ",
        bench_command=("pytest", "-q"),
        worktree_root=Path("worktrees"),
    )
    assert rel_cfg.repo_path == repo.resolve()
    assert rel_cfg.worktree_root == wt_root.resolve()
    assert rel_cfg.good_ref == "origin/main"  # F13 stripped
    assert rel_cfg.bad_ref == "HEAD"

    # Refuse worktree_root inside repo_path
    with pytest.raises(ValueError, match="isolated outside"):
        BisectPlanConfig(
            repo_path=repo,
            good_ref="good",
            bad_ref="bad",
            bench_command=("pytest", "-q"),
            worktree_root=repo / "nested",
        )

    # Refuse git option injection and traversal
    with pytest.raises(ValueError, match="option injection"):
        BisectPlanConfig(
            repo_path=repo,
            good_ref="--upload-pack=bad",
            bad_ref="bad",
            bench_command=("pytest", "-q"),
            worktree_root=wt_root,
        )
    with pytest.raises(ValueError, match="forbidden ref sequence"):
        BisectPlanConfig(
            repo_path=repo,
            good_ref="a..b",
            bad_ref="bad",
            bench_command=("pytest", "-q"),
            worktree_root=wt_root,
        )

    # F5b: reject path traversal in commits list
    with pytest.raises(ValueError, match="safe commit SHA/token"):
        plan_bisect(rel_cfg, commits=["../../escape1", "../../escape2"])

    # F12: default subprocess runner scrubs GIT_* env vars
    monkeypatch.setenv("GIT_DIR", "/nonexistent-git-dir")
    env_proc = _default_subprocess_runner(
        ["python3", "-c", "import os; print(os.environ.get('GIT_DIR', 'CLEAN'))"],
        tmp_path,
    )
    assert env_proc.stdout.strip() == "CLEAN"

    commits = ["c0001", "c0002", "c0003", "c0004", "c0005", "c0006"]
    recorded_cmds: list[list[str]] = []

    def _mock_runner(cmd: Sequence[str], _cwd: Path | None) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if "rev-list" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(commits) + "\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    dry_cfg = BisectPlanConfig(
        repo_path=repo,
        good_ref="origin/main",
        bad_ref="c0006",
        bench_command=("python3", "bench.py"),
        worktree_root=wt_root,
        baseline_receipt=tmp_path / "base.json",
        dry_run=True,
    )
    plan = plan_bisect(dry_cfg, runner=_mock_runner)
    assert "--is-ancestor" in recorded_cmds[0]
    assert "--first-parent" in recorded_cmds[1]
    assert "--ancestry-path" in recorded_cmds[1]
    assert plan.planned_steps[0].compare_cmd is not None
    assert "--bisect-exit-codes" in plan.planned_steps[0].compare_cmd
    assert all(Path(s.worktree_path).is_relative_to(wt_root.resolve()) for s in plan.planned_steps)
    all_step_cmds = [
        tok
        for step in plan.planned_steps
        for cmd in (step.worktree_add_cmd, step.bench_cmd, step.compare_cmd or ())
        for tok in cmd
    ]
    assert "reset" not in all_step_cmds
    assert "stash" not in all_step_cmds

    # F6: all-good evaluator MUST return no_regression (never falsely blame commits[-1])
    live_cfg = BisectPlanConfig(
        repo_path=repo,
        good_ref="origin/main",
        bad_ref="c0006",
        bench_command=("python3", "bench.py"),
        worktree_root=wt_root,
        dry_run=False,
    )
    no_reg = run_bisect(
        live_cfg,
        commits=commits,
        runner=_mock_runner,
        evaluate_commit=lambda _sha, _wt: EXIT_OK,
    )
    assert no_reg.status == "no_regression"
    assert no_reg.culprit_commit is None

    # F6: INCONCLUSIVE (exit 4) aborts cleanly, never treated as good
    inc_res = run_bisect(
        live_cfg,
        commits=commits,
        runner=_mock_runner,
        evaluate_commit=lambda sha, _wt: (
            EXIT_REGRESSION
            if sha == "c0006"
            else (EXIT_OK if sha == "origin/main" else EXIT_INCONCLUSIVE)
        ),
    )
    assert inc_res.status == "aborted"
    assert inc_res.culprit_commit is None
    assert inc_res.probes[-1].verdict == "inconclusive"

    # F6: simulated binary search probes endpoints & pinpoints c0004 (incl. good_ref with '/')
    bad_set = {"c0004", "c0005", "c0006"}
    res = run_bisect(
        live_cfg,
        commits=commits,
        runner=_mock_runner,
        evaluate_commit=lambda sha, _wt: EXIT_REGRESSION if sha in bad_set else EXIT_OK,
    )
    assert res.status == "found"
    assert res.culprit_commit == "c0004"

    # F6: 1-commit range actually probes the commit
    one_res = run_bisect(
        live_cfg,
        commits=["c0001"],
        runner=_mock_runner,
        evaluate_commit=lambda sha, _wt: EXIT_REGRESSION if sha == "c0001" else EXIT_OK,
    )
    assert one_res.status == "found"
    assert one_res.culprit_commit == "c0001"
    assert len(one_res.probes) == 2

    # Non-ancestor fails closed in plan_bisect
    def _non_anc_runner(cmd: Sequence[str], _cwd: Path | None) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="not ancestor")

    with pytest.raises(RuntimeError, match="not an ancestor"):
        plan_bisect(dry_cfg, runner=_non_anc_runner)


def test_f4_cli_replay_end_to_end_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixtures = REPO_ROOT / "tests" / "fixtures" / "replay"

    # F4: argparse usage error exits EX_USAGE (64), NEVER 2 (REGRESSION_CONFIRMED)
    with pytest.raises(SystemExit) as exc_info:
        main(["replay", "compare", "--bogus-flag"])
    assert exc_info.value.code == EXIT_USAGE
    assert exc_info.value.code != EXIT_REGRESSION

    # adapt
    adapted = tmp_path / "adapted.json"
    rc_adapt = main(
        [
            "replay",
            "adapt",
            "--adapter",
            "llama-bench",
            "--input",
            str(fixtures / "llama_bench_sample.json"),
            "--out",
            str(adapted),
            "--variant",
            "cand",
        ]
    )
    assert rc_adapt == EXIT_OK
    capsys.readouterr()

    # export-bmf
    bmf_out = tmp_path / "bmf.json"
    rc_bmf = main(["replay", "export-bmf", str(adapted), "--out", str(bmf_out)])
    assert rc_bmf == EXIT_OK
    assert "pp512" in loads_json_strict(bmf_out.read_text(encoding="utf-8"))

    # compare (regression -> exit 2, inconclusive -> exit 0)
    seeds = list(range(8))
    base_file = tmp_path / "base.json"
    reg_file = tmp_path / "reg.json"
    inc_file = tmp_path / "inc.json"
    json_out = tmp_path / "cmp.json"
    md_out = tmp_path / "cmp.md"
    dump_json_strict(
        _receipt(
            run_id="b",
            git_sha="aaa",
            variant="b",
            trials=_metric_trials(
                "b",
                "w",
                {"tok_s": [100.0, 100.5, 99.8, 100.2, 100.1, 99.9, 100.4, 100.0]},
                seeds=seeds,
            ),
        ).to_dict(),
        base_file,
    )
    dump_json_strict(
        _receipt(
            run_id="r",
            git_sha="bbb",
            variant="r",
            trials=_metric_trials(
                "r",
                "w",
                {"tok_s": [85.0, 85.5, 84.8, 85.2, 85.1, 84.9, 85.4, 85.0]},
                seeds=seeds,
            ),
        ).to_dict(),
        reg_file,
    )
    dump_json_strict(
        _receipt(
            run_id="i",
            git_sha="ccc",
            variant="i",
            trials=_metric_trials(
                "i",
                "w",
                {"tok_s": [100.1, 99.9, 100.0, 100.2, 99.8, 100.0, 100.1, 99.9]},
                seeds=seeds,
            ),
        ).to_dict(),
        inc_file,
    )

    rc_reg = main(
        [
            "replay",
            "compare",
            "--baseline",
            str(base_file),
            "--candidate",
            str(reg_file),
            "--practical-pct",
            "3.0",
            "--n-resamples",
            "500",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
            "--json",
        ]
    )
    assert rc_reg == EXIT_REGRESSION
    reg_payload = loads_json_strict(capsys.readouterr().out)
    assert reg_payload["overall_region"] == "REGRESSION_CONFIRMED"
    assert md_out.exists()
    assert json_out.exists()

    rc_inc = main(
        [
            "replay",
            "compare",
            "--baseline",
            str(base_file),
            "--candidate",
            str(inc_file),
            "--practical-pct",
            "3.0",
            "--n-resamples",
            "500",
        ]
    )
    assert rc_inc == EXIT_OK
    assert "INCONCLUSIVE" in capsys.readouterr().out

    # N5: --bisect-exit-codes emits EXIT_INCONCLUSIVE (4) on INCONCLUSIVE
    rc_inc_bisect = main(
        [
            "replay",
            "compare",
            "--baseline",
            str(base_file),
            "--candidate",
            str(inc_file),
            "--practical-pct",
            "3.0",
            "--n-resamples",
            "500",
            "--bisect-exit-codes",
        ]
    )
    assert rc_inc_bisect == EXIT_INCONCLUSIVE
    capsys.readouterr()

    # bisect-plan offline
    rc_bp = main(
        [
            "replay",
            "bisect-plan",
            "--repo",
            str(tmp_path / "repo"),
            "--worktree-root",
            str(tmp_path / "wt"),
            "--good",
            "c0",
            "--bad",
            "c4",
            "--commits",
            "c1,c2,c3,c4",
            "--bench-cmd",
            "python3 bench.py",
            "--json",
        ]
    )
    assert rc_bp == EXIT_OK
    bp_payload = loads_json_strict(capsys.readouterr().out)
    assert bp_payload["dry_run"] is True
    assert bp_payload["estimated_steps"] == 4

    # check-thermal pass (0) & reject (3 = EXIT_THERMAL_REJECT, never colliding with 2)
    therm_ok = tmp_path / "therm_ok.json"
    therm_bad = tmp_path / "therm_bad.json"
    dump_json_strict(
        {
            "pre_sample": {
                "temp_c": 41.0,
                "pstate": "P8",
                "sw_thermal_slowdown": False,
                "hw_thermal_slowdown": False,
            },
            "post_samples": [
                {
                    "temp_c": 69.0,
                    "pstate": "P0",
                    "sw_thermal_slowdown": False,
                    "hw_thermal_slowdown": False,
                }
            ],
        },
        therm_ok,
    )
    dump_json_strict(
        {
            "pre_sample": {
                "temp_c": 41.0,
                "pstate": "P8",
                "sw_thermal_slowdown": False,
                "hw_thermal_slowdown": False,
            },
            "post_samples": [
                {
                    "temp_c": 85.0,
                    "pstate": "P0",
                    "sw_thermal_slowdown": True,
                    "hw_thermal_slowdown": False,
                }
            ],
        },
        therm_bad,
    )
    assert main(["replay", "check-thermal", str(therm_ok), "--json"]) == EXIT_OK
    capsys.readouterr()
    assert main(["replay", "check-thermal", str(therm_bad), "--json"]) == EXIT_THERMAL_REJECT
    assert loads_json_strict(capsys.readouterr().out)["recommended_skipped_reason"] == (
        "REJECTED_THERMAL_THROTTLE"
    )
