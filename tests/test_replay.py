"""Tests for Replay v0.1 comparison, thermal gate, bisect planner, and CLI."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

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
    BisectPlanConfig,
    ThermalGateConfig,
    ThermalSample,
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
from boylenet_bench.stats import OperatingRegion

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


def test_infer_higher_is_better_directions() -> None:
    assert infer_higher_is_better("throughput_tok_s") is True
    assert infer_higher_is_better("gflops") is True
    assert infer_higher_is_better("gb_s") is True
    assert infer_higher_is_better("ops_per_s") is True
    assert infer_higher_is_better("duration_ms") is False
    assert infer_higher_is_better("time_s") is False
    assert infer_higher_is_better("energy_j") is False
    assert infer_higher_is_better("power_w") is False


def test_mann_whitney_exact_and_asymptotic_and_unpaired_bootstrap() -> None:
    # Textbook exact two-sided check: [1,2,3] vs [4,5,6] => U=0, p = 2 / C(6,3) = 0.1
    res = mann_whitney_u([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert res.method == "exact"
    assert res.u_stat == pytest.approx(0.0)
    assert res.p_value == pytest.approx(0.1)

    # Larger sample with ties exercises asymptotic_ties path
    base = [10.0, 10.0, 10.2, 10.1, 9.9, 10.0, 10.3, 10.1, 9.8, 10.0]
    cand = [12.0, 12.1, 12.0, 12.2, 11.9, 12.1, 12.3, 12.0, 12.2, 12.1]
    res_asym = mann_whitney_u(base, cand, exact_max_pairs=10)
    assert res_asym.method == "asymptotic_ties"
    assert res_asym.p_value < 1e-3

    # Deterministic seeded unpaired bootstrap with unequal lengths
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


def test_compare_receipts_regression_and_inconclusive_and_wins() -> None:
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
    assert reg_report.exit_code == 2
    assert reg_report.baseline_non_ok_counts == {"REJECTED_THERMAL_THROTTLE": 1}
    assert all(r.mode == "paired" for r in reg_report.results)
    md = render_replay_markdown(reg_report)
    assert "REGRESSION_CONFIRMED" in md
    assert "p_holm" in md
    assert "REJECTED_THERMAL_THROTTLE" in md

    # Inconclusive control (noisy overlapping series -> never false-alarms!)
    inc_cand = _receipt(
        run_id="inc",
        git_sha="333333333333",
        variant="cand",
        trials=_metric_trials(
            "cand",
            "decode",
            {
                "throughput_tok_s": [100.3, 99.9, 100.1, 100.2, 99.7, 100.0, 100.5, 99.8],
                "latency_ms": [10.05, 9.95, 10.02, 10.01, 10.15, 9.85, 10.03, 10.08],
            },
            seeds=seeds,
        ),
    )
    inc_report = compare_receipts(base, inc_cand, practical_pct=3.0, n_resamples=1000, seed=0)
    assert inc_report.overall_region is OperatingRegion.INCONCLUSIVE
    assert inc_report.exit_code == 0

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
    assert win_report.exit_code == 0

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
    assert marg_report.exit_code == 0


def test_compare_receipts_unpaired_and_unmatched_disclosure() -> None:
    base = _receipt(
        run_id="b",
        git_sha="aaa111",
        variant="b",
        trials=_metric_trials(
            "b",
            "w",
            {
                "time_s": [1.00, 1.01, 0.99, 1.02, 1.00],
                "base_only": [1.0, 1.0, 1.0, 1.0, 1.0],
            },
        ),
    )
    cand = _receipt(
        run_id="c",
        git_sha="bbb222",
        variant="c",
        trials=_metric_trials(
            "c",
            "w",
            {
                "time_s": [1.20, 1.21, 1.19, 1.22, 1.20, 1.23, 1.18],
                "cand_only": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            },
        ),
    )
    report = compare_receipts(base, cand, practical_pct=3.0, n_resamples=1000, seed=3)
    assert report.results[0].mode == "unpaired"
    assert report.results[0].test_name == "mann_whitney_u"
    assert report.overall_region is OperatingRegion.REGRESSION_CONFIRMED
    assert report.exit_code == 2
    assert report.unmatched_baseline == ("w:base_only",)
    assert report.unmatched_candidate == ("w:cand_only",)


def test_thermal_gate_controls_and_wrapper() -> None:
    cfg = ThermalGateConfig(max_start_temp_c=50.0, require_pstate="P8", max_peak_temp_c=82.0)

    clean_pre = ThermalSample(temp_c=42.0, pstate="P8", sw_thermal_slowdown=False)
    clean_post = ThermalSample(temp_c=71.0, pstate="P0", sw_thermal_slowdown=False)
    ok = evaluate_thermal_gate(cfg, pre_sample=clean_pre, post_samples=(clean_post,))
    assert ok.passed is True
    assert ok.recommended_status is TrialStatus.OK
    assert ok.recommended_skipped_reason is None

    # Hot pre-sample skipped
    hot = evaluate_thermal_gate(
        cfg, pre_sample=ThermalSample(temp_c=61.0, pstate="P8", sw_thermal_slowdown=False)
    )
    assert hot.passed is False
    assert hot.recommended_status is TrialStatus.SKIPPED
    assert hot.recommended_skipped_reason is SkippedReason.SKIPPED_THERMAL

    # Wrong P-state skipped
    wrong_ps = evaluate_thermal_gate(
        cfg, pre_sample=ThermalSample(temp_c=42.0, pstate="P0", sw_thermal_slowdown=False)
    )
    assert wrong_ps.passed is False
    assert wrong_ps.recommended_skipped_reason is SkippedReason.SKIPPED_THERMAL

    # Missing pstate and missing sw_thermal_slowdown fail closed
    missing = evaluate_thermal_gate(cfg, pre_sample=ThermalSample(temp_c=42.0))
    assert missing.passed is False
    assert len(missing.reasons) == 2

    # SW thermal slowdown rejected
    sw_throttled = evaluate_thermal_gate(
        cfg,
        pre_sample=clean_pre,
        post_samples=(ThermalSample(temp_c=78.0, sw_thermal_slowdown=True),),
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
        sample_fn=lambda: ThermalSample(temp_c=65.0, pstate="P0", sw_thermal_slowdown=False),
        workload_fn=_never_run,
    )
    assert verdict.passed is False
    assert called is False
    assert result is None

    # Wrapper detects post-run throttle honestly
    samples = iter(
        [
            ThermalSample(temp_c=42.0, pstate="P8", sw_thermal_slowdown=False),
            ThermalSample(temp_c=80.0, pstate="P0", sw_thermal_slowdown=True),
        ]
    )
    verdict2, result2 = run_with_thermal_gate(
        cfg,
        sample_fn=lambda: next(samples),
        workload_fn=lambda: "measured",
    )
    assert verdict2.passed is False
    assert verdict2.recommended_skipped_reason is SkippedReason.REJECTED_THERMAL_THROTTLE
    assert result2 == "measured"


def test_bisect_planner_safety_and_mocked_runner(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    repo.mkdir()
    wt_root.mkdir()

    # Refuse worktree_root inside repo_path
    with pytest.raises(ValueError, match="isolated outside"):
        BisectPlanConfig(
            repo_path=repo,
            good_ref="good",
            bad_ref="bad",
            bench_command=("pytest", "-q"),
            worktree_root=repo / "nested",
        )

    # Refuse git option injection
    with pytest.raises(ValueError, match="option injection"):
        BisectPlanConfig(
            repo_path=repo,
            good_ref="--upload-pack=bad",
            bad_ref="bad",
            bench_command=("pytest", "-q"),
            worktree_root=wt_root,
        )

    commits = ["c0001", "c0002", "c0003", "c0004", "c0005", "c0006"]
    recorded_cmds: list[list[str]] = []

    def _mock_runner(cmd: Sequence[str], _cwd: Path | None) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if "rev-list" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(commits) + "\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    dry_cfg = BisectPlanConfig(
        repo_path=repo,
        good_ref="g0",
        bad_ref="c0006",
        bench_command=("python3", "bench.py"),
        worktree_root=wt_root,
        baseline_receipt=tmp_path / "base.json",
        dry_run=True,
    )
    plan = plan_bisect(dry_cfg, runner=_mock_runner)
    assert plan.dry_run is True
    assert len(plan.commits) == 6
    assert plan.estimated_steps == 3
    assert plan.first_midpoint_commit == "c0003"
    assert len(recorded_cmds) == 1  # read-only rev-list only
    all_step_cmds = [
        tok
        for step in plan.planned_steps
        for cmd in (step.worktree_add_cmd, step.bench_cmd, step.compare_cmd or ())
        for tok in cmd
    ]
    assert "reset" not in all_step_cmds
    assert "stash" not in all_step_cmds

    # Simulated binary search pinpoints c0004 as first bad commit
    live_cfg = BisectPlanConfig(
        repo_path=repo,
        good_ref="g0",
        bad_ref="c0006",
        bench_command=("python3", "bench.py"),
        worktree_root=wt_root,
        dry_run=False,
    )
    bad_set = {"c0004", "c0005", "c0006"}
    res = run_bisect(
        live_cfg,
        commits=commits,
        runner=_mock_runner,
        evaluate_commit=lambda sha, _wt: 2 if sha in bad_set else 0,
    )
    assert res.status == "found"
    assert res.culprit_commit == "c0004"

    # Aborts cleanly when evaluator returns thermal/harness error (exit 1)
    aborted = run_bisect(
        live_cfg,
        commits=commits,
        runner=_mock_runner,
        evaluate_commit=lambda _sha, _wt: 1,
    )
    assert aborted.status == "aborted"
    assert aborted.culprit_commit is None


def test_cli_replay_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixtures = REPO_ROOT / "tests" / "fixtures" / "replay"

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
    assert rc_adapt == 0
    capsys.readouterr()

    # export-bmf
    bmf_out = tmp_path / "bmf.json"
    rc_bmf = main(["replay", "export-bmf", str(adapted), "--out", str(bmf_out)])
    assert rc_bmf == 0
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
                "r", "w", {"tok_s": [85.0, 85.5, 84.8, 85.2, 85.1, 84.9, 85.4, 85.0]}, seeds=seeds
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
    assert rc_reg == 2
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
    assert rc_inc == 0
    assert "INCONCLUSIVE" in capsys.readouterr().out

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
    assert rc_bp == 0
    bp_payload = loads_json_strict(capsys.readouterr().out)
    assert bp_payload["dry_run"] is True
    assert bp_payload["estimated_steps"] == 2

    # check-thermal pass (0) & reject (2)
    therm_ok = tmp_path / "therm_ok.json"
    therm_bad = tmp_path / "therm_bad.json"
    dump_json_strict(
        {
            "pre_sample": {"temp_c": 41.0, "pstate": "P8", "sw_thermal_slowdown": False},
            "post_samples": [{"temp_c": 69.0, "pstate": "P0", "sw_thermal_slowdown": False}],
        },
        therm_ok,
    )
    dump_json_strict(
        {
            "pre_sample": {"temp_c": 41.0, "pstate": "P8", "sw_thermal_slowdown": False},
            "post_samples": [{"temp_c": 85.0, "pstate": "P0", "sw_thermal_slowdown": True}],
        },
        therm_bad,
    )
    assert main(["replay", "check-thermal", str(therm_ok), "--json"]) == 0
    capsys.readouterr()
    assert main(["replay", "check-thermal", str(therm_bad), "--json"]) == 2
    assert loads_json_strict(capsys.readouterr().out)["recommended_skipped_reason"] == (
        "REJECTED_THERMAL_THROTTLE"
    )
