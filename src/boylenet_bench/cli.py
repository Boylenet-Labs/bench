"""Command-line interface for boylenet-bench."""

from __future__ import annotations

import argparse
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from boylenet_bench import __version__
from boylenet_bench.abba_audit import audit_abba_file
from boylenet_bench.adapters import ADAPTER_NAMES, adapt_file
from boylenet_bench.drift import DriftConfigError, check_drift, run_drift_self_test
from boylenet_bench.exporters import export_bmf_file
from boylenet_bench.llm_eval import evaluate_llm_eval_file
from boylenet_bench.opsec import OpsecConfig, run_self_test, scan_paths
from boylenet_bench.receipts import (
    ReceiptValidationError,
    StrictJsonError,
    dump_json_strict,
    dumps_json_strict,
    load_json_strict,
    validate_receipt_file,
)
from boylenet_bench.replay import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REGRESSION,
    EXIT_THERMAL_REJECT,
    EXIT_USAGE,
    BisectPlanConfig,
    ThermalGateConfig,
    compare_receipts,
    evaluate_thermal_telemetry_file,
    load_receipt_series,
    plan_bisect,
    render_replay_markdown,
    save_replay_outputs,
)
from boylenet_bench.stats import PracticalThreshold, compare_batch, compare_paired


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser exiting EX_USAGE (64) so usage errors never collide with exit 2."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _expand_receipt_paths(raw_paths: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for raw in raw_paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Receipt path does not exist: {path}")
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*.json") if p.is_file()))
        else:
            files.append(path)
    return files


def _cmd_validate_receipts(args: argparse.Namespace) -> int:
    try:
        files = _expand_receipt_paths(args.paths)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if not files:
        print("ERROR: No receipt JSON files found.", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    failed = 0
    for file_path in files:
        try:
            env = validate_receipt_file(file_path, allow_throttled_ok=args.allow_throttled_ok)
            results.append(
                {
                    "path": str(file_path),
                    "ok": True,
                    "run_id": env.run_id,
                    "schema_version": env.schema_version,
                    "trials": len(env.trials),
                }
            )
        except (StrictJsonError, ReceiptValidationError, OSError) as exc:
            failed += 1
            results.append({"path": str(file_path), "ok": False, "error": str(exc)})

    if args.json:
        print(
            dumps_json_strict(
                {
                    "passed": failed == 0,
                    "total": len(results),
                    "valid": len(results) - failed,
                    "invalid": failed,
                    "results": results,
                }
            )
        )
    else:
        for item in results:
            if item["ok"]:
                print(f"OK   {item['path']} (run_id={item['run_id']}, trials={item['trials']})")
            else:
                print(f"FAIL {item['path']}: {item['error']}")
        print(f"Summary: {len(results) - failed}/{len(results)} valid")
    return 0 if failed == 0 else 1


def _cmd_opsec_check(args: argparse.Namespace) -> int:
    if not args.self_test and not args.paths:
        print("ERROR: Provide one or more paths to scan or pass --self-test.", file=sys.stderr)
        return 2

    payload: dict[str, Any] = {}
    exit_code = 0

    if args.self_test:
        st_result = run_self_test()
        payload["self_test"] = st_result.to_dict()
        if not st_result.passed:
            exit_code = 1
        if not args.json:
            passed_count = sum(1 for ok in st_result.fired_rules.values() if ok)
            total_count = len(st_result.fired_rules)
            status = "PASS" if st_result.passed else "FAIL"
            print(
                f"OPSEC self-test: {status} ({passed_count}/{total_count} positive controls fired)"
            )
            for rule, ok in st_result.fired_rules.items():
                if not ok:
                    print(f"  MISS {rule}")
            for neg in st_result.negative_control_findings:
                print(f"  FALSE_POSITIVE {neg.rule}: {neg.excerpt}")

    if args.paths:
        env_cfg = OpsecConfig.from_env()
        cfg = OpsecConfig(
            deny_usernames=env_cfg.deny_usernames + tuple(args.deny_username or ()),
            deny_hostnames=env_cfg.deny_hostnames + tuple(args.deny_hostname or ()),
            deny_octets=env_cfg.deny_octets + tuple(args.deny_octet or ()),
            allowed_email_domains=(
                env_cfg.allowed_email_domains + tuple(args.allow_email_domain or ())
            ),
            ignore_globs=tuple(args.ignore_glob or ()),
        )
        try:
            findings = scan_paths(args.paths, config=cfg)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        payload["findings"] = [f.to_dict() for f in findings]
        payload["finding_count"] = len(findings)
        if findings:
            exit_code = 1
        if not args.json:
            for item in findings:
                print(f"FINDING [{item.rule}] {item.path}:{item.line}: {item.excerpt}")
            status = "PASS" if not findings else "FAIL"
            print(f"OPSEC scan: {status} ({len(findings)} finding(s))")

    if args.json:
        payload["passed"] = exit_code == 0
        print(dumps_json_strict(payload))
    return exit_code


def _cmd_drift_check(args: argparse.Namespace) -> int:
    if not args.self_test and not args.claims_file:
        print(
            "ERROR: Provide a claims file (.json/.yaml/.yml) or pass --self-test.", file=sys.stderr
        )
        return 2

    payload: dict[str, Any] = {}
    exit_code = 0

    if args.self_test:
        st_result = run_drift_self_test()
        payload["self_test"] = st_result.to_dict()
        if not st_result.passed:
            exit_code = 1
        if not args.json:
            status = "PASS" if st_result.passed else "FAIL"
            print(
                f"Drift self-test: {status} "
                f"(baseline={st_result.baseline_passed}, "
                f"numeric_drift={st_result.numeric_drift_caught}, "
                f"decimal_slip={st_result.decimal_slip_caught}, "
                f"missing={st_result.missing_claim_caught}, "
                f"dup_json={st_result.duplicate_json_rejected}, "
                f"dup_yaml={st_result.duplicate_yaml_rejected})"
            )

    if args.claims_file:
        try:
            report = check_drift(args.claims_file, readme_override=args.readme)
        except (DriftConfigError, StrictJsonError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        payload["report"] = report.to_dict()
        if not report.passed:
            exit_code = 1
        if not args.json:
            for item in report.results:
                print(f"{item.status.upper():9s} {item.claim_id}: {item.message}")
            status = "PASS" if report.passed else "FAIL"
            ok_count = sum(1 for r in report.results if r.status == "ok")
            print(f"Drift check: {status} ({ok_count}/{len(report.results)} matched)")

    if args.json:
        payload["passed"] = exit_code == 0
        print(dumps_json_strict(payload))
    return exit_code


def _build_threshold(
    base_threshold: PracticalThreshold,
    entry: Mapping[str, Any],
) -> PracticalThreshold:
    return PracticalThreshold(
        min_abs_effect=float(entry.get("min_abs_effect", base_threshold.min_abs_effect)),
        min_rel_effect=float(entry.get("min_rel_effect", base_threshold.min_rel_effect)),
        alpha=float(entry.get("alpha", base_threshold.alpha)),
        higher_is_better=bool(entry.get("higher_is_better", base_threshold.higher_is_better)),
        ci_excludes_zero=bool(entry.get("ci_excludes_zero", base_threshold.ci_excludes_zero)),
    )


def _cmd_stats_compare(args: argparse.Namespace) -> int:
    try:
        raw = load_json_strict(args.input_json)
        if not isinstance(raw, Mapping):
            raise ValueError("stats input JSON must be an object")

        base_thresh = PracticalThreshold(
            min_abs_effect=args.min_abs_effect,
            min_rel_effect=args.min_rel_effect,
            alpha=args.alpha,
            higher_is_better=not args.lower_is_better,
            ci_excludes_zero=not args.allow_ci_cross_zero,
        )

        if "comparisons" in raw:
            raw_list = raw["comparisons"]
            if not isinstance(raw_list, list) or not raw_list:
                raise ValueError("'comparisons' must be a non-empty list")
            batch_entries: list[
                tuple[str, list[float], list[float], PracticalThreshold | None]
            ] = []
            for idx, entry in enumerate(raw_list):
                if not isinstance(entry, Mapping):
                    raise ValueError(f"comparisons[{idx}] must be an object")
                name = str(entry.get("name", f"comparison_{idx}"))
                if "baseline" not in entry or "candidate" not in entry:
                    raise ValueError(f"comparisons[{idx}] must contain 'baseline' and 'candidate'")
                batch_entries.append(
                    (
                        name,
                        entry["baseline"],
                        entry["candidate"],
                        _build_threshold(base_thresh, entry),
                    )
                )
            results = compare_batch(
                batch_entries,
                default_threshold=base_thresh,
                n_resamples=args.n_resamples,
                ci_level=args.ci_level,
                seed=args.seed,
                zero_method=args.zero_method,
            )
            mode = "batch"
        else:
            if "baseline" not in raw or "candidate" not in raw:
                raise ValueError(
                    "Input JSON must contain 'baseline' and 'candidate', or 'comparisons'"
                )
            single = compare_paired(
                raw["baseline"],
                raw["candidate"],
                name=str(raw.get("name", "comparison")),
                threshold=_build_threshold(base_thresh, raw),
                n_resamples=args.n_resamples,
                ci_level=args.ci_level,
                seed=args.seed,
                zero_method=args.zero_method,
            )
            results = [single]
            mode = "single"
    except (StrictJsonError, ValueError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(
            dumps_json_strict({"mode": mode, "comparisons": [item.to_dict() for item in results]})
        )
    else:
        for item in results:
            p_holm_txt = "-" if item.p_holm is None else f"{item.p_holm:.4g}"
            rel_txt = "-" if item.improvement_rel is None else f"{item.improvement_rel:+.2%}"
            print(
                f"{item.name}: region={item.region.value} "
                f"base_med={item.baseline.median:.4g} "
                f"(IQR={item.baseline.iqr:.4g}, MAD={item.baseline.mad:.4g}) "
                f"cand_med={item.candidate.median:.4g} "
                f"(IQR={item.candidate.iqr:.4g}, MAD={item.candidate.mad:.4g}) "
                f"diff={item.bootstrap_ci.estimate:+.4g} "
                f"CI{int(item.bootstrap_ci.ci_level * 100)}=[{item.bootstrap_ci.ci_low:+.4g}, "
                f"{item.bootstrap_ci.ci_high:+.4g}] "
                f"rel_imp={rel_txt} "
                f"p={item.wilcoxon.p_value:.4g} ({item.wilcoxon.method}) p_holm={p_holm_txt}"
            )
    return 0


def _cmd_llm_eval(args: argparse.Namespace) -> int:
    lower_is_better: bool | None = None
    if args.lower_is_better:
        lower_is_better = True
    elif args.higher_is_better:
        lower_is_better = False

    try:
        report = evaluate_llm_eval_file(
            args.input_json,
            byte_tolerance=args.byte_tolerance,
            confidence=args.confidence,
            n_resamples=args.n_resamples,
            seed=args.seed,
            lower_is_better=lower_is_better,
        )
    except (StrictJsonError, ValueError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(dumps_json_strict(report.to_dict()))
    else:
        loss = report.loss_comparison
        ci_pct = round(loss.confidence * 100)
        iso_label = "VERIFIED" if report.byte_iso_verified else "FAILED"
        print(
            f"LLM byte-iso eval: {report.arm_a_name} vs {report.arm_b_name} "
            f"({report.bytes_per_entry_a:.4g} vs {report.bytes_per_entry_b:.4g} B/entry, "
            f"delta={report.byte_delta:.4g}, tol={report.byte_tolerance:.4g}, "
            f"byte_iso={iso_label}) verdict={report.verdict}"
        )
        print(
            f"  loss: mean_delta={loss.mean_delta:+.4g} "
            f"CI{ci_pct}=[{loss.ci_low:+.4g}, {loss.ci_high:+.4g}] "
            f"p={loss.p_value:.4g} wins_a={loss.wins_a} wins_b={loss.wins_b} "
            f"ties={loss.ties} verdict={loss.verdict}"
        )
        if report.retrieval_comparison is not None:
            ret = report.retrieval_comparison
            wa = ret.wilson_a
            wb = ret.wilson_b
            mc = ret.mcnemar
            or_txt = "inf/undef" if mc.odds_ratio is None else f"{mc.odds_ratio:.4g}"
            print(
                f"  retrieval (n={ret.n_items}): "
                f"{report.arm_a_name}={wa.successes}/{wa.trials} "
                f"({wa.proportion:.3f}, CI{ci_pct}=[{wa.ci_low:.3f}, {wa.ci_high:.3f}]) "
                f"{report.arm_b_name}={wb.successes}/{wb.trials} "
                f"({wb.proportion:.3f}, CI{ci_pct}=[{wb.ci_low:.3f}, {wb.ci_high:.3f}]) "
                f"discordant=(b={mc.b}, c={mc.c}) OR={or_txt} "
                f"p={mc.p_value:.4g} direction={mc.direction}"
            )
    return 0 if report.byte_iso_verified else 2


def _cmd_abba_audit(args: argparse.Namespace) -> int:
    try:
        audit = audit_abba_file(
            args.input_json,
            max_pair_temp_delta_c=args.max_pair_temp_delta_c,
            max_temp_c=args.max_temp_c,
            max_clock_asymmetry_pct=args.max_clock_asymmetry_pct,
            max_order_drift_pct=args.max_order_drift_pct,
            require_burn_in_temp_c=args.require_burn_in_temp_c,
            min_paired_conditions=args.min_paired_conditions,
        )
    except (StrictJsonError, ValueError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json:
        print(dumps_json_strict(audit.to_dict()))
    else:
        arms_txt = (
            f"{audit.arm_a_name} vs {audit.arm_b_name}"
            if audit.arm_a_name is not None and audit.arm_b_name is not None
            else "no paired conditions"
        )
        flags_txt = ",".join(audit.flags) if audit.flags else "none"
        print(
            f"ABBA thermal/clock audit: {arms_txt} "
            f"verdict={audit.verdict} admissible={audit.admissible} "
            f"(valid={audit.valid_conditions}/{audit.total_conditions}, "
            f"confounded={audit.confounded_conditions}, flags={flags_txt})"
        )
        if audit.total_conditions > 0:
            drift_txt = (
                "-" if audit.max_order_drift_pct is None else f"{audit.max_order_drift_pct:.2f}%"
            )
            print(
                f"  peaks: max_temp={audit.max_observed_temp_c:.2f}C "
                f"max_pair_delta={audit.max_pair_temp_delta_c:.2f}C "
                f"max_clock_asym={audit.max_clock_asymmetry_pct:.2f}% "
                f"max_order_drift={drift_txt} "
                f"clock_adv=(A:{audit.clock_advantage_arm_a_count}, "
                f"B:{audit.clock_advantage_arm_b_count})"
            )
            for cond in audit.condition_audits:
                c_drift = "-" if cond.order_drift_pct is None else f"{cond.order_drift_pct:.2f}%"
                c_flags = ",".join(cond.flags) if cond.flags else "none"
                print(
                    f"  [{cond.condition_status:10s}] {cond.condition_id} ({cond.phase_mode}): "
                    f"speedup={cond.speedup_ratio:.3f}x "
                    f"temp_delta={cond.temp_delta_c:.2f}C max_temp={cond.max_temp_c:.2f}C "
                    f"clk_asym={cond.clock_asymmetry_pct:.2f}% drift={c_drift} "
                    f"throttled={cond.throttled_events_total} flags={c_flags}"
                )
    return EXIT_OK if audit.admissible else EXIT_THERMAL_REJECT


def _parse_metric_directions(raw_items: Sequence[str] | None) -> dict[str, bool]:
    out: dict[str, bool] = {}
    if not raw_items:
        return out
    for item in raw_items:
        if "=" not in item:
            raise ValueError(
                f"Invalid --metric-direction {item!r}; expected 'metric=lower' or 'metric=higher'"
            )
        name, raw_dir = item.rsplit("=", 1)
        metric_key = name.strip()
        dir_val = raw_dir.strip().lower()
        if not metric_key:
            raise ValueError(f"Empty metric name in --metric-direction {item!r}")
        if dir_val == "higher":
            out[metric_key] = True
        elif dir_val == "lower":
            out[metric_key] = False
        else:
            raise ValueError(
                f"Invalid direction {raw_dir!r} in --metric-direction {item!r}; "
                "expected 'higher' or 'lower'"
            )
    return out


def _cmd_replay_compare(args: argparse.Namespace) -> int:
    try:
        base_envs = load_receipt_series(args.baseline, allow_throttled_ok=args.allow_throttled_ok)
        cand_envs = load_receipt_series(args.candidate, allow_throttled_ok=args.allow_throttled_ok)
        default_hib: bool | None = None
        if args.higher_is_better:
            default_hib = True
        elif args.lower_is_better:
            default_hib = False
        metric_dirs = _parse_metric_directions(args.metric_direction)
        report = compare_receipts(
            base_envs,
            cand_envs,
            practical_pct=args.practical_pct,
            alpha=args.alpha,
            ci_level=args.ci_level,
            n_resamples=args.n_resamples,
            seed=args.seed,
            pairing=args.pairing,
            variant=args.variant,
            group_by_variant=args.group_by_variant,
            default_higher_is_better=default_hib,
            metric_directions=metric_dirs,
            min_abs_effect=args.min_abs_effect,
            ci_excludes_zero=not args.allow_ci_cross_zero,
        )
        save_replay_outputs(report, json_out=args.json_out, md_out=args.md_out)
    except (StrictJsonError, ReceiptValidationError, ValueError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.json:
        print(dumps_json_strict(report.to_dict()))
    else:
        print(render_replay_markdown(report), end="")
    return report.bisect_exit_code if args.bisect_exit_codes else report.exit_code


def _cmd_replay_bisect_plan(args: argparse.Namespace) -> int:
    try:
        cmd_argv = tuple(shlex.split(args.bench_cmd))
        if not cmd_argv:
            raise ValueError("--bench-cmd must contain at least one executable token")
        repo_path = Path(args.repo)
        wt_root = (
            Path(args.worktree_root)
            if args.worktree_root
            else repo_path.resolve().parent / f"{repo_path.resolve().name}-bisect-worktrees"
        )
        thermal_cfg = ThermalGateConfig(
            max_start_temp_c=args.max_start_temp_c,
            require_pstate=None if args.allow_any_pstate else args.require_pstate,
            require_zero_sw_thermal_slowdown=not args.allow_sw_thermal_slowdown,
        )
        cfg = BisectPlanConfig(
            repo_path=repo_path,
            good_ref=args.good,
            bad_ref=args.bad,
            bench_command=cmd_argv,
            worktree_root=wt_root,
            baseline_receipt=Path(args.baseline_receipt) if args.baseline_receipt else None,
            practical_pct=args.practical_pct,
            thermal_gate=thermal_cfg,
            max_steps=args.max_steps,
            dry_run=True,
        )
        commits = (
            [tok.strip() for tok in args.commits.split(",") if tok.strip()]
            if args.commits
            else None
        )
        plan = plan_bisect(cfg, commits=commits)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(dumps_json_strict(plan.to_dict()))
    else:
        print(
            f"Replay bisect-plan (dry_run={plan.dry_run}): "
            f"{len(plan.commits)} commit(s), est_steps={plan.estimated_steps}, "
            f"first_midpoint={plan.first_midpoint_commit or 'NONE'}"
        )
        for step in plan.planned_steps:
            print(f"  step {step.step_index}: {step.commit} -> {step.worktree_path}")
            print(f"    add: {' '.join(step.worktree_add_cmd)}")
            print(f"    run: {' '.join(step.bench_cmd)}")
            if step.compare_cmd:
                print(f"    cmp: {' '.join(step.compare_cmd)}")
        print(f"Note: {plan.cleanup_note}")
    return 0


def _cmd_replay_check_thermal(args: argparse.Namespace) -> int:
    try:
        cfg = ThermalGateConfig(
            max_start_temp_c=args.max_start_temp_c,
            max_peak_temp_c=args.max_peak_temp_c,
            require_pstate=None if args.allow_any_pstate else args.require_pstate,
            require_zero_sw_thermal_slowdown=not args.allow_sw_thermal_slowdown,
            allow_missing_pstate=args.allow_missing_pstate,
            allow_missing_slowdown=args.allow_missing_slowdown,
        )
        verdict = evaluate_thermal_telemetry_file(args.telemetry_json, cfg)
    except (StrictJsonError, ReceiptValidationError, ValueError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(dumps_json_strict(verdict.to_dict()))
    else:
        status = "PASS" if verdict.passed else "REJECT"
        reason_txt = "; ".join(verdict.reasons) if verdict.reasons else "all checks clean"
        skip_txt = (
            None
            if verdict.recommended_skipped_reason is None
            else verdict.recommended_skipped_reason.value
        )
        print(
            f"Thermal gate: {status} "
            f"(status={verdict.recommended_status.value}, skipped_reason={skip_txt}): "
            f"{reason_txt}"
        )
    return EXIT_OK if verdict.passed else EXIT_THERMAL_REJECT


def _cmd_replay_adapt(args: argparse.Namespace) -> int:
    try:
        receipt = adapt_file(
            args.adapter,
            args.input,
            run_id=args.run_id,
            variant=args.variant,
            git_sha=args.git_sha,
            repo=args.repo,
            created_utc=args.created_utc,
        )
        if args.out:
            dump_json_strict(receipt.to_dict(), args.out)
    except (StrictJsonError, ReceiptValidationError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json or not args.out:
        print(dumps_json_strict(receipt.to_dict()))
    else:
        print(
            f"OK   adapted {args.adapter} -> {args.out} "
            f"(run_id={receipt.run_id}, trials={len(receipt.trials)}, git_sha={receipt.git_sha})"
        )
    return 0


def _cmd_replay_export_bmf(args: argparse.Namespace) -> int:
    try:
        bmf = export_bmf_file(
            args.receipt_json,
            out_path=args.out,
            variant=args.variant,
            bounds=args.bounds,
            ci_level=args.ci_level,
            n_resamples=args.n_resamples,
            seed=args.seed,
            allow_throttled_ok=args.allow_throttled_ok,
        )
    except (StrictJsonError, ReceiptValidationError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not args.out:
        print(dumps_json_strict(bmf))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = _SafeArgumentParser(
        prog="boylenet-bench",
        description="Standardized Boylenet Labs reproducibility tooling.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser(
        "validate-receipts", help="Validate strict RFC 8259 benchmark receipt JSON files."
    )
    p_val.add_argument(
        "paths", nargs="+", help="Receipt JSON file(s) or directories to search recursively."
    )
    p_val.add_argument(
        "--allow-throttled-ok",
        action="store_true",
        help="Allow status='ok' trials even when NVML thermal throttling is recorded.",
    )
    p_val.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_val.set_defaults(func=_cmd_validate_receipts)

    p_opsec = sub.add_parser(
        "opsec-check", help="Run 13-class OPSEC and publication-hygiene checks."
    )
    p_opsec.add_argument("paths", nargs="*", help="Files or directories to scan.")
    p_opsec.add_argument(
        "--self-test",
        action="store_true",
        help="Verify all 13 OPSEC detectors fire on synthetic positive controls.",
    )
    p_opsec.add_argument(
        "--deny-username", action="append", help="Additional internal username to flag."
    )
    p_opsec.add_argument(
        "--deny-hostname", action="append", help="Additional internal hostname to flag."
    )
    p_opsec.add_argument(
        "--deny-octet", action="append", help="Additional partial LAN octet to flag."
    )
    p_opsec.add_argument(
        "--allow-email-domain", action="append", help="Additional allowed email domain."
    )
    p_opsec.add_argument(
        "--ignore-glob", action="append", help="Relative POSIX glob pattern to skip."
    )
    p_opsec.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_opsec.set_defaults(func=_cmd_opsec_check)

    p_drift = sub.add_parser(
        "drift-check", help="Verify README headline claims against raw JSON receipts."
    )
    p_drift.add_argument(
        "claims_file", nargs="?", help="Path to declarative .json/.yaml/.yml claim bindings."
    )
    p_drift.add_argument("--readme", help="Override README path specified in claims file.")
    p_drift.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in mutation self-test proving drifted numbers fail.",
    )
    p_drift.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_drift.set_defaults(func=_cmd_drift_check)

    p_stats = sub.add_parser(
        "stats-compare", help="Run deterministic paired benchmark comparisons."
    )
    p_stats.add_argument(
        "input_json", help="Strict JSON containing baseline/candidate or comparisons list."
    )
    direction = p_stats.add_mutually_exclusive_group()
    direction.add_argument(
        "--higher-is-better",
        action="store_true",
        help="Treat larger values as better (default).",
    )
    direction.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Treat smaller values as better (e.g., latency, energy).",
    )
    p_stats.add_argument(
        "--min-abs-effect", type=float, default=0.0, help="Minimum practical absolute gain."
    )
    p_stats.add_argument(
        "--min-rel-effect",
        type=float,
        default=0.02,
        help="Minimum practical relative gain (default: 0.02 = 2%%).",
    )
    p_stats.add_argument(
        "--alpha", type=float, default=0.05, help="Significance level (default: 0.05)."
    )
    p_stats.add_argument(
        "--ci-level", type=float, default=0.95, help="Bootstrap CI level (default: 0.95)."
    )
    p_stats.add_argument(
        "--n-resamples", type=int, default=10_000, help="Bootstrap resample count (default: 10000)."
    )
    p_stats.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    p_stats.add_argument(
        "--zero-method",
        choices=("wilcox", "pratt"),
        default="wilcox",
        help="Zero-difference handling for Wilcoxon test (default: wilcox).",
    )
    p_stats.add_argument(
        "--allow-ci-cross-zero",
        action="store_true",
        help="Do not require bootstrap CI to exclude zero for WIN/REGRESSION classification.",
    )
    p_stats.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_stats.set_defaults(func=_cmd_stats_compare)

    p_llm = sub.add_parser(
        "llm-eval",
        help=(
            "Evaluate two LLM arms at a matched byte-per-entry budget "
            "(exits 0 on byte-iso eval, 2 on invalid/non-byte-iso input)."
        ),
    )
    p_llm.add_argument(
        "input_json",
        help="Strict JSON spec containing arm_a and arm_b losses and optional retrieval_passes.",
    )
    llm_dir = p_llm.add_mutually_exclusive_group()
    llm_dir.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Treat smaller loss values as better (overrides spec; default true).",
    )
    llm_dir.add_argument(
        "--higher-is-better",
        action="store_true",
        help="Treat larger metric values as better (overrides spec).",
    )
    p_llm.add_argument(
        "--byte-tolerance",
        type=float,
        default=None,
        help="Maximum allowed abs(bytes_per_entry_a - bytes_per_entry_b) (overrides spec).",
    )
    p_llm.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Confidence level in (0, 1) for CIs and alpha=1-confidence (overrides spec).",
    )
    p_llm.add_argument(
        "--n-resamples",
        type=int,
        default=None,
        help="Bootstrap resample count >= 100 (overrides spec).",
    )
    p_llm.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic RNG seed (overrides spec).",
    )
    p_llm.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_llm.set_defaults(func=_cmd_llm_eval)

    p_abba = sub.add_parser(
        "abba-audit",
        help=(
            "Audit paired AB or 4-phase ABBA benchmark telemetry for thermal imbalance, "
            f"clock throttling, and order drift (exit {EXIT_OK} admissible, "
            f"{EXIT_THERMAL_REJECT} hold/insufficient, {EXIT_ERROR} invalid input)."
        ),
    )
    p_abba.add_argument(
        "input_json",
        help="Strict JSON spec containing 'samples' array and optional 'policy' object.",
    )
    p_abba.add_argument(
        "--max-pair-temp-delta-c",
        type=float,
        default=None,
        help="Maximum allowed paired mean temperature delta in C (overrides spec; default 2.0).",
    )
    p_abba.add_argument(
        "--max-temp-c",
        type=float,
        default=None,
        help="Thermal ceiling in C; max temp >= ceiling fails (overrides spec; default 82.0).",
    )
    p_abba.add_argument(
        "--max-clock-asymmetry-pct",
        type=float,
        default=None,
        help="Maximum allowed SM clock asymmetry percent (overrides spec; default 5.0).",
    )
    p_abba.add_argument(
        "--max-order-drift-pct",
        type=float,
        default=None,
        help="Maximum allowed 4-phase ABBA order drift percent (overrides spec; default 5.0).",
    )
    p_abba.add_argument(
        "--require-burn-in-temp-c",
        type=float,
        default=None,
        help="Optional minimum start temperature in C proving thermal burn-in (overrides spec).",
    )
    p_abba.add_argument(
        "--min-paired-conditions",
        type=int,
        default=None,
        help="Minimum required paired conditions >= 1 (overrides spec; default 1).",
    )
    p_abba.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_abba.set_defaults(func=_cmd_abba_audit)

    p_replay = sub.add_parser(
        "replay",
        help="Replay v0.1: commit regression tracking, bisect planning, adapters, and BMF export.",
    )
    replay_sub = p_replay.add_subparsers(dest="replay_command", required=True)

    p_rcmp = replay_sub.add_parser(
        "compare",
        help=(
            f"Compare baseline vs candidate receipt series "
            f"(exit {EXIT_REGRESSION} only on REGRESSION_CONFIRMED; "
            f"usage errors exit {EXIT_USAGE})."
        ),
    )
    p_rcmp.add_argument(
        "--baseline", required=True, help="Baseline receipt JSON (object or array)."
    )
    p_rcmp.add_argument(
        "--candidate", required=True, help="Candidate receipt JSON (object or array)."
    )
    p_rcmp.add_argument(
        "--practical-pct",
        type=float,
        default=3.0,
        help="Minimum practical relative gain percentage (default: 3.0).",
    )
    p_rcmp.add_argument(
        "--min-abs-effect", type=float, default=0.0, help="Minimum practical absolute gain."
    )
    p_rcmp.add_argument(
        "--alpha", type=float, default=0.05, help="Significance level (default: 0.05)."
    )
    p_rcmp.add_argument(
        "--ci-level", type=float, default=0.95, help="Bootstrap CI level (default: 0.95)."
    )
    p_rcmp.add_argument(
        "--n-resamples", type=int, default=10_000, help="Bootstrap resample count (default: 10000)."
    )
    p_rcmp.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    p_rcmp.add_argument(
        "--pairing",
        choices=("auto", "paired", "unpaired"),
        default="auto",
        help="Sample pairing strategy (default: auto; pairs only on matching explicit seeds).",
    )
    p_rcmp.add_argument(
        "--variant",
        help="Filter OK trials to a single variant before comparing.",
    )
    p_rcmp.add_argument(
        "--group-by-variant",
        action="store_true",
        help="Compare matching (workload, variant, metric) triples instead of requiring 1 variant.",
    )
    rcmp_dir = p_rcmp.add_mutually_exclusive_group()
    rcmp_dir.add_argument(
        "--higher-is-better",
        action="store_true",
        help="Override default heuristic to treat all metrics as higher-is-better.",
    )
    rcmp_dir.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Override default heuristic to treat all metrics as lower-is-better.",
    )
    p_rcmp.add_argument(
        "--metric-direction",
        action="append",
        help="Per-metric override: metric=lower|higher (or workload:metric=lower|higher).",
    )
    p_rcmp.add_argument(
        "--allow-ci-cross-zero",
        action="store_true",
        help="Do not require bootstrap CI to exclude zero.",
    )
    p_rcmp.add_argument(
        "--allow-throttled-ok",
        action="store_true",
        help="Allow status='ok' trials even when NVML throttling is recorded.",
    )
    p_rcmp.add_argument(
        "--bisect-exit-codes",
        action="store_true",
        help=(
            "Emit non-conflating bisect exit codes (0=win, 2=REGRESSION_CONFIRMED, 4=INCONCLUSIVE)."
        ),
    )
    p_rcmp.add_argument("--json-out", help="Write strict RFC 8259 JSON report to path.")
    p_rcmp.add_argument("--md-out", help="Write Markdown diff table report to path.")
    p_rcmp.add_argument("--json", action="store_true", help="Print strict JSON report to stdout.")
    p_rcmp.set_defaults(func=_cmd_replay_compare)

    p_bisect = replay_sub.add_parser(
        "bisect-plan",
        help="Generate a safe dry-run isolated-worktree git bisect plan.",
    )
    p_bisect.add_argument("--repo", required=True, help="Path to git repository.")
    p_bisect.add_argument("--good", required=True, help="Known good git ref.")
    p_bisect.add_argument("--bad", required=True, help="Known bad git ref.")
    p_bisect.add_argument(
        "--bench-cmd",
        required=True,
        help="Benchmark command string (split safely without a shell).",
    )
    p_bisect.add_argument(
        "--worktree-root",
        help="Parent directory for isolated detached worktrees (must be outside --repo).",
    )
    p_bisect.add_argument("--baseline-receipt", help="Optional baseline receipt JSON for compare.")
    p_bisect.add_argument(
        "--practical-pct",
        type=float,
        default=3.0,
        help="Practical threshold percentage for planned compare commands (default: 3.0).",
    )
    p_bisect.add_argument(
        "--max-steps", type=int, default=16, help="Maximum bisect steps (default: 16)."
    )
    p_bisect.add_argument(
        "--commits",
        help="Optional comma-separated commit list for offline planning without invoking git.",
    )
    p_bisect.add_argument(
        "--max-start-temp-c", type=float, default=55.0, help="Thermal gate max start temp (C)."
    )
    p_bisect.add_argument(
        "--require-pstate", default="P8", help="Required idle P-state (default: P8)."
    )
    p_bisect.add_argument(
        "--allow-any-pstate", action="store_true", help="Disable P-state check in plan config."
    )
    p_bisect.add_argument(
        "--allow-sw-thermal-slowdown",
        action="store_true",
        help="Disable sw_thermal_slowdown rejection in plan config.",
    )
    p_bisect.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Dry-run mode (always read-only; default).",
    )
    p_bisect.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_bisect.set_defaults(func=_cmd_replay_bisect_plan)

    p_therm = replay_sub.add_parser(
        "check-thermal",
        help=(
            "Validate pre/post thermal telemetry JSON against ThermalGateConfig "
            f"(exit {EXIT_THERMAL_REJECT} on reject/skip)."
        ),
    )
    p_therm.add_argument("telemetry_json", help="Telemetry JSON with pre_sample/post_samples.")
    p_therm.add_argument("--max-start-temp-c", type=float, default=55.0)
    p_therm.add_argument("--max-peak-temp-c", type=float, default=None)
    p_therm.add_argument("--require-pstate", default="P8")
    p_therm.add_argument("--allow-any-pstate", action="store_true")
    p_therm.add_argument("--allow-sw-thermal-slowdown", action="store_true")
    p_therm.add_argument("--allow-missing-pstate", action="store_true")
    p_therm.add_argument("--allow-missing-slowdown", action="store_true")
    p_therm.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_therm.set_defaults(func=_cmd_replay_check_thermal)

    p_adapt = replay_sub.add_parser(
        "adapt",
        help="Convert leaf benchmark tool output into a validated strict JSON receipt.",
    )
    p_adapt.add_argument("--adapter", choices=ADAPTER_NAMES, required=True)
    p_adapt.add_argument("--input", required=True, help="Input file path from leaf benchmark.")
    p_adapt.add_argument("--out", help="Output receipt JSON file path (stdout if omitted).")
    p_adapt.add_argument("--run-id", help="Override receipt run_id.")
    p_adapt.add_argument("--variant", default="default", help="Variant label (default: default).")
    p_adapt.add_argument("--git-sha", help="Override git commit SHA when absent in source.")
    p_adapt.add_argument("--repo", help="Optional repository identifier.")
    p_adapt.add_argument("--created-utc", help="Optional explicit ISO-8601 UTC timestamp.")
    p_adapt.add_argument("--json", action="store_true", help="Emit strict JSON receipt to stdout.")
    p_adapt.set_defaults(func=_cmd_replay_adapt)

    p_bmf = replay_sub.add_parser(
        "export-bmf",
        help="Export a validated receipt JSON file to Bencher Metric Format (BMF) JSON.",
    )
    p_bmf.add_argument("receipt_json", help="Input boylenet-bench receipt JSON file.")
    p_bmf.add_argument("--variant", help="Filter OK trials to a single variant.")
    p_bmf.add_argument(
        "--bounds",
        choices=("ci", "minmax", "iqr"),
        default="ci",
        help="Lower/upper bound computation for n>=2 (default: ci).",
    )
    p_bmf.add_argument("--ci-level", type=float, default=0.95)
    p_bmf.add_argument("--n-resamples", type=int, default=2000)
    p_bmf.add_argument("--seed", type=int, default=0)
    p_bmf.add_argument("--allow-throttled-ok", action="store_true")
    p_bmf.add_argument("--out", help="Write strict RFC 8259 BMF JSON to path.")
    p_bmf.set_defaults(func=_cmd_replay_export_bmf)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
