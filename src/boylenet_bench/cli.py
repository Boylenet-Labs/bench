"""Command-line interface for boylenet-bench."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from boylenet_bench import __version__
from boylenet_bench.drift import DriftConfigError, check_drift, run_drift_self_test
from boylenet_bench.opsec import OpsecConfig, run_self_test, scan_paths
from boylenet_bench.receipts import (
    ReceiptValidationError,
    StrictJsonError,
    dumps_json_strict,
    load_json_strict,
    validate_receipt_file,
)
from boylenet_bench.stats import PracticalThreshold, compare_batch, compare_paired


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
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
        "opsec-check", help="Run 12-class OPSEC and publication-hygiene checks."
    )
    p_opsec.add_argument("paths", nargs="*", help="Files or directories to scan.")
    p_opsec.add_argument(
        "--self-test",
        action="store_true",
        help="Verify all 12 OPSEC detectors fire on synthetic positive controls.",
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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
