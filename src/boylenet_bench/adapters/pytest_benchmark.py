"""Adapter for pytest-benchmark JSON export files."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from boylenet_bench.adapters.common import (
    UNAVAILABLE,
    build_hardware_metadata,
    normalize_iso_utc,
    resolve_git_sha,
)
from boylenet_bench.receipts import (
    BenchmarkTrial,
    ReceiptEnvelope,
    ReceiptValidationError,
    StrictJsonError,
    TrialStatus,
    loads_json_strict,
)


def _opt_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiptValidationError(
            f"pytest-benchmark field {name} must be numeric, got {value!r}"
        )
    out = float(value)
    if not math.isfinite(out):
        raise StrictJsonError(f"pytest-benchmark field {name} must be finite, got {value!r}")
    return out


def parse_pytest_benchmark(
    raw: str | bytes,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Parse ``pytest-benchmark --benchmark-json`` output into a validated ReceiptEnvelope.

    Omits ``machine_info.node`` to prevent accidental hostname leakage in receipts.
    """
    parsed = loads_json_strict(raw)
    if not isinstance(parsed, Mapping) or "benchmarks" not in parsed:
        raise ReceiptValidationError(
            "pytest-benchmark JSON must be an object containing 'benchmarks'"
        )
    benchmarks = parsed["benchmarks"]
    if not isinstance(benchmarks, list) or not benchmarks:
        raise ReceiptValidationError("pytest-benchmark 'benchmarks' must be a non-empty array")

    machine_info = parsed.get("machine_info")
    cpu_model: str | None = None
    os_kernel: str | None = None
    omitted_opsec: list[str] = []
    python_version: str | None = None
    if isinstance(machine_info, Mapping):
        if machine_info.get("node"):
            omitted_opsec.append("machine_info.node")
        cpu_obj = machine_info.get("cpu")
        if isinstance(cpu_obj, Mapping) and cpu_obj.get("brand_raw"):
            cpu_model = str(cpu_obj["brand_raw"]).strip()
        elif machine_info.get("processor"):
            cpu_model = str(machine_info["processor"]).strip()
        sys_name = str(machine_info.get("system", "")).strip()
        release = str(machine_info.get("release", "")).strip()
        if sys_name or release:
            os_kernel = " ".join(part for part in (sys_name, release) if part)
        if machine_info.get("python_version"):
            python_version = str(machine_info["python_version"]).strip()

    commit_info = parsed.get("commit_info")
    detected_sha: str | None = None
    commit_dirty: bool | str = UNAVAILABLE
    if isinstance(commit_info, Mapping):
        if commit_info.get("id"):
            detected_sha = str(commit_info["id"]).strip()
        if isinstance(commit_info.get("dirty"), bool):
            commit_dirty = commit_info["dirty"]
    resolved_sha, sha_missing = resolve_git_sha(detected_sha, git_sha)

    raw_ts = created_utc or (str(parsed["datetime"]).strip() if parsed.get("datetime") else None)
    norm_ts, assumed_utc = normalize_iso_utc(raw_ts)

    hardware, unavailable_fields = build_hardware_metadata(
        device_model=cpu_model,
        device_vendor="cpu" if cpu_model else None,
        cpu_model=cpu_model,
        os_kernel=os_kernel,
        source_label="pytest-benchmark (json)",
    )
    if sha_missing:
        unavailable_fields.append("git_sha")
    unavailable_fields.extend(["nvml_thermal", "rapl_power"])

    trials: list[BenchmarkTrial] = []
    summary_metrics: dict[str, float] = {}
    cases_meta: dict[str, dict[str, Any]] = {}
    multi = len(benchmarks) > 1
    seen_workloads: dict[str, int] = {}

    for idx, entry in enumerate(benchmarks):
        if not isinstance(entry, Mapping):
            raise ReceiptValidationError(f"pytest-benchmark benchmarks[{idx}] must be an object")
        stats = entry.get("stats")
        if not isinstance(stats, Mapping):
            raise ReceiptValidationError(
                f"pytest-benchmark benchmarks[{idx}].stats must be an object"
            )

        base_workload = str(entry.get("fullname") or entry.get("name") or f"bench_{idx}").strip()
        occ = seen_workloads.get(base_workload, 0)
        seen_workloads[base_workload] = occ + 1
        workload = base_workload if occ == 0 else f"{base_workload}#{occ}"

        data_raw = stats.get("data")
        samples: list[float] = []
        if data_raw is not None:
            if not isinstance(data_raw, list):
                raise ReceiptValidationError(
                    f"pytest-benchmark benchmarks[{idx}].stats.data must be a list"
                )
            for s_idx, item in enumerate(data_raw):
                val = _opt_float(item, f"benchmarks[{idx}].stats.data[{s_idx}]")
                if val is None or val < 0.0:
                    raise ReceiptValidationError(
                        f"pytest-benchmark benchmarks[{idx}].stats.data[{s_idx}] "
                        "must be non-negative"
                    )
                samples.append(val)

        if samples:
            for s_idx, sample_s in enumerate(samples):
                trials.append(
                    BenchmarkTrial(
                        trial_id=f"pb{idx}-round{s_idx}",
                        variant=variant,
                        workload=workload,
                        status=TrialStatus.OK,
                        seed=None,
                        duration_s=sample_s,
                        metrics={"time_s": sample_s},
                    )
                )
            sample_count: int | str = len(samples)
        else:
            med_val = _opt_float(stats.get("median"), f"benchmarks[{idx}].stats.median")
            mean_val = _opt_float(stats.get("mean"), f"benchmarks[{idx}].stats.mean")
            for stat_name, stat_val in (("median", med_val), ("mean", mean_val)):
                if stat_val is not None and stat_val < 0.0:
                    raise ReceiptValidationError(
                        f"pytest-benchmark benchmarks[{idx}].stats.{stat_name} must be non-negative"
                    )
            fallback = med_val if med_val is not None else mean_val
            if fallback is None:
                raise ReceiptValidationError(
                    f"pytest-benchmark benchmarks[{idx}].stats lacks 'data', 'median', and 'mean'"
                )
            fallback_metrics: dict[str, float] = {"time_s": fallback}
            ops_val = _opt_float(stats.get("ops"), f"benchmarks[{idx}].stats.ops")
            if ops_val is not None:
                fallback_metrics["ops_per_s"] = ops_val
            trials.append(
                BenchmarkTrial(
                    trial_id=f"pb{idx}-summary0",
                    variant=variant,
                    workload=workload,
                    status=TrialStatus.OK,
                    duration_s=fallback,
                    metrics=fallback_metrics,
                    notes="Summary record only; raw stats.data array unavailable.",
                )
            )
            sample_count = UNAVAILABLE

        prefix = f"{workload}." if multi else ""
        for field_name in ("min", "max", "mean", "median", "stddev", "iqr", "q1", "q3", "total"):
            fval = _opt_float(stats.get(field_name), f"benchmarks[{idx}].stats.{field_name}")
            if fval is not None:
                summary_metrics[f"{prefix}{field_name}_s"] = fval
        ops_summary = _opt_float(stats.get("ops"), f"benchmarks[{idx}].stats.ops")
        if ops_summary is not None:
            summary_metrics[f"{prefix}ops_per_s"] = ops_summary

        cases_meta[workload] = {
            "group": str(entry["group"]) if entry.get("group") else UNAVAILABLE,
            "sample_count": sample_count,
            "rounds": stats.get("rounds") if stats.get("rounds") is not None else UNAVAILABLE,
            "iterations": (
                stats.get("iterations") if stats.get("iterations") is not None else UNAVAILABLE
            ),
            "params": dict(entry["params"]) if isinstance(entry.get("params"), Mapping) else {},
        }

    units: dict[str, str] = {"time_s": "s"}
    if any("ops_per_s" in t.metrics for t in trials) or any(
        k == "ops_per_s" or k.endswith(".ops_per_s") for k in summary_metrics
    ):
        units["ops_per_s"] = "ops/s"

    metadata: dict[str, Any] = {
        "source_adapter": "pytest-benchmark",
        "source_format": "json",
        "pytest_benchmark_version": str(parsed["version"])
        if parsed.get("version")
        else UNAVAILABLE,
        "python_version": python_version or UNAVAILABLE,
        "commit_dirty": commit_dirty,
        "metrics_units": units,
        "cases": cases_meta,
        "unavailable_fields": sorted(set(unavailable_fields)),
        "opsec_omitted_fields": omitted_opsec,
        "datetime_tz_assumed_utc": assumed_utc,
        "created_utc_source": (
            "explicit"
            if created_utc
            else ("datetime" if parsed.get("datetime") else "adapter_ingest")
        ),
    }

    return ReceiptEnvelope(
        run_id=run_id or f"pytest-benchmark-{resolved_sha[:12]}",
        created_utc=norm_ts,
        hardware=hardware,
        trials=tuple(trials),
        repo=repo,
        git_sha=resolved_sha,
        summary_metrics=summary_metrics,
        metadata=metadata,
    )


def parse_pytest_benchmark_file(
    path: Path | str,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Read and parse a pytest-benchmark JSON file into a ReceiptEnvelope."""
    return parse_pytest_benchmark(
        Path(path).read_bytes(),
        run_id=run_id,
        variant=variant,
        git_sha=git_sha,
        repo=repo,
        created_utc=created_utc,
    )
