"""Adapter for hyperfine JSON export files."""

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
    bytes_to_mib,
    loads_json_strict,
)


def _opt_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiptValidationError(f"hyperfine field {name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise StrictJsonError(f"hyperfine field {name} must be finite, got {value!r}")
    return out


def _workload_label(entry: Mapping[str, Any], index: int) -> str:
    cmd = str(entry.get("command", "")).strip() or f"command_{index}"
    params = entry.get("parameters")
    if isinstance(params, Mapping) and params:
        suffix = ",".join(f"{k}={params[k]}" for k in sorted(params))
        return f"{cmd} [{suffix}]"
    return cmd


def parse_hyperfine(
    raw: str | bytes,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Parse hyperfine ``--export-json`` output into a validated ReceiptEnvelope."""
    parsed = loads_json_strict(raw)
    if not isinstance(parsed, Mapping) or "results" not in parsed:
        raise ReceiptValidationError("hyperfine JSON must be an object containing 'results'")
    results = parsed["results"]
    if not isinstance(results, list) or not results:
        raise ReceiptValidationError("hyperfine 'results' must be a non-empty array")

    resolved_sha, sha_missing = resolve_git_sha(None, git_sha)
    norm_ts, _ = normalize_iso_utc(created_utc)

    hardware, unavailable_fields = build_hardware_metadata(
        device_model=None,
        device_vendor=None,
        source_label="hyperfine (json)",
    )
    if sha_missing:
        unavailable_fields.append("git_sha")
    unavailable_fields.extend(["nvml_thermal", "rapl_power"])

    trials: list[BenchmarkTrial] = []
    summary_metrics: dict[str, float] = {}
    cases_meta: dict[str, dict[str, Any]] = {}
    multi = len(results) > 1
    seen_workloads: dict[str, int] = {}

    for idx, entry in enumerate(results):
        if not isinstance(entry, Mapping):
            raise ReceiptValidationError(f"hyperfine results[{idx}] must be an object")
        base_workload = _workload_label(entry, idx)
        occ = seen_workloads.get(base_workload, 0)
        seen_workloads[base_workload] = occ + 1
        workload = base_workload if occ == 0 else f"{base_workload}#{occ}"

        times_raw = entry.get("times")
        times: list[float] = []
        if times_raw is not None:
            if not isinstance(times_raw, list):
                raise ReceiptValidationError(f"hyperfine results[{idx}].times must be a list")
            for t_idx, val in enumerate(times_raw):
                num = _opt_float(val, f"results[{idx}].times[{t_idx}]")
                if num is None or num < 0.0:
                    raise ReceiptValidationError(
                        f"hyperfine results[{idx}].times[{t_idx}] must be a non-negative number"
                    )
                times.append(num)

        mem_raw = entry.get("memory_usage_byte")
        mem_bytes: list[float] = []
        if isinstance(mem_raw, list):
            for m_idx, m_val in enumerate(mem_raw):
                m_num = _opt_float(m_val, f"results[{idx}].memory_usage_byte[{m_idx}]")
                if m_num is not None and m_num >= 0.0:
                    mem_bytes.append(m_num)

        exit_codes_raw = entry.get("exit_codes")
        exit_codes: list[int] = []
        if isinstance(exit_codes_raw, list):
            for ec in exit_codes_raw:
                if isinstance(ec, int) and not isinstance(ec, bool):
                    exit_codes.append(ec)
        nonzero_exits = sum(1 for ec in exit_codes if ec != 0)

        if times:
            for s_idx, t_sec in enumerate(times):
                metrics: dict[str, float] = {"time_s": t_sec}
                if s_idx < len(mem_bytes):
                    metrics["memory_usage_mib"] = bytes_to_mib(mem_bytes[s_idx])
                note_parts: list[str] = []
                if s_idx < len(exit_codes) and exit_codes[s_idx] != 0:
                    note_parts.append(f"exit_code={exit_codes[s_idx]}")
                trials.append(
                    BenchmarkTrial(
                        trial_id=f"cmd{idx}-sample{s_idx}",
                        variant=variant,
                        workload=workload,
                        status=TrialStatus.OK,
                        seed=s_idx,
                        duration_s=t_sec,
                        metrics=metrics,
                        notes="; ".join(note_parts) if note_parts else None,
                    )
                )
            sample_count: int | str = len(times)
        else:
            mean_val = _opt_float(entry.get("mean"), f"results[{idx}].mean")
            median_val = _opt_float(entry.get("median"), f"results[{idx}].median")
            fallback = median_val if median_val is not None else mean_val
            if fallback is None:
                raise ReceiptValidationError(
                    f"hyperfine results[{idx}] lacks 'times', 'median', and 'mean'"
                )
            trials.append(
                BenchmarkTrial(
                    trial_id=f"cmd{idx}-summary0",
                    variant=variant,
                    workload=workload,
                    status=TrialStatus.OK,
                    duration_s=fallback if fallback >= 0.0 else None,
                    metrics={"time_s": fallback},
                    notes="Summary record only; raw 'times' array unavailable.",
                )
            )
            sample_count = UNAVAILABLE

        prefix = f"{workload}." if multi else ""
        for field_name in ("mean", "stddev", "median", "user", "system", "min", "max"):
            fval = _opt_float(entry.get(field_name), f"results[{idx}].{field_name}")
            if fval is not None:
                summary_metrics[f"{prefix}{field_name}_s"] = fval

        cases_meta[workload] = {
            "command": str(entry.get("command", UNAVAILABLE)),
            "sample_count": sample_count,
            "nonzero_exit_count": nonzero_exits if exit_codes else UNAVAILABLE,
            "has_memory_usage_mib": bool(mem_bytes),
            "parameters": dict(entry["parameters"])
            if isinstance(entry.get("parameters"), Mapping)
            else {},
        }

    units: dict[str, str] = {"time_s": "s"}
    if any(info["has_memory_usage_mib"] for info in cases_meta.values()):
        units["memory_usage_mib"] = "MiB"

    metadata: dict[str, Any] = {
        "source_adapter": "hyperfine",
        "source_format": "json",
        "metrics_units": units,
        "cases": cases_meta,
        "unavailable_fields": sorted(set(unavailable_fields)),
        "created_utc_source": "explicit" if created_utc else "adapter_ingest",
    }

    return ReceiptEnvelope(
        run_id=run_id or f"hyperfine-{resolved_sha[:12]}",
        created_utc=norm_ts,
        hardware=hardware,
        trials=tuple(trials),
        repo=repo,
        git_sha=resolved_sha,
        summary_metrics=summary_metrics,
        metadata=metadata,
    )


def parse_hyperfine_file(
    path: Path | str,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Read and parse a hyperfine JSON file into a ReceiptEnvelope."""
    return parse_hyperfine(
        Path(path).read_bytes(),
        run_id=run_id,
        variant=variant,
        git_sha=git_sha,
        repo=repo,
        created_utc=created_utc,
    )
