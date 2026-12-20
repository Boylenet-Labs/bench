"""Adapter for oneDNN benchdnn CSV and perf log outputs."""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path
from typing import Any

from boylenet_bench.adapters.common import (
    UNAVAILABLE,
    build_hardware_metadata,
    infer_vendor_from_text,
    normalize_iso_utc,
    resolve_git_sha,
)
from boylenet_bench.receipts import (
    BenchmarkTrial,
    ReceiptEnvelope,
    ReceiptValidationError,
    SkippedReason,
    TrialStatus,
)

# Normalized metric mappings: source column/key -> (canonical metric name, unit)
_METRIC_COLUMN_MAP: dict[str, tuple[str, str]] = {
    "time_ms": ("time_ms", "ms"),
    "time(ms)": ("time_ms", "ms"),
    "min_ms": ("min_ms", "ms"),
    "min(ms)": ("min_ms", "ms"),
    "avg_ms": ("avg_ms", "ms"),
    "avg(ms)": ("avg_ms", "ms"),
    "max_ms": ("max_ms", "ms"),
    "max(ms)": ("max_ms", "ms"),
    "median_ms": ("median_ms", "ms"),
    "median(ms)": ("median_ms", "ms"),
    "gflops": ("gflops", "GFLOP/s"),
    "gops": ("gops", "GOP/s"),
    "gb_s": ("gb_s", "GB/s"),
    "gb/s": ("gb_s", "GB/s"),
    "gbytes_s": ("gb_s", "GB/s"),
    "bw": ("bandwidth", "unknown"),
    "ops": ("ops", "ops"),
    "min_op": ("min_op", "Gops"),
    "avg_op": ("avg_op", "Gops"),
}

_KV_TOKEN_RE = re.compile(r"([A-Za-z][A-Za-z0-9_/()]*)\s*:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
_COMMIT_HINT_RE = re.compile(r"(?i)(?:git_sha|commit)\s*[:=]\s*([0-9a-f]{7,40})")
_ENGINE_TOKEN_RE = re.compile(r"--engine=([A-Za-z0-9:_-]+)")
_SKIPPED_STATUSES = frozenset({"SKIPPED", "UNIMPLEMENTED", "DEFERRED", "NOT_SUPPORTED"})
_FAILED_STATUSES = frozenset({"FAILED", "MISTRUSTED", "INVALID_ARGUMENTS"})


def _parse_finite(text: str) -> float | None:
    try:
        val = float(text.strip())
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _detect_git_sha(lines: list[str], override: str | None) -> tuple[str, bool]:
    detected: str | None = None
    for line in lines:
        if line.startswith("#") or "commit" in line.lower() or "git_sha" in line.lower():
            match = _COMMIT_HINT_RE.search(line)
            if match:
                detected = match.group(1)
                break
    return resolve_git_sha(detected, override)


def _looks_like_csv_header(line: str) -> bool:
    lower = line.strip().lower()
    if not lower or "," not in lower or lower.startswith("perf,"):
        return False
    tokens = {tok.strip() for tok in lower.split(",")}
    has_id = bool(tokens & {"driver", "desc", "problem", "name", "impl"})
    has_metric = bool(tokens & set(_METRIC_COLUMN_MAP.keys()))
    return has_id and has_metric


def _parse_csv(
    lines: list[str],
    header_idx: int,
    *,
    variant: str,
) -> tuple[list[BenchmarkTrial], dict[str, str], dict[str, dict[str, Any]], str | None, str | None]:
    csv_text = "\n".join(
        line for line in lines[header_idx:] if line.strip() and not line.startswith("#")
    )
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ReceiptValidationError("benchdnn CSV header is empty")

    col_lookup = {name.strip().lower(): name for name in reader.fieldnames if name}
    trials: list[BenchmarkTrial] = []
    units: dict[str, str] = {}
    cases_meta: dict[str, dict[str, Any]] = {}
    detected_engine: str | None = None
    detected_vendor: str | None = None
    seen_workloads: dict[str, int] = {}

    for row_idx, row in enumerate(reader):
        if not row:
            continue
        driver = (row.get(col_lookup.get("driver", ""), "") or "").strip()
        engine = (row.get(col_lookup.get("engine", ""), "") or "").strip()
        impl = (row.get(col_lookup.get("impl", ""), "") or "").strip()
        desc = (
            row.get(col_lookup.get("desc", ""), "")
            or row.get(col_lookup.get("problem", ""), "")
            or row.get(col_lookup.get("name", ""), "")
            or ""
        ).strip()
        raw_status = (
            (
                row.get(col_lookup.get("status", ""), "")
                or row.get(col_lookup.get("test", ""), "")
                or ""
            )
            .strip()
            .upper()
        )

        if engine and detected_engine is None:
            detected_engine = engine
            inferred = infer_vendor_from_text(engine)
            if inferred != UNAVAILABLE:
                detected_vendor = inferred

        base_workload = (
            ":".join(part for part in (driver, desc or impl) if part) or f"row_{row_idx}"
        )
        occ = seen_workloads.get(base_workload, 0)
        seen_workloads[base_workload] = occ + 1
        workload = base_workload if occ == 0 else f"{base_workload}#{occ}"

        metrics: dict[str, float] = {}
        duration_s: float | None = None
        for col_lower, orig_name in col_lookup.items():
            if col_lower not in _METRIC_COLUMN_MAP:
                continue
            cell = (row.get(orig_name, "") or "").strip()
            if not cell:
                continue
            num = _parse_finite(cell)
            if num is None:
                if cell.lower() in {
                    "nan",
                    "inf",
                    "+inf",
                    "-inf",
                    "infinity",
                    "+infinity",
                    "-infinity",
                }:
                    raise ReceiptValidationError(
                        f"benchdnn CSV row {row_idx} ({workload}) column {orig_name!r} "
                        f"has non-finite value {cell!r}"
                    )
                continue
            metric_name, unit = _METRIC_COLUMN_MAP[col_lower]
            metrics[metric_name] = num
            units[metric_name] = unit
            if (
                metric_name in {"avg_ms", "time_ms", "median_ms"}
                and num >= 0.0
                and duration_s is None
            ):
                duration_s = num / 1000.0

        iters_raw = (row.get(col_lookup.get("iters", ""), "") or "").strip()
        iters_val = int(iters_raw) if (iters_raw.isascii() and iters_raw.isdigit()) else None

        if raw_status in _SKIPPED_STATUSES:
            trials.append(
                BenchmarkTrial(
                    trial_id=f"benchdnn-{row_idx}",
                    variant=variant,
                    workload=workload,
                    status=TrialStatus.SKIPPED,
                    skipped_reason=SkippedReason.BLOCKED_TOPOLOGY_AND_STUB,
                    metrics=metrics,
                    notes=f"benchdnn reported status={raw_status}",
                )
            )
        elif raw_status in _FAILED_STATUSES:
            trials.append(
                BenchmarkTrial(
                    trial_id=f"benchdnn-{row_idx}",
                    variant=variant,
                    workload=workload,
                    status=TrialStatus.FAILED,
                    skipped_reason=SkippedReason.FAILED_BENCHMARK,
                    duration_s=duration_s,
                    metrics=metrics,
                    notes=f"benchdnn reported status={raw_status}"
                    + (f"; impl={impl}" if impl else ""),
                )
            )
        else:
            if not metrics:
                raise ReceiptValidationError(
                    f"benchdnn CSV row {row_idx} ({workload}) contains no parseable numeric metrics"
                )
            note_parts: list[str] = []
            if raw_status and raw_status not in {"PASSED", "OK", ""}:
                note_parts.append(f"benchdnn_status={raw_status}")
            if impl:
                note_parts.append(f"impl={impl}")
            trials.append(
                BenchmarkTrial(
                    trial_id=f"benchdnn-{row_idx}",
                    variant=variant,
                    workload=workload,
                    status=TrialStatus.OK,
                    duration_s=duration_s,
                    metrics=metrics,
                    notes="; ".join(note_parts) if note_parts else None,
                )
            )

        cases_meta[workload] = {
            "driver": driver or UNAVAILABLE,
            "engine": engine or UNAVAILABLE,
            "impl": impl or UNAVAILABLE,
            "sample_count": iters_val if iters_val is not None else UNAVAILABLE,
            "source_status": raw_status or UNAVAILABLE,
        }

    return trials, units, cases_meta, detected_engine, detected_vendor


def _parse_log(
    lines: list[str],
    *,
    variant: str,
) -> tuple[list[BenchmarkTrial], dict[str, str], dict[str, dict[str, Any]], str | None, str | None]:
    trials: list[BenchmarkTrial] = []
    units: dict[str, str] = {}
    cases_meta: dict[str, dict[str, Any]] = {}
    detected_engine: str | None = None
    detected_vendor: str | None = None
    seen_workloads: dict[str, int] = {}
    last_driver: str | None = None
    last_repro_status: str | None = None
    last_repro_desc: str | None = None
    last_repro_engine: str | None = None

    def _flush_pending_repro() -> None:
        nonlocal last_repro_status, last_repro_desc, last_repro_engine
        if last_repro_status in _SKIPPED_STATUSES or last_repro_status in _FAILED_STATUSES:
            base_wl = (
                ":".join(part for part in (last_driver or "", last_repro_desc or "") if part)
                or f"case_{len(trials)}"
            )
            occ_local = seen_workloads.get(base_wl, 0)
            seen_workloads[base_wl] = occ_local + 1
            wl = base_wl if occ_local == 0 else f"{base_wl}#{occ_local}"
            if last_repro_status in _SKIPPED_STATUSES:
                trials.append(
                    BenchmarkTrial(
                        trial_id=f"benchdnn-log-{len(trials)}",
                        variant=variant,
                        workload=wl,
                        status=TrialStatus.SKIPPED,
                        skipped_reason=SkippedReason.BLOCKED_TOPOLOGY_AND_STUB,
                        metrics={},
                        notes=f"benchdnn reported status={last_repro_status}",
                    )
                )
            else:
                trials.append(
                    BenchmarkTrial(
                        trial_id=f"benchdnn-log-{len(trials)}",
                        variant=variant,
                        workload=wl,
                        status=TrialStatus.FAILED,
                        skipped_reason=SkippedReason.FAILED_BENCHMARK,
                        metrics={},
                        notes=f"benchdnn reported status={last_repro_status}",
                    )
                )
            cases_meta[wl] = {
                "driver": last_driver or UNAVAILABLE,
                "engine": last_repro_engine or UNAVAILABLE,
                "impl": UNAVAILABLE,
                "sample_count": UNAVAILABLE,
                "source_status": last_repro_status,
            }
        last_repro_status = None
        last_repro_desc = None
        last_repro_engine = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if "__REPRO:" in stripped:
            _flush_pending_repro()
            prefix = stripped.split("__REPRO:", 1)[0]
            if ":" in prefix:
                last_repro_status = prefix.split(":", 1)[1].strip().upper()
            repro = stripped.split("__REPRO:", 1)[1].strip()
            eng_match = _ENGINE_TOKEN_RE.search(repro)
            if eng_match:
                last_repro_engine = eng_match.group(1)
                if detected_engine is None:
                    detected_engine = eng_match.group(1)
                    inferred = infer_vendor_from_text(detected_engine)
                    if inferred != UNAVAILABLE:
                        detected_vendor = inferred
            drv_match = re.search(r"--([a-z0-9_]+)\b", repro)
            if drv_match and drv_match.group(1) != "engine":
                last_driver = drv_match.group(1)
            repro_tokens = repro.split()
            if repro_tokens and not repro_tokens[-1].startswith("-"):
                last_repro_desc = repro_tokens[-1]
            continue

        if stripped.startswith("tests:"):
            _flush_pending_repro()
            continue

        if not stripped.startswith("perf,"):
            continue

        row_fields = next(csv.reader([stripped]))
        # Expected shapes:
        #   perf,<engine>,<impl>,<desc>,min(ms):0.12,avg(ms):0.15,Gops:120.5,GB/s:45.2
        #   perf,<engine>,<desc>,min(ms):0.12,avg(ms):0.15
        if len(row_fields) < 4:
            continue
        engine = row_fields[1].strip()
        if engine and detected_engine is None:
            detected_engine = engine
            inferred = infer_vendor_from_text(engine)
            if inferred != UNAVAILABLE:
                detected_vendor = inferred

        metrics: dict[str, float] = {}
        non_kv_parts: list[str] = []
        for token in row_fields[2:]:
            tok = token.strip()
            kv_match = _KV_TOKEN_RE.fullmatch(tok)
            if kv_match and kv_match.group(1).lower() in _METRIC_COLUMN_MAP:
                key_lower = kv_match.group(1).lower()
                raw_num = kv_match.group(2)
                num = _parse_finite(raw_num)
                if num is None:
                    raise ReceiptValidationError(
                        f"benchdnn log field {key_lower!r} has non-finite value {raw_num!r}"
                    )
                metric_name, unit = _METRIC_COLUMN_MAP[key_lower]
                metrics[metric_name] = num
                units[metric_name] = unit
            else:
                non_kv_parts.append(tok)

        if not metrics:
            continue

        # Assign unambiguous metadata fields from remaining non-KV tokens
        impl = non_kv_parts[0] if len(non_kv_parts) >= 2 else ""
        desc = non_kv_parts[-1] if non_kv_parts else f"case_{len(trials)}"
        base_workload = (
            ":".join(part for part in (last_driver or "", desc) if part) or f"case_{len(trials)}"
        )
        occ = seen_workloads.get(base_workload, 0)
        seen_workloads[base_workload] = occ + 1
        workload = base_workload if occ == 0 else f"{base_workload}#{occ}"

        duration_s: float | None = None
        for key in ("avg_ms", "time_ms", "median_ms"):
            if key in metrics and metrics[key] >= 0.0:
                duration_s = metrics[key] / 1000.0
                break

        idx = len(trials)
        note_parts = [f"impl={impl}"] if impl else []
        if last_repro_status in _SKIPPED_STATUSES:
            trial_status = TrialStatus.SKIPPED
            skipped_reason: SkippedReason | None = SkippedReason.BLOCKED_TOPOLOGY_AND_STUB
            note_parts.append(f"benchdnn_status={last_repro_status}")
        elif last_repro_status in _FAILED_STATUSES:
            trial_status = TrialStatus.FAILED
            skipped_reason = SkippedReason.FAILED_BENCHMARK
            note_parts.append(f"benchdnn_status={last_repro_status}")
        else:
            trial_status = TrialStatus.OK
            skipped_reason = None
            if last_repro_status and last_repro_status not in {"PASSED", "OK"}:
                note_parts.append(f"benchdnn_status={last_repro_status}")

        trials.append(
            BenchmarkTrial(
                trial_id=f"benchdnn-log-{idx}",
                variant=variant,
                workload=workload,
                status=trial_status,
                skipped_reason=skipped_reason,
                duration_s=duration_s,
                metrics=metrics,
                notes="; ".join(note_parts) if note_parts else None,
            )
        )
        cases_meta[workload] = {
            "driver": last_driver or UNAVAILABLE,
            "engine": engine or UNAVAILABLE,
            "impl": impl or UNAVAILABLE,
            "sample_count": UNAVAILABLE,
            "source_status": last_repro_status or UNAVAILABLE,
        }
        last_repro_status = None
        last_repro_desc = None
        last_repro_engine = None

    _flush_pending_repro()

    if not trials:
        raise ReceiptValidationError(
            "benchdnn input contained neither a recognized CSV header nor keyed perf log lines"
        )
    return trials, units, cases_meta, detected_engine, detected_vendor


def parse_benchdnn(
    raw: str | bytes,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Parse oneDNN benchdnn CSV or keyed perf log output into a validated ReceiptEnvelope."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ReceiptValidationError(f"benchdnn input is not valid UTF-8: {exc}") from exc
    else:
        text = raw
    lines = text.splitlines()
    if not any(line.strip() for line in lines):
        raise ReceiptValidationError("benchdnn input is empty")

    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if _looks_like_csv_header(line):
            header_idx = idx
            break

    if header_idx is not None:
        source_format = "csv"
        trials, units, cases_meta, engine, vendor = _parse_csv(lines, header_idx, variant=variant)
    else:
        source_format = "log"
        trials, units, cases_meta, engine, vendor = _parse_log(lines, variant=variant)

    resolved_sha, sha_missing = _detect_git_sha(lines, git_sha)
    norm_ts, _ = normalize_iso_utc(created_utc)

    hardware, unavailable_fields = build_hardware_metadata(
        device_model=f"oneDNN {engine}" if engine else None,
        device_vendor=vendor,
        source_label=f"benchdnn ({source_format})",
    )
    if sha_missing:
        unavailable_fields.append("git_sha")
    unavailable_fields.extend(["nvml_thermal", "rapl_power"])

    summary_metrics: dict[str, float] = {}
    if len(trials) == 1 and trials[0].status is TrialStatus.OK:
        summary_metrics = dict(trials[0].metrics)
    else:
        for trial in trials:
            if trial.status is TrialStatus.OK:
                for k, v in trial.metrics.items():
                    summary_metrics[f"{trial.workload}.{k}"] = v

    metadata: dict[str, Any] = {
        "source_adapter": "benchdnn",
        "source_format": source_format,
        "metrics_units": units,
        "cases": cases_meta,
        "unavailable_fields": sorted(set(unavailable_fields)),
        "created_utc_source": "explicit" if created_utc else "adapter_ingest",
    }

    return ReceiptEnvelope(
        run_id=run_id or f"benchdnn-{resolved_sha[:12]}",
        created_utc=norm_ts,
        hardware=hardware,
        trials=tuple(trials),
        repo=repo,
        git_sha=resolved_sha,
        summary_metrics=summary_metrics,
        metadata=metadata,
    )


def parse_benchdnn_file(
    path: Path | str,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Read and parse a benchdnn CSV/log file into a ReceiptEnvelope."""
    return parse_benchdnn(
        Path(path).read_bytes(),
        run_id=run_id,
        variant=variant,
        git_sha=git_sha,
        repo=repo,
        created_utc=created_utc,
    )
