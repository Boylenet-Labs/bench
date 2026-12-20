"""Adapter for llama-bench JSON and JSONL outputs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from boylenet_bench.adapters.common import (
    UNAVAILABLE,
    build_hardware_metadata,
    infer_vendor_from_text,
    normalize_iso_utc,
    resolve_git_sha,
    sanitize_filename,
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


def _as_finite_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiptValidationError(f"llama-bench field {name} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise StrictJsonError(f"llama-bench field {name} must be finite, got {value!r}")
    return out


def _as_float_list(value: Any, name: str) -> list[float]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ReceiptValidationError(f"llama-bench field {name} must be a list")
    out: list[float] = []
    for idx, item in enumerate(value):
        num = _as_finite_float(item, f"{name}[{idx}]")
        if num is None:
            raise ReceiptValidationError(f"llama-bench field {name}[{idx}] cannot be null")
        out.append(num)
    return out


def _load_records(raw: str | bytes) -> tuple[list[Mapping[str, Any]], str]:
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StrictJsonError(f"llama-bench input is not valid UTF-8: {exc}") from exc
    else:
        text = raw
    stripped = text.strip()
    if not stripped:
        raise ReceiptValidationError("llama-bench input is empty")

    if stripped.startswith("["):
        parsed = loads_json_strict(stripped)
        if not isinstance(parsed, list) or not parsed:
            raise ReceiptValidationError("llama-bench JSON array must be non-empty")
        records: list[Mapping[str, Any]] = []
        for idx, item in enumerate(parsed):
            if not isinstance(item, Mapping):
                raise ReceiptValidationError(f"llama-bench record[{idx}] must be a JSON object")
            records.append(item)
        return records, "json"

    records = []
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        entry = line.strip()
        if not entry:
            continue
        parsed_line = loads_json_strict(entry)
        if not isinstance(parsed_line, Mapping):
            raise ReceiptValidationError(f"llama-bench JSONL line {line_no} must be a JSON object")
        records.append(parsed_line)
    if not records:
        raise ReceiptValidationError("llama-bench JSONL input contains no records")
    return records, "jsonl"


def _workload_name(rec: Mapping[str, Any], index: int) -> str:
    n_prompt = rec.get("n_prompt")
    n_gen = rec.get("n_gen")
    n_depth = rec.get("n_depth")
    parts: list[str] = []
    if isinstance(n_prompt, int) and not isinstance(n_prompt, bool) and n_prompt > 0:
        parts.append(f"pp{n_prompt}")
    if isinstance(n_gen, int) and not isinstance(n_gen, bool) and n_gen > 0:
        parts.append(f"tg{n_gen}")
    if isinstance(n_depth, int) and not isinstance(n_depth, bool) and n_depth > 0:
        parts.append(f"d{n_depth}")
    return "_".join(parts) if parts else f"case_{index}"


def parse_llama_bench(
    raw: str | bytes,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Parse llama-bench JSON array or JSONL output into a validated ReceiptEnvelope."""
    records, fmt = _load_records(raw)
    first = records[0]

    gpu_info = str(first["gpu_info"]).strip() if first.get("gpu_info") else ""
    cpu_info = str(first["cpu_info"]).strip() if first.get("cpu_info") else ""
    backends = str(first["backends"]).strip() if first.get("backends") else ""

    device_model = gpu_info or cpu_info or None
    if gpu_info:
        device_vendor = infer_vendor_from_text(gpu_info)
        if device_vendor == UNAVAILABLE and backends:
            device_vendor = infer_vendor_from_text(backends)
        if device_vendor == UNAVAILABLE and cpu_info:
            device_vendor = infer_vendor_from_text(cpu_info)
    else:
        vendor_hint = " ".join(part for part in (backends, cpu_info) if part)
        device_vendor = infer_vendor_from_text(vendor_hint)

    detected_commit = str(first["build_commit"]).strip() if first.get("build_commit") else None
    resolved_sha, sha_missing = resolve_git_sha(detected_commit, git_sha)

    raw_ts = created_utc or (str(first["test_time"]).strip() if first.get("test_time") else None)
    norm_ts, assumed_utc = normalize_iso_utc(raw_ts)

    hardware, unavailable_fields = build_hardware_metadata(
        device_model=device_model,
        device_vendor=device_vendor if device_vendor != UNAVAILABLE else None,
        cpu_model=cpu_info or None,
        source_label=f"llama-bench ({fmt})",
    )
    if sha_missing:
        unavailable_fields.append("git_sha")
    unavailable_fields.extend(["nvml_thermal", "rapl_power"])

    trials: list[BenchmarkTrial] = []
    summary_metrics: dict[str, float] = {}
    cases_meta: dict[str, dict[str, Any]] = {}
    sample_counts: dict[str, int] = {}
    workload_seen: dict[str, int] = {}
    omitted_opsec: list[str] = []

    for idx, rec in enumerate(records):
        base_workload = _workload_name(rec, idx)
        occ = workload_seen.get(base_workload, 0)
        workload_seen[base_workload] = occ + 1
        workload = base_workload if occ == 0 else f"{base_workload}_{occ}"

        samples_ts = _as_float_list(rec.get("samples_ts"), "samples_ts")
        samples_ns = _as_float_list(rec.get("samples_ns"), "samples_ns")
        avg_ts = _as_finite_float(rec.get("avg_ts"), "avg_ts")
        stddev_ts = _as_finite_float(rec.get("stddev_ts"), "stddev_ts")
        avg_ns = _as_finite_float(rec.get("avg_ns"), "avg_ns")
        stddev_ns = _as_finite_float(rec.get("stddev_ns"), "stddev_ns")

        case_ts_raw = str(rec["test_time"]).strip() if rec.get("test_time") else None
        case_ts, _ = normalize_iso_utc(case_ts_raw) if case_ts_raw else (norm_ts, assumed_utc)

        if samples_ts or samples_ns:
            n_samples = max(len(samples_ts), len(samples_ns))
            sample_counts[workload] = n_samples
            for s_idx in range(n_samples):
                metrics: dict[str, float] = {}
                dur_s: float | None = None
                if s_idx < len(samples_ts):
                    metrics["throughput_tok_s"] = samples_ts[s_idx]
                if s_idx < len(samples_ns):
                    ns_val = samples_ns[s_idx]
                    metrics["duration_ms"] = ns_val / 1_000_000.0
                    if ns_val >= 0.0:
                        dur_s = ns_val / 1_000_000_000.0
                trials.append(
                    BenchmarkTrial(
                        trial_id=f"{workload}-{s_idx}",
                        variant=variant,
                        workload=workload,
                        status=TrialStatus.OK,
                        seed=None,
                        duration_s=dur_s,
                        metrics=metrics,
                        timestamp_utc=case_ts,
                    )
                )
        else:
            metrics = {}
            dur_s = None
            if avg_ts is not None:
                metrics["throughput_tok_s"] = avg_ts
            if avg_ns is not None:
                metrics["duration_ms"] = avg_ns / 1_000_000.0
                if avg_ns >= 0.0:
                    dur_s = avg_ns / 1_000_000_000.0
            if not metrics:
                raise ReceiptValidationError(
                    f"llama-bench record[{idx}] ({workload}) lacks avg_ts, avg_ns, and sample lists"
                )
            trials.append(
                BenchmarkTrial(
                    trial_id=f"{workload}-summary-0",
                    variant=variant,
                    workload=workload,
                    status=TrialStatus.OK,
                    duration_s=dur_s,
                    metrics=metrics,
                    timestamp_utc=case_ts,
                    notes="Summary record only; raw samples_ts/samples_ns unavailable.",
                )
            )
            sample_counts[workload] = -1  # Explicitly marked absent below

        if avg_ts is not None:
            summary_metrics[f"{workload}.avg_tok_s"] = avg_ts
        if stddev_ts is not None:
            summary_metrics[f"{workload}.stddev_tok_s"] = stddev_ts
        if avg_ns is not None:
            summary_metrics[f"{workload}.avg_ms"] = avg_ns / 1_000_000.0
        if stddev_ns is not None:
            summary_metrics[f"{workload}.stddev_ms"] = stddev_ns / 1_000_000.0

        raw_model_size = rec.get("model_size")
        model_size_mib: float | None = None
        if isinstance(raw_model_size, int) and not isinstance(raw_model_size, bool):
            model_size_mib = bytes_to_mib(float(raw_model_size))

        raw_filename = str(rec["model_filename"]) if rec.get("model_filename") else None
        safe_filename, dir_stripped = sanitize_filename(raw_filename)
        if dir_stripped:
            omitted_opsec.append("model_filename.dir")

        case_info: dict[str, Any] = {
            "sample_count": sample_counts[workload]
            if sample_counts[workload] >= 0
            else UNAVAILABLE,
            "backends": backends or UNAVAILABLE,
            "model_filename": safe_filename if safe_filename is not None else UNAVAILABLE,
            "model_type": str(rec["model_type"]) if rec.get("model_type") else UNAVAILABLE,
            "model_size_mib": model_size_mib if model_size_mib is not None else UNAVAILABLE,
            "n_batch": rec.get("n_batch") if rec.get("n_batch") is not None else UNAVAILABLE,
            "n_threads": rec.get("n_threads") if rec.get("n_threads") is not None else UNAVAILABLE,
            "n_gpu_layers": (
                rec.get("n_gpu_layers") if rec.get("n_gpu_layers") is not None else UNAVAILABLE
            ),
            "flash_attn": rec.get("flash_attn")
            if rec.get("flash_attn") is not None
            else UNAVAILABLE,
            "type_k": str(rec["type_k"]) if rec.get("type_k") else UNAVAILABLE,
            "type_v": str(rec["type_v"]) if rec.get("type_v") else UNAVAILABLE,
            "build_number": rec.get("build_number")
            if rec.get("build_number") is not None
            else UNAVAILABLE,
        }
        cases_meta[workload] = case_info

    final_run_id = run_id or f"llama-bench-{resolved_sha[:12]}"
    metadata: dict[str, Any] = {
        "source_adapter": "llama-bench",
        "source_format": fmt,
        "metrics_units": {
            "throughput_tok_s": "tokens/s",
            "duration_ms": "ms",
        },
        "cases": cases_meta,
        "unavailable_fields": sorted(set(unavailable_fields)),
        "opsec_omitted_fields": sorted(set(omitted_opsec)),
        "datetime_tz_assumed_utc": assumed_utc,
        "created_utc_source": "explicit"
        if created_utc
        else ("test_time" if first.get("test_time") else "adapter_ingest"),
    }

    return ReceiptEnvelope(
        run_id=final_run_id,
        created_utc=norm_ts,
        hardware=hardware,
        trials=tuple(trials),
        repo=repo,
        git_sha=resolved_sha,
        summary_metrics=summary_metrics,
        metadata=metadata,
    )


def parse_llama_bench_file(
    path: Path | str,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Read and parse a llama-bench JSON/JSONL file into a ReceiptEnvelope."""
    return parse_llama_bench(
        Path(path).read_bytes(),
        run_id=run_id,
        variant=variant,
        git_sha=git_sha,
        repo=repo,
        created_utc=created_utc,
    )
