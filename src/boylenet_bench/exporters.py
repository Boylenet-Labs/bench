"""Exporters for boylenet-bench receipts (Bencher Metric Format JSON)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from boylenet_bench.opsec import scan_text
from boylenet_bench.receipts import (
    ReceiptEnvelope,
    StrictJsonError,
    TrialStatus,
    dump_json_strict,
    validate_receipt_file,
)
from boylenet_bench.stats import describe

BoundsMode = Literal["ci", "minmax", "iqr"]


def _quantile_sorted(sorted_vals: list[float], q: float) -> float:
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


def _bootstrap_median_bounds(
    values: list[float],
    *,
    ci_level: float,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    n = len(values)
    rng = random.Random(seed)
    randrange = rng.randrange
    samples: list[float] = []
    for _ in range(n_resamples):
        resample = [values[randrange(n)] for _j in range(n)]
        resample.sort()
        samples.append(_quantile_sorted(resample, 0.5))
    samples.sort()
    alpha = 1.0 - ci_level
    return _quantile_sorted(samples, alpha / 2.0), _quantile_sorted(samples, 1.0 - alpha / 2.0)


def validate_bmf(payload: Any) -> None:
    """Validate Bencher Metric Format (BMF) JSON structure and finite bounds.

    Schema:
      ``{benchmark_name: {measure_name: {"value": float, "lower_value"?: float,
      "upper_value"?: float}}}``
    """
    if not isinstance(payload, Mapping):
        raise ValueError("BMF payload must be a JSON object mapping benchmark names to measures")
    if not payload:
        raise ValueError("BMF payload must contain at least one benchmark")
    for bench_name, measures in payload.items():
        if not isinstance(bench_name, str) or not bench_name.strip():
            raise ValueError("BMF benchmark name must be a non-empty string")
        if not isinstance(measures, Mapping) or not measures:
            raise ValueError(f"BMF benchmark {bench_name!r} must map to a non-empty object")
        for measure_name, entry in measures.items():
            if not isinstance(measure_name, str) or not measure_name.strip():
                raise ValueError(
                    f"BMF measure name under {bench_name!r} must be a non-empty string"
                )
            if not isinstance(entry, Mapping):
                raise ValueError(f"BMF entry {bench_name}.{measure_name} must be an object")
            allowed = {"value", "lower_value", "upper_value"}
            unknown = set(entry.keys()) - allowed
            if unknown:
                raise ValueError(
                    f"BMF entry {bench_name}.{measure_name} has unknown keys: "
                    f"{', '.join(sorted(unknown))}"
                )
            if "value" not in entry:
                raise ValueError(f"BMF entry {bench_name}.{measure_name} missing 'value'")
            val = entry["value"]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(
                    f"BMF entry {bench_name}.{measure_name}.value must be a finite number"
                )
            fval = float(val)
            if "lower_value" in entry:
                lo = entry["lower_value"]
                if (
                    isinstance(lo, bool)
                    or not isinstance(lo, (int, float))
                    or not math.isfinite(lo)
                ):
                    raise ValueError(
                        f"BMF entry {bench_name}.{measure_name}.lower_value must be a finite number"
                    )
                if float(lo) > fval:
                    raise ValueError(
                        f"BMF entry {bench_name}.{measure_name}: lower_value ({lo}) > value ({val})"
                    )
            if "upper_value" in entry:
                hi = entry["upper_value"]
                if (
                    isinstance(hi, bool)
                    or not isinstance(hi, (int, float))
                    or not math.isfinite(hi)
                ):
                    raise ValueError(
                        f"BMF entry {bench_name}.{measure_name}.upper_value must be a finite number"
                    )
                if float(hi) < fval:
                    raise ValueError(
                        f"BMF entry {bench_name}.{measure_name}: upper_value ({hi}) < value ({val})"
                    )


def export_bmf(
    receipt: ReceiptEnvelope,
    *,
    variant: str | None = None,
    bounds: BoundsMode = "ci",
    ci_level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
    include_variant: bool | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Export OK trials from a ReceiptEnvelope to Bencher Metric Format (BMF) JSON.

    Omits ``lower_value`` and ``upper_value`` for single-sample metrics rather than
    fabricating bounds. Guarantees ``lower_value <= value <= upper_value`` for all
    multi-sample entries.
    """
    if bounds not in {"ci", "minmax", "iqr"}:
        raise ValueError(f"Unsupported bounds mode: {bounds!r}")
    if isinstance(ci_level, bool) or not math.isfinite(ci_level) or not (0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be strictly between 0 and 1")
    if isinstance(n_resamples, bool) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    ok_trials = [t for t in receipt.trials if t.status is TrialStatus.OK]
    if variant is not None:
        ok_trials = [t for t in ok_trials if t.variant == variant]
    if not ok_trials:
        raise ValueError("No status='ok' trials available to export to BMF")

    distinct_variants = {t.variant for t in ok_trials}
    qualify_variant = len(distinct_variants) > 1 if include_variant is None else include_variant

    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    sensitive_rules = {
        "local_abs_path",
        "private_ipv4",
        "secret_token",
        "gpu_uuid",
        "mac_address",
        "non_noreply_email",
    }
    for trial in ok_trials:
        bench_key = f"{trial.workload}::{trial.variant}" if qualify_variant else trial.workload
        key_findings = [
            f for f in scan_text(bench_key, source_path="<bmf_key>") if f.rule in sensitive_rules
        ]
        if key_findings:
            rules = ", ".join(sorted({f.rule for f in key_findings}))
            raise ValueError(
                f"BMF benchmark key {bench_key!r} contains OPSEC-sensitive data ({rules})"
            )
        for metric_name, metric_val in trial.metrics.items():
            if not math.isfinite(metric_val):
                raise StrictJsonError(
                    f"Non-finite metric value in {bench_key}.{metric_name}: {metric_val!r}"
                )
            grouped[bench_key][metric_name].append(float(metric_val))

    bmf: dict[str, dict[str, dict[str, float]]] = {}
    pair_idx = 0
    for bench_key in sorted(grouped):
        measures: dict[str, dict[str, float]] = {}
        for measure_name in sorted(grouped[bench_key]):
            vals = grouped[bench_key][measure_name]
            stats = describe(vals)
            point = stats.median
            if len(vals) < 2:
                measures[measure_name] = {"value": point}
            else:
                if bounds == "minmax":
                    lo, hi = stats.min_val, stats.max_val
                elif bounds == "iqr":
                    lo, hi = stats.q25, stats.q75
                else:
                    lo, hi = _bootstrap_median_bounds(
                        vals,
                        ci_level=ci_level,
                        n_resamples=n_resamples,
                        seed=seed + pair_idx,
                    )
                pair_idx += 1
                measures[measure_name] = {
                    "value": point,
                    "lower_value": min(lo, point),
                    "upper_value": max(hi, point),
                }
        bmf[bench_key] = measures

    validate_bmf(bmf)
    return bmf


def export_bmf_file(
    receipt_path: Path | str,
    *,
    out_path: Path | str | None = None,
    variant: str | None = None,
    bounds: BoundsMode = "ci",
    ci_level: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
    include_variant: bool | None = None,
    allow_throttled_ok: bool = False,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load and validate a receipt JSON file, export BMF, and optionally write it."""
    receipt = validate_receipt_file(receipt_path, allow_throttled_ok=allow_throttled_ok)
    bmf = export_bmf(
        receipt,
        variant=variant,
        bounds=bounds,
        ci_level=ci_level,
        n_resamples=n_resamples,
        seed=seed,
        include_variant=include_variant,
    )
    if out_path is not None:
        dump_json_strict(bmf, out_path)
    return bmf
