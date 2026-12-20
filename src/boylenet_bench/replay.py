"""Replay v0.1: git-commit regression tracking, thermal purity gates, and bisect planning."""

from __future__ import annotations

import math
import os
import random
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

from boylenet_bench.receipts import (
    NvmlThermalSummary,
    ReceiptEnvelope,
    ReceiptValidationError,
    SkippedReason,
    TrialStatus,
    dump_json_strict,
    load_json_strict,
)
from boylenet_bench.stats import (
    OperatingRegion,
    PracticalThreshold,
    SummaryStats,
    classify_operating_region,
    compare_paired,
    describe,
    holm_bonferroni,
)

EXIT_OK: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_REGRESSION: Final[int] = 2
EXIT_THERMAL_REJECT: Final[int] = 3
EXIT_INCONCLUSIVE: Final[int] = 4
EXIT_USAGE: Final[int] = 64

PairingMode = Literal["auto", "paired", "unpaired"]
TestMethod = Literal["wilcoxon_signed_rank", "mann_whitney_u"]
BootstrapStatistic = Literal["median_diff", "median_ratio", "mean_diff"]
SubprocessRunner = Callable[[Sequence[str], Path | None], subprocess.CompletedProcess[str]]

_GIT_ENV_SCRUB_KEYS: Final[frozenset[str]] = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_PREFIX",
    }
)
_SAFE_COMMIT_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[.\-/\s_]+")

# Cost/error/latency tokens ALWAYS classify lower-is-better even inside rate
# names (e.g., ms_per_step, joules_per_sec, errors_per_s, https_failures).
_LOWER_COST_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "ms",
        "us",
        "ns",
        "duration",
        "latency",
        "lat",
        "time",
        "ttft",
        "tpot",
        "p50",
        "p90",
        "p95",
        "p99",
        "p999",
        "cycles",
        "energy",
        "j",
        "joule",
        "joules",
        "watt",
        "watts",
        "w",
        "power",
        "temp",
        "celsius",
        "stddev",
        "std",
        "iqr",
        "mad",
        "err",
        "error",
        "errors",
        "fail",
        "failure",
        "failures",
        "miss",
        "misses",
        "drop",
        "drops",
        "fault",
        "faults",
        "stall",
        "stalls",
        "retry",
        "retries",
        "loss",
        "ppl",
        "perplexity",
        "memory",
        "vram",
    }
)
# Bare time/size unit tokens checked AFTER rate patterns so tokens_per_second,
# samples_per_sec, bytes_per_s, bandwidth_mib_s, gib_s classify higher-is-better,
# while standalone elapsed_sec, peak_mib, vram_gib, alloc_bytes classify lower.
_LOWER_UNIT_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "s",
        "sec",
        "secs",
        "second",
        "seconds",
        "byte",
        "bytes",
        "mib",
        "gib",
    }
)
_RATE_TIME_DENOMS: Final[frozenset[str]] = frozenset({"s", "sec", "secs", "second", "seconds"})
_RATE_WORK_NUMERATORS: Final[frozenset[str]] = frozenset(
    {
        "tok",
        "token",
        "tokens",
        "op",
        "ops",
        "req",
        "reqs",
        "request",
        "requests",
        "sample",
        "samples",
        "predicted",
        "eval",
        "gen",
        "decode",
        "prefill",
        "byte",
        "bytes",
        "kb",
        "kib",
        "mb",
        "mib",
        "gb",
        "gib",
        "tb",
        "tib",
    }
)
_HIGHER_SINGLE_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "throughput",
        "speedup",
        "bandwidth",
        "gflops",
        "tflops",
        "gops",
        "flops",
        "gbps",
        "mbps",
        "tps",
        "qps",
        "rps",
        "fps",
        "ops",
        "score",
        "accuracy",
        "acc",
    }
)
_HIGHER_COMPOUND_NAMES: Final[frozenset[str]] = frozenset({"min_op", "avg_op", "max_op"})


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _validate_series(values: Sequence[float], name: str) -> list[float]:
    if not values:
        raise ValueError(f"{name} must be non-empty")
    return [_require_finite(v, f"{name}[{i}]") for i, v in enumerate(values)]


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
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


def _rank_values_with_ties(values: Sequence[float]) -> tuple[list[float], list[int]]:
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        val = values[order[i]]
        while j < n and values[order[j]] == val:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        count = j - i
        if count > 1:
            tie_counts.append(count)
        i = j
    return ranks, tie_counts


def infer_higher_is_better(metric_name: str) -> bool | None:
    """Infer metric optimization direction via strict token matching.

    Returns ``True`` (higher is better), ``False`` (lower is better), or ``None``
    when the metric name is ambiguous/unknown so callers can fail closed.
    """
    normalized = metric_name.strip().lower()
    tokens = [tok for tok in _TOKEN_SPLIT_RE.split(normalized) if tok]
    if not tokens:
        return None
    token_set = set(tokens)
    if token_set & _LOWER_COST_TOKENS:
        return False
    if normalized in _HIGHER_COMPOUND_NAMES:
        return True
    if token_set & _HIGHER_SINGLE_TOKENS:
        return True
    if any(
        tokens[i] in _RATE_WORK_NUMERATORS and tokens[i + 1] in _RATE_TIME_DENOMS
        for i in range(len(tokens) - 1)
    ):
        return True
    if any(
        tokens[i] in _RATE_WORK_NUMERATORS
        and tokens[i + 1] == "per"
        and tokens[i + 2] in _RATE_TIME_DENOMS
        for i in range(len(tokens) - 2)
    ):
        return True
    if token_set & _LOWER_UNIT_TOKENS:
        return False
    return None


# ---------------------------------------------------------------------------
# Thermal & power purity guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThermalSample:
    """Single pre- or post-run thermal/p-state/throttling telemetry sample."""

    temp_c: float
    pstate: str | None = None
    sw_thermal_slowdown: bool | None = None
    hw_thermal_slowdown: bool | None = None
    power_w: float | None = None
    throttle_reasons: tuple[str, ...] = ()
    timestamp_utc: str | None = None

    def __post_init__(self) -> None:
        temp = _require_finite(self.temp_c, "temp_c")
        if not (0.0 <= temp <= 130.0):
            raise ValueError(f"temp_c out of plausible range [0, 130] C: {temp}")
        if self.power_w is not None and _require_finite(self.power_w, "power_w") < 0.0:
            raise ValueError("power_w must be >= 0")
        if self.sw_thermal_slowdown is not None and not isinstance(self.sw_thermal_slowdown, bool):
            raise ValueError("sw_thermal_slowdown must be bool or None")
        if self.hw_thermal_slowdown is not None and not isinstance(self.hw_thermal_slowdown, bool):
            raise ValueError("hw_thermal_slowdown must be bool or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_c": self.temp_c,
            "pstate": self.pstate,
            "sw_thermal_slowdown": self.sw_thermal_slowdown,
            "hw_thermal_slowdown": self.hw_thermal_slowdown,
            "power_w": self.power_w,
            "throttle_reasons": list(self.throttle_reasons),
            "timestamp_utc": self.timestamp_utc,
        }

    @classmethod
    def from_dict(cls, data: Any) -> ThermalSample:
        if not isinstance(data, Mapping):
            raise ValueError("thermal sample must be a JSON object")
        if "temp_c" not in data:
            raise ValueError("thermal sample missing required field 'temp_c'")
        raw_reasons = data.get("throttle_reasons", [])
        if not isinstance(raw_reasons, list) or not all(
            isinstance(r, str) and r.strip() for r in raw_reasons
        ):
            raise ValueError("thermal sample throttle_reasons must be a list of non-empty strings")
        pstate_raw = data.get("pstate")
        if pstate_raw is not None and (not isinstance(pstate_raw, str) or not pstate_raw.strip()):
            raise ValueError("thermal sample pstate must be a non-empty string or null")
        ts_raw = data.get("timestamp_utc")
        if ts_raw is not None and not isinstance(ts_raw, str):
            raise ValueError("thermal sample timestamp_utc must be a string or null")
        sw = data.get("sw_thermal_slowdown")
        hw = data.get("hw_thermal_slowdown")
        if sw is not None and not isinstance(sw, bool):
            raise ValueError("thermal sample sw_thermal_slowdown must be a bool or null")
        if hw is not None and not isinstance(hw, bool):
            raise ValueError("thermal sample hw_thermal_slowdown must be a bool or null")
        return cls(
            temp_c=_require_finite(data["temp_c"], "thermal_sample.temp_c"),
            pstate=pstate_raw.strip() if isinstance(pstate_raw, str) else None,
            sw_thermal_slowdown=sw,
            hw_thermal_slowdown=hw,
            power_w=(
                None
                if data.get("power_w") is None
                else _require_finite(data["power_w"], "thermal_sample.power_w")
            ),
            throttle_reasons=tuple(r.strip() for r in raw_reasons),
            timestamp_utc=ts_raw,
        )


@dataclass(frozen=True, slots=True)
class ThermalGateConfig:
    """Thermal and power-state purity thresholds for reproducible benchmark runs."""

    max_start_temp_c: float = 55.0
    require_pstate: str | None = "P8"
    require_zero_sw_thermal_slowdown: bool = True
    require_zero_hw_thermal_slowdown: bool = True
    max_peak_temp_c: float | None = None
    allow_missing_pstate: bool = False
    allow_missing_slowdown: bool = False

    def __post_init__(self) -> None:
        start = _require_finite(self.max_start_temp_c, "max_start_temp_c")
        if not (0.0 <= start <= 130.0):
            raise ValueError(f"max_start_temp_c out of plausible range [0, 130] C: {start}")
        if self.max_peak_temp_c is not None:
            peak = _require_finite(self.max_peak_temp_c, "max_peak_temp_c")
            if not (0.0 <= peak <= 130.0):
                raise ValueError(f"max_peak_temp_c out of plausible range [0, 130] C: {peak}")
            if peak < start:
                raise ValueError("max_peak_temp_c must be >= max_start_temp_c")
        if self.require_pstate is not None and not self.require_pstate.strip():
            raise ValueError("require_pstate must be non-empty or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_start_temp_c": self.max_start_temp_c,
            "require_pstate": self.require_pstate,
            "require_zero_sw_thermal_slowdown": self.require_zero_sw_thermal_slowdown,
            "require_zero_hw_thermal_slowdown": self.require_zero_hw_thermal_slowdown,
            "max_peak_temp_c": self.max_peak_temp_c,
            "allow_missing_pstate": self.allow_missing_pstate,
            "allow_missing_slowdown": self.allow_missing_slowdown,
        }


@dataclass(frozen=True, slots=True)
class ThermalGateVerdict:
    """Outcome of validating pre/post telemetry against ThermalGateConfig."""

    passed: bool
    reasons: tuple[str, ...]
    recommended_status: TrialStatus
    recommended_skipped_reason: SkippedReason | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "recommended_status": self.recommended_status.value,
            "recommended_skipped_reason": (
                None
                if self.recommended_skipped_reason is None
                else self.recommended_skipped_reason.value
            ),
        }


def evaluate_thermal_gate(
    config: ThermalGateConfig,
    *,
    pre_sample: ThermalSample,
    post_samples: Sequence[ThermalSample] = (),
    nvml_summary: NvmlThermalSummary | None = None,
) -> ThermalGateVerdict:
    """Validate pre/post thermal telemetry samples and reject impure runs honestly."""
    pre_reasons: list[str] = []
    throttle_reasons: list[str] = []

    if pre_sample.temp_c > config.max_start_temp_c:
        pre_reasons.append(
            f"start_temp_c {pre_sample.temp_c:.1f}C > max_start_temp_c "
            f"{config.max_start_temp_c:.1f}C"
        )

    if config.require_pstate is not None:
        expected = config.require_pstate.strip().upper()
        if pre_sample.pstate is None:
            if not config.allow_missing_pstate:
                pre_reasons.append(f"pre_sample pstate missing (required {expected}; fail-closed)")
        elif pre_sample.pstate.strip().upper() != expected:
            pre_reasons.append(f"pre_sample pstate {pre_sample.pstate!r} != required {expected!r}")

    all_samples = [("pre", pre_sample), *((f"post[{i}]", s) for i, s in enumerate(post_samples))]
    for label, sample in all_samples:
        if config.require_zero_sw_thermal_slowdown:
            if sample.sw_thermal_slowdown is True:
                throttle_reasons.append(f"{label}: sw_thermal_slowdown active")
            elif sample.sw_thermal_slowdown is None and not config.allow_missing_slowdown:
                pre_reasons.append(f"{label}: sw_thermal_slowdown missing (fail-closed)")
        if config.require_zero_hw_thermal_slowdown:
            if sample.hw_thermal_slowdown is True:
                throttle_reasons.append(f"{label}: hw_thermal_slowdown active")
            elif sample.hw_thermal_slowdown is None and not config.allow_missing_slowdown:
                pre_reasons.append(f"{label}: hw_thermal_slowdown missing (fail-closed)")
        if sample.throttle_reasons:
            throttle_reasons.append(
                f"{label}: throttle_reasons={', '.join(sample.throttle_reasons)}"
            )
        if config.max_peak_temp_c is not None and sample.temp_c > config.max_peak_temp_c:
            throttle_reasons.append(
                f"{label}: temp_c {sample.temp_c:.1f}C > max_peak_temp_c "
                f"{config.max_peak_temp_c:.1f}C"
            )

    if nvml_summary is not None:
        if nvml_summary.start_temp_c > config.max_start_temp_c:
            pre_reasons.append(
                f"nvml_summary.start_temp_c {nvml_summary.start_temp_c:.1f}C > "
                f"max_start_temp_c {config.max_start_temp_c:.1f}C"
            )
        if nvml_summary.throttled:
            detail = f"events={nvml_summary.throttle_events}" + (
                f", reasons={','.join(nvml_summary.throttle_reasons)}"
                if nvml_summary.throttle_reasons
                else ""
            )
            throttle_reasons.append(f"nvml_summary: throttling detected ({detail})")
        if config.max_peak_temp_c is not None and nvml_summary.peak_temp_c > config.max_peak_temp_c:
            throttle_reasons.append(
                f"nvml_summary.peak_temp_c {nvml_summary.peak_temp_c:.1f}C > "
                f"max_peak_temp_c {config.max_peak_temp_c:.1f}C"
            )

    all_reasons = tuple(pre_reasons + throttle_reasons)
    if not all_reasons:
        return ThermalGateVerdict(
            passed=True,
            reasons=(),
            recommended_status=TrialStatus.OK,
            recommended_skipped_reason=None,
        )
    if throttle_reasons:
        return ThermalGateVerdict(
            passed=False,
            reasons=all_reasons,
            recommended_status=TrialStatus.REJECTED,
            recommended_skipped_reason=SkippedReason.REJECTED_THERMAL_THROTTLE,
        )
    return ThermalGateVerdict(
        passed=False,
        reasons=all_reasons,
        recommended_status=TrialStatus.SKIPPED,
        recommended_skipped_reason=SkippedReason.SKIPPED_THERMAL,
    )


def run_with_thermal_gate[T](
    config: ThermalGateConfig,
    *,
    sample_fn: Callable[[], ThermalSample],
    workload_fn: Callable[[], T],
    nvml_summary_fn: Callable[[], NvmlThermalSummary | None] | None = None,
) -> tuple[ThermalGateVerdict, T | None]:
    """Execute ``workload_fn`` only if pre-run thermal gate passes; validate post-run too."""
    pre = sample_fn()
    pre_verdict = evaluate_thermal_gate(config, pre_sample=pre)
    if not pre_verdict.passed:
        return pre_verdict, None

    result = workload_fn()
    post = sample_fn()
    nvml_summary = nvml_summary_fn() if nvml_summary_fn is not None else None
    final_verdict = evaluate_thermal_gate(
        config,
        pre_sample=pre,
        post_samples=(post,),
        nvml_summary=nvml_summary,
    )
    return final_verdict, result


def evaluate_thermal_telemetry_file(
    path: Path | str,
    config: ThermalGateConfig,
) -> ThermalGateVerdict:
    """Load a telemetry JSON file (pre_sample, optional post_samples, nvml_summary) and check."""
    raw = load_json_strict(path)
    if not isinstance(raw, Mapping) or "pre_sample" not in raw:
        raise ValueError("telemetry JSON must be an object containing 'pre_sample'")
    pre = ThermalSample.from_dict(raw["pre_sample"])
    post_raw = raw.get("post_samples", [])
    if not isinstance(post_raw, list):
        raise ValueError("telemetry JSON 'post_samples' must be a list")
    post_samples = tuple(ThermalSample.from_dict(item) for item in post_raw)
    nvml_raw = raw.get("nvml_summary")
    nvml_summary = None if nvml_raw is None else NvmlThermalSummary.from_dict(nvml_raw)
    return evaluate_thermal_gate(
        config,
        pre_sample=pre,
        post_samples=post_samples,
        nvml_summary=nvml_summary,
    )


# ---------------------------------------------------------------------------
# Unpaired statistics helpers (exact tie-aware Mann-Whitney U + bootstrap CI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MannWhitneyResult:
    """Result of a two-sided Mann-Whitney U test (exact permutation DP or asymptotic)."""

    u_stat: float
    u_baseline: float
    u_candidate: float
    p_value: float
    n_baseline: int
    n_candidate: int
    method: str
    has_ties: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "u_stat": self.u_stat,
            "u_baseline": self.u_baseline,
            "u_candidate": self.u_candidate,
            "p_value": self.p_value,
            "n_baseline": self.n_baseline,
            "n_candidate": self.n_candidate,
            "method": self.method,
            "has_ties": self.has_ties,
        }


def _mann_whitney_exact_perm_two_sided(
    doubled_ranks: Sequence[int],
    n1: int,
    obs_r2_sum: int,
) -> float:
    """Exact two-sided permutation p-value over doubled integer midranks (handles ties)."""
    n_total = len(doubled_ranks)
    mu2 = n1 * (n_total + 1)
    obs_dev = abs(obs_r2_sum - mu2)
    if obs_dev == 0:
        return 1.0

    dp: list[dict[int, int]] = [{} for _ in range(n1 + 1)]
    dp[0][0] = 1
    for idx, r2 in enumerate(doubled_ranks, start=1):
        max_k = min(n1, idx)
        for k in range(max_k, 0, -1):
            prev = dp[k - 1]
            curr = dp[k]
            for s, count in prev.items():
                ns = s + r2
                curr[ns] = curr.get(ns, 0) + count

    tail = sum(count for r2_sum, count in dp[n1].items() if abs(r2_sum - mu2) >= obs_dev)
    total_combos = math.comb(n_total, n1)
    return min(1.0, tail / total_combos)


def mann_whitney_u(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    exact_max_n_total: int = 30,
    exact_max_pairs: int = 400,
    continuity_correction: bool = False,
) -> MannWhitneyResult:
    """Compute a two-sided unpaired Mann-Whitney U test.

    Uses exact conditional permutation DP over doubled integer midranks whenever
    ``n1 + n2 <= exact_max_n_total`` and ``n1 * n2 <= exact_max_pairs`` (including
    when ties are present), avoiding anti-conservative small-sample normal p-values.
    """
    base = _validate_series(baseline, "baseline")
    cand = _validate_series(candidate, "candidate")
    n1 = len(base)
    n2 = len(cand)
    n_total = n1 + n2

    combined = base + cand
    ranks, tie_counts = _rank_values_with_ties(combined)
    has_ties = bool(tie_counts)
    r_base = math.fsum(ranks[:n1])
    u_base = r_base - n1 * (n1 + 1) / 2.0
    u_cand = float(n1 * n2) - u_base
    u_min = min(u_base, u_cand)

    if n_total <= exact_max_n_total and (n1 * n2) <= exact_max_pairs:
        doubled_ranks = [round(r * 2.0) for r in ranks]
        obs_r2_sum = sum(doubled_ranks[:n1])
        p_value = _mann_whitney_exact_perm_two_sided(doubled_ranks, n1, obs_r2_sum)
        return MannWhitneyResult(
            u_stat=u_min,
            u_baseline=u_base,
            u_candidate=u_cand,
            p_value=p_value,
            n_baseline=n1,
            n_candidate=n2,
            method="exact_ties" if has_ties else "exact",
            has_ties=has_ties,
        )

    mean = n1 * n2 / 2.0
    tie_term = 0.0
    if n_total > 1:
        tie_term = sum(t * t * t - t for t in tie_counts) / (n_total * (n_total - 1))
    var = (n1 * n2 / 12.0) * (n_total + 1 - tie_term)
    if var <= 0.0:
        return MannWhitneyResult(
            u_stat=u_min,
            u_baseline=u_base,
            u_candidate=u_cand,
            p_value=1.0,
            n_baseline=n1,
            n_candidate=n2,
            method="degenerate_constant",
            has_ties=has_ties,
        )

    diff = abs(u_cand - mean)
    if continuity_correction:
        diff = max(0.0, diff - 0.5)
    z_score = diff / math.sqrt(var)
    p_value = min(1.0, max(0.0, math.erfc(z_score / math.sqrt(2.0))))
    return MannWhitneyResult(
        u_stat=u_min,
        u_baseline=u_base,
        u_candidate=u_cand,
        p_value=p_value,
        n_baseline=n1,
        n_candidate=n2,
        method="asymptotic_ties" if has_ties else "asymptotic",
        has_ties=has_ties,
    )


@dataclass(frozen=True, slots=True)
class UnpairedBootstrapCI:
    """Deterministic unpaired bootstrap confidence interval."""

    statistic: BootstrapStatistic
    estimate: float
    ci_low: float
    ci_high: float
    ci_level: float
    n_baseline: int
    n_candidate: int
    n_resamples: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "n_baseline": self.n_baseline,
            "n_candidate": self.n_candidate,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
        }


def unpaired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 0,
    statistic: BootstrapStatistic = "median_diff",
) -> UnpairedBootstrapCI:
    """Compute a seeded unpaired bootstrap percentile confidence interval.

    Sign convention matches ``paired_bootstrap_ci``:
      - ``median_diff`` / ``mean_diff``: ``candidate - baseline``
      - ``median_ratio``: ``candidate / baseline`` (requires positive baseline median)

    Complexity note: ``median_diff`` and ``median_ratio`` sort resamples in
    ``O(n_resamples * (n1 log n1 + n2 log n2))`` pure Python. Lower ``n_resamples``
    explicitly if feeding very large ``n`` (e.g., > 5,000 rounds).
    """
    base = _validate_series(baseline, "baseline")
    cand = _validate_series(candidate, "candidate")
    if isinstance(n_resamples, bool) or n_resamples < 100:
        raise ValueError("n_resamples must be an integer >= 100")
    if isinstance(ci_level, bool) or not math.isfinite(ci_level) or not (0.0 < ci_level < 1.0):
        raise ValueError("ci_level must be strictly between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    n1 = len(base)
    n2 = len(cand)
    if statistic == "median_diff":
        estimate = _quantile_sorted(sorted(cand), 0.5) - _quantile_sorted(sorted(base), 0.5)
    elif statistic == "mean_diff":
        estimate = (math.fsum(cand) / n2) - (math.fsum(base) / n1)
    elif statistic == "median_ratio":
        base_med = _quantile_sorted(sorted(base), 0.5)
        if base_med <= 0.0:
            raise ValueError("median_ratio requires strictly positive baseline median")
        estimate = _quantile_sorted(sorted(cand), 0.5) / base_med
    else:
        raise ValueError(f"Unsupported bootstrap statistic: {statistic!r}")

    rng = random.Random(seed)
    randrange = rng.randrange
    samples: list[float] = []
    if statistic == "mean_diff":
        for _ in range(n_resamples):
            mean_b = math.fsum(base[randrange(n1)] for _j in range(n1)) / n1
            mean_c = math.fsum(cand[randrange(n2)] for _j in range(n2)) / n2
            samples.append(mean_c - mean_b)
    elif statistic == "median_diff":
        for _ in range(n_resamples):
            sb = sorted(base[randrange(n1)] for _j in range(n1))
            sc = sorted(cand[randrange(n2)] for _j in range(n2))
            samples.append(_quantile_sorted(sc, 0.5) - _quantile_sorted(sb, 0.5))
    else:
        for _ in range(n_resamples):
            sb = sorted(base[randrange(n1)] for _j in range(n1))
            sc = sorted(cand[randrange(n2)] for _j in range(n2))
            mb = _quantile_sorted(sb, 0.5)
            if mb <= 0.0:
                raise ValueError("median_ratio encountered non-positive resampled baseline median")
            samples.append(_quantile_sorted(sc, 0.5) / mb)

    samples.sort()
    alpha = 1.0 - ci_level
    return UnpairedBootstrapCI(
        statistic=statistic,
        estimate=estimate,
        ci_low=_quantile_sorted(samples, alpha / 2.0),
        ci_high=_quantile_sorted(samples, 1.0 - alpha / 2.0),
        ci_level=ci_level,
        n_baseline=n1,
        n_candidate=n2,
        n_resamples=n_resamples,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Receipt series comparison & Markdown reporting
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReplayMetricResult:
    """Comparison result for one (workload, metric) entry across baseline and candidate."""

    workload: str
    metric: str
    mode: Literal["paired", "unpaired"]
    test_name: TestMethod
    test_method_detail: str
    higher_is_better: bool
    baseline: SummaryStats
    candidate: SummaryStats
    estimate: float
    ci_low: float
    ci_high: float
    ci_level: float
    improvement_median: float
    improvement_rel: float | None
    p_value: float
    p_holm: float
    region: OperatingRegion
    threshold: PracticalThreshold
    variant: str | None = None
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload,
            "variant": self.variant,
            "metric": self.metric,
            "mode": self.mode,
            "test_name": self.test_name,
            "test_method_detail": self.test_method_detail,
            "higher_is_better": self.higher_is_better,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "estimate": self.estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "improvement_median": self.improvement_median,
            "improvement_rel": self.improvement_rel,
            "p_value": self.p_value,
            "p_holm": self.p_holm,
            "region": self.region.value,
            "threshold": self.threshold.to_dict(),
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class ReplayReport:
    """Full Replay commit comparison report."""

    baseline_run_ids: tuple[str, ...]
    candidate_run_ids: tuple[str, ...]
    baseline_git_shas: tuple[str, ...]
    candidate_git_shas: tuple[str, ...]
    pairing_requested: PairingMode
    practical_pct: float
    alpha: float
    ci_level: float
    n_resamples: int
    seed: int
    results: tuple[ReplayMetricResult, ...]
    overall_region: OperatingRegion
    exit_code: int
    baseline_non_ok_counts: dict[str, int] = field(default_factory=dict)
    candidate_non_ok_counts: dict[str, int] = field(default_factory=dict)
    unmatched_baseline: tuple[str, ...] = ()
    unmatched_candidate: tuple[str, ...] = ()

    @property
    def has_regression(self) -> bool:
        return self.overall_region is OperatingRegion.REGRESSION_CONFIRMED

    @property
    def bisect_exit_code(self) -> int:
        """Non-conflating exit code for bisect (0=win, 2=regression, 4=inconclusive)."""
        if self.overall_region is OperatingRegion.REGRESSION_CONFIRMED:
            return EXIT_REGRESSION
        if self.overall_region is OperatingRegion.INCONCLUSIVE:
            return EXIT_INCONCLUSIVE
        return EXIT_OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_run_ids": list(self.baseline_run_ids),
            "candidate_run_ids": list(self.candidate_run_ids),
            "baseline_git_shas": list(self.baseline_git_shas),
            "candidate_git_shas": list(self.candidate_git_shas),
            "pairing_requested": self.pairing_requested,
            "practical_pct": self.practical_pct,
            "alpha": self.alpha,
            "ci_level": self.ci_level,
            "n_resamples": self.n_resamples,
            "seed": self.seed,
            "overall_region": self.overall_region.value,
            "has_regression": self.has_regression,
            "exit_code": self.exit_code,
            "bisect_exit_code": self.bisect_exit_code,
            "baseline_non_ok_counts": dict(self.baseline_non_ok_counts),
            "candidate_non_ok_counts": dict(self.candidate_non_ok_counts),
            "unmatched_baseline": list(self.unmatched_baseline),
            "unmatched_candidate": list(self.unmatched_candidate),
            "results": [r.to_dict() for r in self.results],
        }


def load_receipt_series(
    path: Path | str,
    *,
    allow_throttled_ok: bool = False,
) -> list[ReceiptEnvelope]:
    """Load either a single receipt JSON object or a JSON array of receipts strictly."""
    data = load_json_strict(path)
    if isinstance(data, Mapping):
        return [ReceiptEnvelope.from_dict(data, allow_throttled_ok=allow_throttled_ok)]
    if isinstance(data, list) and data:
        return [
            ReceiptEnvelope.from_dict(item, allow_throttled_ok=allow_throttled_ok) for item in data
        ]
    raise ReceiptValidationError(
        f"{path}: expected a receipt JSON object or non-empty JSON array of receipts"
    )


def _extract_observations(
    envelopes: Sequence[ReceiptEnvelope],
    *,
    side_label: str,
    variant_filter: str | None,
    group_by_variant: bool,
) -> tuple[
    dict[tuple[str, str | None, str], list[tuple[int | None, float]]],
    dict[str, int],
]:
    obs: dict[tuple[str, str | None, str], list[tuple[int | None, float]]] = defaultdict(list)
    non_ok_counts: dict[str, int] = defaultdict(int)
    seen_ok_variants: set[str] = set()
    for env in envelopes:
        for trial in env.trials:
            if variant_filter is not None and trial.variant != variant_filter:
                continue
            if trial.status is not TrialStatus.OK:
                key = (
                    trial.skipped_reason.value
                    if trial.skipped_reason is not None
                    else trial.status.value
                )
                non_ok_counts[key] += 1
                continue
            seen_ok_variants.add(trial.variant)
            variant_key = trial.variant if group_by_variant else None
            for metric_name, val in trial.metrics.items():
                obs[(trial.workload, variant_key, metric_name)].append((trial.seed, float(val)))

    if not group_by_variant and len(seen_ok_variants) > 1:
        variants_txt = ", ".join(sorted(seen_ok_variants))
        raise ValueError(
            f"{side_label} receipt series contains multiple OK variants ({variants_txt}); "
            "pass --variant <name> or --group-by-variant to avoid silently pooling variants"
        )
    return obs, dict(sorted(non_ok_counts.items()))


def _pair_values(
    base_obs: list[tuple[int | None, float]],
    cand_obs: list[tuple[int | None, float]],
    pairing: PairingMode,
) -> tuple[Literal["paired", "unpaired"], list[float], list[float]]:
    base_seeds = [s for s, _ in base_obs]
    cand_seeds = [s for s, _ in cand_obs]
    base_vals = [v for _, v in base_obs]
    cand_vals = [v for _, v in cand_obs]

    any_seed = any(s is not None for s in base_seeds) or any(s is not None for s in cand_seeds)
    seeds_unique_complete = (
        all(s is not None for s in base_seeds)
        and all(s is not None for s in cand_seeds)
        and len(set(base_seeds)) == len(base_seeds)
        and len(set(cand_seeds)) == len(cand_seeds)
    )
    seeds_match = seeds_unique_complete and set(base_seeds) == set(cand_seeds)

    if pairing == "unpaired":
        return "unpaired", base_vals, cand_vals

    if pairing == "paired":
        if any_seed and not seeds_match:
            raise ValueError(
                "Paired mode refused mismatched, incomplete, or duplicate seeds between "
                f"baseline ({base_seeds}) and candidate ({cand_seeds})"
            )
        if seeds_match:
            b_map = {int(s): v for s, v in base_obs if s is not None}
            c_map = {int(s): v for s, v in cand_obs if s is not None}
            ordered = sorted(b_map.keys())
            return "paired", [b_map[k] for k in ordered], [c_map[k] for k in ordered]
        if len(base_vals) != len(cand_vals):
            raise ValueError(
                f"Paired mode requires matching counts (got {len(base_vals)} vs {len(cand_vals)})"
            )
        return "paired", base_vals, cand_vals

    # auto mode: pair ONLY on explicit matching unique non-None seeds; never silently by order
    if seeds_match:
        b_map = {int(s): v for s, v in base_obs if s is not None}
        c_map = {int(s): v for s, v in cand_obs if s is not None}
        ordered = sorted(b_map.keys())
        return "paired", [b_map[k] for k in ordered], [c_map[k] for k in ordered]
    return "unpaired", base_vals, cand_vals


def _overall_region_and_exit(regions: Sequence[OperatingRegion]) -> tuple[OperatingRegion, int]:
    if any(r is OperatingRegion.REGRESSION_CONFIRMED for r in regions):
        return OperatingRegion.REGRESSION_CONFIRMED, EXIT_REGRESSION
    if any(r is OperatingRegion.WIN_STAT_AND_PRACTICAL for r in regions):
        return OperatingRegion.WIN_STAT_AND_PRACTICAL, EXIT_OK
    if any(r is OperatingRegion.WIN_STAT_MARGINAL for r in regions):
        return OperatingRegion.WIN_STAT_MARGINAL, EXIT_OK
    return OperatingRegion.INCONCLUSIVE, EXIT_OK


def _format_key(key: tuple[str, str | None, str]) -> str:
    workload, variant_key, metric_name = key
    if variant_key is None:
        return f"{workload}:{metric_name}"
    return f"{workload}::{variant_key}:{metric_name}"


def compare_receipts(
    baseline: ReceiptEnvelope | Sequence[ReceiptEnvelope],
    candidate: ReceiptEnvelope | Sequence[ReceiptEnvelope],
    *,
    practical_pct: float = 3.0,
    alpha: float = 0.05,
    ci_level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    pairing: PairingMode = "auto",
    variant: str | None = None,
    group_by_variant: bool = False,
    default_higher_is_better: bool | None = None,
    metric_directions: Mapping[str, bool] | None = None,
    min_abs_effect: float = 0.0,
    ci_excludes_zero: bool = True,
) -> ReplayReport:
    """Compare baseline and candidate receipt series with Holm-Bonferroni correction.

    Enforces ``practical_pct`` symmetrically on both wins and regressions (a
    statistically significant harm smaller than ``practical_pct`` classifies as
    ``INCONCLUSIVE`` with an explicit note rather than false-alarming exit ``2``).
    """
    if pairing not in {"auto", "paired", "unpaired"}:
        raise ValueError(f"Unsupported pairing mode: {pairing!r}")
    pct = _require_finite(practical_pct, "practical_pct")
    if pct < 0.0:
        raise ValueError("practical_pct must be >= 0")

    base_envs = [baseline] if isinstance(baseline, ReceiptEnvelope) else list(baseline)
    cand_envs = [candidate] if isinstance(candidate, ReceiptEnvelope) else list(candidate)
    if not base_envs or not cand_envs:
        raise ValueError("baseline and candidate receipt series must be non-empty")

    base_obs, base_non_ok = _extract_observations(
        base_envs,
        side_label="baseline",
        variant_filter=variant,
        group_by_variant=group_by_variant,
    )
    cand_obs, cand_non_ok = _extract_observations(
        cand_envs,
        side_label="candidate",
        variant_filter=variant,
        group_by_variant=group_by_variant,
    )
    common_keys = sorted(set(base_obs.keys()) & set(cand_obs.keys()))
    if not common_keys:
        raise ValueError("No common (workload, metric) observations found between receipts")

    unmatched_base = tuple(
        _format_key(k) for k in sorted(set(base_obs.keys()) - set(cand_obs.keys()))
    )
    unmatched_cand = tuple(
        _format_key(k) for k in sorted(set(cand_obs.keys()) - set(base_obs.keys()))
    )

    dir_map = dict(metric_directions) if metric_directions else {}
    min_rel = pct / 100.0

    pending: list[
        tuple[
            str,
            str | None,
            str,
            Literal["paired", "unpaired"],
            TestMethod,
            str,
            SummaryStats,
            SummaryStats,
            float,
            float,
            float,
            float,
            float | None,
            float,
            PracticalThreshold,
        ]
    ] = []

    for idx, (workload, variant_key, metric_name) in enumerate(common_keys):
        full_key = _format_key((workload, variant_key, metric_name))
        wl_metric_key = f"{workload}:{metric_name}"
        if full_key in dir_map:
            hib = dir_map[full_key]
        elif wl_metric_key in dir_map:
            hib = dir_map[wl_metric_key]
        elif metric_name in dir_map:
            hib = dir_map[metric_name]
        elif default_higher_is_better is not None:
            hib = default_higher_is_better
        else:
            inferred = infer_higher_is_better(metric_name)
            if inferred is None:
                raise ValueError(
                    f"Unknown optimization direction for metric {metric_name!r} "
                    f"(workload {workload!r}); pass --metric-direction {metric_name}=higher|lower "
                    "or --higher-is-better/--lower-is-better"
                )
            hib = inferred

        thresh = PracticalThreshold(
            min_abs_effect=min_abs_effect,
            min_rel_effect=min_rel,
            alpha=alpha,
            higher_is_better=hib,
            ci_excludes_zero=ci_excludes_zero,
        )
        mode, b_vals, c_vals = _pair_values(
            base_obs[(workload, variant_key, metric_name)],
            cand_obs[(workload, variant_key, metric_name)],
            pairing,
        )
        if mode == "paired":
            pc = compare_paired(
                b_vals,
                c_vals,
                name=full_key,
                threshold=thresh,
                n_resamples=n_resamples,
                ci_level=ci_level,
                seed=seed + idx,
                exact_ties=True,
                enforce_practical_on_regression=True,
            )
            pending.append(
                (
                    workload,
                    variant_key,
                    metric_name,
                    "paired",
                    "wilcoxon_signed_rank",
                    pc.wilcoxon.method,
                    pc.baseline,
                    pc.candidate,
                    pc.bootstrap_ci.estimate,
                    pc.bootstrap_ci.ci_low,
                    pc.bootstrap_ci.ci_high,
                    pc.improvement_median,
                    pc.improvement_rel,
                    pc.wilcoxon.p_value,
                    thresh,
                )
            )
        else:
            b_stats = describe(b_vals)
            c_stats = describe(c_vals)
            boot = unpaired_bootstrap_ci(
                b_vals,
                c_vals,
                n_resamples=n_resamples,
                ci_level=ci_level,
                seed=seed + idx,
                statistic="median_diff",
            )
            mw = mann_whitney_u(b_vals, c_vals)
            direction = 1.0 if hib else -1.0
            imp_med = direction * boot.estimate
            imp_rel = None if b_stats.median == 0.0 else imp_med / abs(b_stats.median)
            pending.append(
                (
                    workload,
                    variant_key,
                    metric_name,
                    "unpaired",
                    "mann_whitney_u",
                    mw.method,
                    b_stats,
                    c_stats,
                    boot.estimate,
                    boot.ci_low,
                    boot.ci_high,
                    imp_med,
                    imp_rel,
                    mw.p_value,
                    thresh,
                )
            )

    p_adjusted = holm_bonferroni([entry[13] for entry in pending])
    results: list[ReplayMetricResult] = []
    for entry, p_holm in zip(pending, p_adjusted, strict=True):
        (
            workload,
            variant_key,
            metric_name,
            mode,
            test_name,
            test_detail,
            b_stats,
            c_stats,
            estimate,
            ci_lo,
            ci_hi,
            imp_med,
            imp_rel,
            p_raw,
            thresh,
        ) = entry
        region = classify_operating_region(
            median_diff=estimate,
            ci_low=ci_lo,
            ci_high=ci_hi,
            baseline_median=b_stats.median,
            p_value=p_raw,
            threshold=thresh,
            p_holm=p_holm,
            enforce_practical_on_regression=True,
        )
        raw_unbounded_region = classify_operating_region(
            median_diff=estimate,
            ci_low=ci_lo,
            ci_high=ci_hi,
            baseline_median=b_stats.median,
            p_value=p_raw,
            threshold=thresh,
            p_holm=p_holm,
            enforce_practical_on_regression=False,
        )
        note: str | None = None
        if (
            region is OperatingRegion.INCONCLUSIVE
            and raw_unbounded_region is OperatingRegion.REGRESSION_CONFIRMED
        ):
            note = "stat_sig_negative_below_practical_threshold"
        results.append(
            ReplayMetricResult(
                workload=workload,
                variant=variant_key,
                metric=metric_name,
                mode=mode,
                test_name=test_name,
                test_method_detail=test_detail,
                higher_is_better=thresh.higher_is_better,
                baseline=b_stats,
                candidate=c_stats,
                estimate=estimate,
                ci_low=ci_lo,
                ci_high=ci_hi,
                ci_level=ci_level,
                improvement_median=imp_med,
                improvement_rel=imp_rel,
                p_value=p_raw,
                p_holm=p_holm,
                region=region,
                threshold=thresh,
                note=note,
            )
        )

    overall, exit_code = _overall_region_and_exit([r.region for r in results])
    return ReplayReport(
        baseline_run_ids=tuple(e.run_id for e in base_envs),
        candidate_run_ids=tuple(e.run_id for e in cand_envs),
        baseline_git_shas=tuple(e.git_sha or "UNAVAILABLE" for e in base_envs),
        candidate_git_shas=tuple(e.git_sha or "UNAVAILABLE" for e in cand_envs),
        pairing_requested=pairing,
        practical_pct=pct,
        alpha=alpha,
        ci_level=ci_level,
        n_resamples=n_resamples,
        seed=seed,
        results=tuple(results),
        overall_region=overall,
        exit_code=exit_code,
        baseline_non_ok_counts=base_non_ok,
        candidate_non_ok_counts=cand_non_ok,
        unmatched_baseline=unmatched_base,
        unmatched_candidate=unmatched_cand,
    )


def _escape_md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", r"\|").replace("`", "'")


def render_replay_markdown(report: ReplayReport) -> str:
    """Render a deterministic Markdown diff table for a ReplayReport."""
    ci_pct = round(report.ci_level * 100)
    lines = [
        f"# Replay Comparison — `{report.overall_region.value}`",
        "",
        f"- **Baseline:** `{', '.join(_escape_md_cell(x) for x in report.baseline_run_ids)}` "
        f"(git: `{', '.join(_escape_md_cell(x) for x in report.baseline_git_shas)}`)",
        f"- **Candidate:** `{', '.join(_escape_md_cell(x) for x in report.candidate_run_ids)}` "
        f"(git: `{', '.join(_escape_md_cell(x) for x in report.candidate_git_shas)}`)",
        f"- **Policy:** practical >= `{report.practical_pct:.2f}%` (symmetric win & regression), "
        f"alpha=`{report.alpha}`, CI=`{ci_pct}%`, "
        f"resamples=`{report.n_resamples}`, seed=`{report.seed}`, "
        f"pairing=`{report.pairing_requested}` (Holm-Bonferroni across metrics)",
        f"- **Exit Code:** `{report.exit_code}` "
        f"({EXIT_REGRESSION} = `REGRESSION_CONFIRMED`, {EXIT_OK} = non-regression)",
    ]
    if report.baseline_non_ok_counts or report.candidate_non_ok_counts:
        lines.append(
            f"- **Non-OK Trials Excluded:** baseline={report.baseline_non_ok_counts or {}}, "
            f"candidate={report.candidate_non_ok_counts or {}}"
        )
    lines.extend(
        [
            "",
            "| Workload | Metric | Dir | Mode | Base Med (IQR, n) | Cand Med (IQR, n) "
            f"| Diff [{ci_pct}% CI] | Rel Imp | p_raw | p_holm | Verdict |",
            "| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for item in report.results:
        dir_label = "higher" if item.higher_is_better else "lower"
        mode_label = (
            f"{item.mode} ({'Wilcoxon' if item.test_name == 'wilcoxon_signed_rank' else 'MW-U'})"
        )
        rel_txt = "-" if item.improvement_rel is None else f"{item.improvement_rel:+.2%}"
        wl_label = f"{item.workload}::{item.variant}" if item.variant is not None else item.workload
        verdict_txt = f"`{item.region.value}`"
        if item.note:
            verdict_txt += f" ({_escape_md_cell(item.note)})"
        lines.append(
            f"| `{_escape_md_cell(wl_label)}` | `{_escape_md_cell(item.metric)}` | "
            f"{dir_label} | {mode_label} | "
            f"{item.baseline.median:.4g} ({item.baseline.iqr:.4g}, n={item.baseline.n}) | "
            f"{item.candidate.median:.4g} ({item.candidate.iqr:.4g}, n={item.candidate.n}) | "
            f"{item.estimate:+.4g} [{item.ci_low:+.4g}, {item.ci_high:+.4g}] | "
            f"{rel_txt} | {item.p_value:.4g} | {item.p_holm:.4g} | {verdict_txt} |"
        )
    if report.unmatched_baseline or report.unmatched_candidate:
        lines.append("")
        lines.append("## Unmatched Metrics")
        if report.unmatched_baseline:
            base_txt = ", ".join(f"`{_escape_md_cell(m)}`" for m in report.unmatched_baseline)
            lines.append(f"- Baseline only: {base_txt}")
        if report.unmatched_candidate:
            cand_txt = ", ".join(f"`{_escape_md_cell(m)}`" for m in report.unmatched_candidate)
            lines.append(f"- Candidate only: {cand_txt}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Safe dry-run git-commit bisect planner & runner skeleton
# ---------------------------------------------------------------------------


def _default_subprocess_runner(
    cmd: Sequence[str],
    cwd: Path | None,
    *,
    timeout_s: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    clean_env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_SCRUB_KEYS}
    return subprocess.run(
        list(cmd),
        cwd=None if cwd is None else str(cwd),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout_s,
    )


def _validate_git_ref(ref: str, name: str) -> str:
    cleaned = ref.strip()
    if not cleaned:
        raise ValueError(f"{name} must be a non-empty git ref")
    if cleaned.startswith("-"):
        raise ValueError(f"{name} cannot start with '-' (option injection refused): {cleaned!r}")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"{name} contains forbidden whitespace or control chars: {cleaned!r}")
    if ".." in cleaned or "@{" in cleaned or "\\" in cleaned:
        raise ValueError(f"{name} contains forbidden ref sequence: {cleaned!r}")
    if cleaned.startswith("/") or cleaned.endswith("/"):
        raise ValueError(f"{name} cannot start or end with '/': {cleaned!r}")
    return cleaned


def _validate_commit_token(token: str, name: str) -> str:
    cleaned = token.strip()
    if not _SAFE_COMMIT_TOKEN_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"{name} must be a safe commit SHA/token without path chars: {token!r}")
    return cleaned


def _validate_worktree_isolation(repo_path: Path, worktree_root: Path) -> None:
    repo_res = repo_path.resolve()
    wt_res = worktree_root.resolve()
    if wt_res == repo_res or repo_res in wt_res.parents:
        raise ValueError(
            f"worktree_root ({wt_res}) must be isolated outside repo_path ({repo_res})"
        )


def _safe_worktree_path(worktree_root: Path, commit_token: str) -> Path:
    safe_token = _validate_commit_token(commit_token, "commit")
    wt_root_res = worktree_root.resolve()
    candidate = (wt_root_res / f"bisect-{safe_token[:12]}").resolve()
    if not candidate.is_relative_to(wt_root_res):
        raise ValueError(f"Resolved worktree path {candidate} escaped worktree_root {wt_root_res}")
    return candidate


@dataclass(frozen=True, slots=True)
class BisectPlanConfig:
    """Configuration for safe isolated-worktree git-commit bisect planning."""

    repo_path: Path
    good_ref: str
    bad_ref: str
    bench_command: tuple[str, ...]
    worktree_root: Path
    baseline_receipt: Path | None = None
    practical_pct: float = 3.0
    thermal_gate: ThermalGateConfig | None = None
    max_steps: int = 16
    dry_run: bool = True
    probe_good_endpoint: bool = True

    def __post_init__(self) -> None:
        cleaned_good = _validate_git_ref(self.good_ref, "good_ref")
        cleaned_bad = _validate_git_ref(self.bad_ref, "bad_ref")
        object.__setattr__(self, "good_ref", cleaned_good)
        object.__setattr__(self, "bad_ref", cleaned_bad)
        resolved_repo = Path(self.repo_path).resolve()
        resolved_wt = Path(self.worktree_root).resolve()
        object.__setattr__(self, "repo_path", resolved_repo)
        object.__setattr__(self, "worktree_root", resolved_wt)
        if self.baseline_receipt is not None:
            object.__setattr__(self, "baseline_receipt", Path(self.baseline_receipt).resolve())
        if not self.bench_command or not all(
            isinstance(tok, str) and tok for tok in self.bench_command
        ):
            raise ValueError("bench_command must be a non-empty sequence of non-empty argv strings")
        if isinstance(self.max_steps, bool) or self.max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        if _require_finite(self.practical_pct, "practical_pct") < 0.0:
            raise ValueError("practical_pct must be >= 0")
        _validate_worktree_isolation(resolved_repo, resolved_wt)


@dataclass(frozen=True, slots=True)
class BisectPlanStep:
    """One planned bisect probe specification."""

    step_index: int
    commit: str
    worktree_path: str
    worktree_add_cmd: tuple[str, ...]
    bench_cmd: tuple[str, ...]
    compare_cmd: tuple[str, ...] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "commit": self.commit,
            "worktree_path": self.worktree_path,
            "worktree_add_cmd": list(self.worktree_add_cmd),
            "bench_cmd": list(self.bench_cmd),
            "compare_cmd": None if self.compare_cmd is None else list(self.compare_cmd),
        }


@dataclass(frozen=True, slots=True)
class BisectPlan:
    """Deterministic dry-run bisect plan over a linear first-parent commit range."""

    repo_path: str
    good_ref: str
    bad_ref: str
    commits: tuple[str, ...]
    estimated_steps: int
    first_midpoint_commit: str | None
    planned_steps: tuple[BisectPlanStep, ...]
    thermal_gate: ThermalGateConfig | None
    dry_run: bool
    cleanup_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_path": self.repo_path,
            "good_ref": self.good_ref,
            "bad_ref": self.bad_ref,
            "commits": list(self.commits),
            "estimated_steps": self.estimated_steps,
            "first_midpoint_commit": self.first_midpoint_commit,
            "planned_steps": [s.to_dict() for s in self.planned_steps],
            "thermal_gate": None if self.thermal_gate is None else self.thermal_gate.to_dict(),
            "dry_run": self.dry_run,
            "cleanup_note": self.cleanup_note,
        }


def plan_bisect(
    config: BisectPlanConfig,
    *,
    commits: Sequence[str] | None = None,
    runner: SubprocessRunner | None = None,
) -> BisectPlan:
    """Build a safe dry-run bisect plan using read-only first-parent ancestry checks."""
    if commits is None:
        exec_fn = _default_subprocess_runner if runner is None else runner
        anc_cmd = (
            "git",
            "-C",
            str(config.repo_path),
            "merge-base",
            "--is-ancestor",
            "--",
            config.good_ref,
            config.bad_ref,
        )
        anc_proc = exec_fn(anc_cmd, None)
        if anc_proc.returncode != 0:
            raise RuntimeError(
                f"good_ref {config.good_ref!r} is not an ancestor of bad_ref {config.bad_ref!r} "
                f"(rc={anc_proc.returncode}): {anc_proc.stderr.strip()}"
            )
        rev_cmd = (
            "git",
            "-C",
            str(config.repo_path),
            "rev-list",
            "--first-parent",
            "--ancestry-path",
            "--reverse",
            f"{config.good_ref}..{config.bad_ref}",
            "--",
        )
        proc = exec_fn(rev_cmd, None)
        if proc.returncode != 0:
            raise RuntimeError(f"git rev-list failed (rc={proc.returncode}): {proc.stderr.strip()}")
        commit_list = tuple(
            _validate_commit_token(line.strip(), "commit")
            for line in proc.stdout.splitlines()
            if line.strip()
        )
    else:
        commit_list = tuple(
            _validate_commit_token(c, f"commits[{i}]") for i, c in enumerate(commits)
        )

    n = len(commit_list)
    overhead = 2 if config.probe_good_endpoint else 1
    est_steps = 0 if n == 0 else math.ceil(math.log2(n)) + overhead
    first_mid = commit_list[(n - 1) // 2] if n >= 1 else None

    planned: list[BisectPlanStep] = []
    lo, hi = 0, n - 1
    step_idx = 0
    while lo < hi and step_idx < config.max_steps:
        mid = (lo + hi) // 2
        sha = commit_list[mid]
        wt_path = _safe_worktree_path(config.worktree_root, sha)
        add_cmd = (
            "git",
            "-C",
            str(config.repo_path),
            "worktree",
            "add",
            "--detach",
            str(wt_path),
            sha,
        )
        compare_cmd: tuple[str, ...] | None = None
        if config.baseline_receipt is not None:
            compare_cmd = (
                "boylenet-bench",
                "replay",
                "compare",
                "--baseline",
                str(config.baseline_receipt),
                "--candidate",
                str(wt_path / "candidate_receipt.json"),
                "--practical-pct",
                f"{config.practical_pct:.4g}",
                "--bisect-exit-codes",
            )
        planned.append(
            BisectPlanStep(
                step_index=step_idx,
                commit=sha,
                worktree_path=str(wt_path),
                worktree_add_cmd=add_cmd,
                bench_cmd=config.bench_command,
                compare_cmd=compare_cmd,
            )
        )
        hi = mid
        step_idx += 1

    return BisectPlan(
        repo_path=str(config.repo_path),
        good_ref=config.good_ref,
        bad_ref=config.bad_ref,
        commits=commit_list,
        estimated_steps=est_steps,
        first_midpoint_commit=first_mid,
        planned_steps=tuple(planned),
        thermal_gate=config.thermal_gate,
        dry_run=config.dry_run,
        cleanup_note=(
            "Read-only plan: no worktree created or removed. "
            "After inspection, delegate cleanup to the worktree reaper."
        ),
    )


@dataclass(frozen=True, slots=True)
class BisectProbeOutcome:
    """Recorded result for one executed bisect commit probe."""

    step_index: int
    commit: str
    worktree_path: str
    exit_code: int
    verdict: Literal["good", "bad", "inconclusive", "skip_or_abort"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "commit": self.commit,
            "worktree_path": self.worktree_path,
            "exit_code": self.exit_code,
            "verdict": self.verdict,
        }


@dataclass(frozen=True, slots=True)
class BisectRunResult:
    """Result of executing (or dry-running) a bisect search over a BisectPlan."""

    status: Literal["dry_run", "found", "no_regression", "aborted", "exhausted"]
    culprit_commit: str | None
    probes: tuple[BisectProbeOutcome, ...]
    plan: BisectPlan

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "culprit_commit": self.culprit_commit,
            "probes": [p.to_dict() for p in self.probes],
            "plan": self.plan.to_dict(),
        }


def run_bisect(
    config: BisectPlanConfig,
    *,
    evaluate_commit: Callable[[str, Path], int],
    commits: Sequence[str] | None = None,
    runner: SubprocessRunner | None = None,
) -> BisectRunResult:
    """Execute isolated-worktree binary search with endpoint verification.

    ``evaluate_commit(commit_sha, worktree_path)`` must return:
      - ``0`` (``EXIT_OK``) for confirmed non-regression (good)
      - ``2`` (``EXIT_REGRESSION``) for ``REGRESSION_CONFIRMED`` (bad)
      - ``4`` (``EXIT_INCONCLUSIVE``) for inconclusive (never treated as good!)
      - any other code to abort honestly (e.g., thermal rejection or harness failure)
    """
    exec_fn = _default_subprocess_runner if runner is None else runner
    plan = plan_bisect(config, commits=commits, runner=exec_fn)
    if config.dry_run:
        return BisectRunResult(status="dry_run", culprit_commit=None, probes=(), plan=plan)
    if not plan.commits:
        return BisectRunResult(status="exhausted", culprit_commit=None, probes=(), plan=plan)

    probes: list[BisectProbeOutcome] = []
    step_idx = 0
    bad_confirmed: set[str] = set()

    def _probe(
        sha: str,
        *,
        dir_slug: str | None = None,
    ) -> Literal["good", "bad", "inconclusive", "skip_or_abort"]:
        nonlocal step_idx
        if dir_slug is None:
            wt_path = _safe_worktree_path(config.worktree_root, sha)
        else:
            safe_slug = _validate_commit_token(dir_slug, "dir_slug")
            wt_root_res = config.worktree_root.resolve()
            wt_path = (wt_root_res / f"bisect-{safe_slug}").resolve()
            if not wt_path.is_relative_to(wt_root_res):
                raise ValueError(
                    f"Resolved worktree path {wt_path} escaped worktree_root {wt_root_res}"
                )
        add_cmd = (
            "git",
            "-C",
            str(config.repo_path),
            "worktree",
            "add",
            "--detach",
            str(wt_path),
            sha,
        )
        proc = exec_fn(add_cmd, None)
        if proc.returncode != 0:
            probes.append(
                BisectProbeOutcome(
                    step_index=step_idx,
                    commit=sha,
                    worktree_path=str(wt_path),
                    exit_code=proc.returncode,
                    verdict="skip_or_abort",
                )
            )
            step_idx += 1
            return "skip_or_abort"

        rc = evaluate_commit(sha, wt_path)
        if rc == EXIT_REGRESSION:
            verdict: Literal["good", "bad", "inconclusive", "skip_or_abort"] = "bad"
            bad_confirmed.add(sha)
        elif rc == EXIT_OK:
            verdict = "good"
        elif rc == EXIT_INCONCLUSIVE:
            verdict = "inconclusive"
        else:
            verdict = "skip_or_abort"

        probes.append(
            BisectProbeOutcome(
                step_index=step_idx,
                commit=sha,
                worktree_path=str(wt_path),
                exit_code=rc,
                verdict=verdict,
            )
        )
        step_idx += 1
        return verdict

    # Endpoint validation: confirm bad endpoint actually regresses first.
    bad_sha = plan.commits[-1]
    bad_verdict = _probe(bad_sha)
    if bad_verdict == "good":
        return BisectRunResult(
            status="no_regression", culprit_commit=None, probes=tuple(probes), plan=plan
        )
    if bad_verdict != "bad":
        return BisectRunResult(
            status="aborted", culprit_commit=None, probes=tuple(probes), plan=plan
        )

    if config.probe_good_endpoint:
        good_verdict = _probe(config.good_ref, dir_slug="good-endpoint")
        if good_verdict != "good":
            return BisectRunResult(
                status="aborted", culprit_commit=None, probes=tuple(probes), plan=plan
            )

    if len(plan.commits) == 1:
        return BisectRunResult(
            status="found", culprit_commit=bad_sha, probes=tuple(probes), plan=plan
        )

    lo, hi = 0, len(plan.commits) - 1
    while lo < hi and step_idx < config.max_steps:
        mid = (lo + hi) // 2
        sha = plan.commits[mid]
        verdict = _probe(sha)
        if verdict == "bad":
            hi = mid
        elif verdict == "good":
            lo = mid + 1
        else:
            return BisectRunResult(
                status="aborted", culprit_commit=None, probes=tuple(probes), plan=plan
            )

    if lo == hi and plan.commits[lo] in bad_confirmed:
        return BisectRunResult(
            status="found", culprit_commit=plan.commits[lo], probes=tuple(probes), plan=plan
        )
    return BisectRunResult(status="exhausted", culprit_commit=None, probes=tuple(probes), plan=plan)


def save_replay_outputs(
    report: ReplayReport,
    *,
    json_out: Path | str | None = None,
    md_out: Path | str | None = None,
) -> None:
    """Persist ReplayReport as strict RFC 8259 JSON and/or Markdown diff table."""
    if json_out is not None:
        dump_json_strict(report.to_dict(), json_out)
    if md_out is not None:
        target = Path(md_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_replay_markdown(report), encoding="utf-8", newline="\n")
