"""Pure-stdlib statistical evaluation and byte-iso regression gate for LLM experiments."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist, StatisticsError
from typing import Any, Final, Literal

from boylenet_bench.receipts import load_json_strict

VerdictDirection = Literal["A_BETTER", "B_BETTER", "TIE"]
ByteIsoVerdict = Literal["A_BETTER", "B_BETTER", "TIE", "MIXED_TRADEOFF", "NOT_BYTE_ISO"]

_ALLOWED_SPEC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "arm_a",
        "arm_b",
        "byte_tolerance",
        "confidence",
        "lower_is_better",
        "n_resamples",
        "seed",
    }
)
_ALLOWED_ARM_KEYS: Final[frozenset[str]] = frozenset(
    {"name", "bytes_per_entry", "losses", "retrieval_passes"}
)
_NORMAL: Final[NormalDist] = NormalDist()
_LOG_TWO: Final[float] = math.log(2.0)


def _require_strict_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{name} must be a finite real number (not bool), got {type(value).__name__}"
        )
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got overflow value") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _validate_unit_interval(value: Any, name: str) -> float:
    fval = _require_finite_float(value, name)
    if not (0.0 < fval < 1.0):
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return fval


def _validate_finite_series(values: Sequence[float], name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of finite real numbers")
    if not values:
        raise ValueError(f"{name} must be non-empty")
    return tuple(_require_finite_float(val, f"{name}[{idx}]") for idx, val in enumerate(values))


def _validate_binary_series(values: Sequence[bool], name: str) -> tuple[bool, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of booleans")
    if not values:
        raise ValueError(f"{name} must be non-empty")
    out: list[bool] = []
    for idx, val in enumerate(values):
        if not isinstance(val, bool):
            raise ValueError(f"{name}[{idx}] must be a bool, got {type(val).__name__}")
        out.append(val)
    return tuple(out)


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (Hyndman & Fan Type 7) on pre-sorted finite values."""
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


def _clamp_unit(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} produced non-finite value: {value!r}")
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


@dataclass(frozen=True, slots=True)
class WilsonInterval:
    """Wilson score confidence interval for a binomial proportion."""

    successes: int
    trials: int
    proportion: float
    ci_low: float
    ci_high: float
    confidence: float
    z_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "successes": self.successes,
            "trials": self.trials,
            "proportion": self.proportion,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "confidence": self.confidence,
            "z_score": self.z_score,
        }


def wilson_ci(successes: int, trials: int, *, confidence: float = 0.95) -> WilsonInterval:
    """Compute the Wilson score confidence interval for ``successes / trials``.

    Uses ``statistics.NormalDist().inv_cdf`` for the exact two-sided normal quantile
    and explicitly handles the boundary cases ``successes == 0`` and
    ``successes == trials``.
    """
    k = _require_strict_int(successes, "successes")
    n = _require_strict_int(trials, "trials")
    conf = _validate_unit_interval(confidence, "confidence")
    if n <= 0:
        raise ValueError(f"trials must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"successes must satisfy 0 <= successes <= trials ({n}), got {k}")

    tail_prob = 1.0 - (1.0 - conf) / 2.0
    try:
        z = _NORMAL.inv_cdf(tail_prob)
    except (StatisticsError, ValueError) as exc:
        raise ValueError(
            f"confidence level {conf!r} is too extreme for float64 normal quantile"
        ) from exc
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError(f"confidence level {conf!r} produced invalid z-score {z!r}")

    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    radicand = (p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n
    half_width = (z / denom) * math.sqrt(max(0.0, radicand))

    ci_low = 0.0 if k == 0 else _clamp_unit(center - half_width, "ci_low")
    ci_high = 1.0 if k == n else _clamp_unit(center + half_width, "ci_high")
    if ci_low > p_hat:
        ci_low = p_hat
    if ci_high < p_hat:
        ci_high = p_hat

    return WilsonInterval(
        successes=k,
        trials=n,
        proportion=p_hat,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=conf,
        z_score=z,
    )


@dataclass(frozen=True, slots=True)
class McNemarResult:
    """Result of an exact two-sided McNemar test on discordant pair counts."""

    b: int
    c: int
    n_discordant: int
    p_value: float
    odds_ratio: float | None
    odds_ratio_finite: bool
    direction: VerdictDirection
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "b": self.b,
            "c": self.c,
            "n_discordant": self.n_discordant,
            "p_value": self.p_value,
            "odds_ratio": self.odds_ratio,
            "odds_ratio_finite": self.odds_ratio_finite,
            "direction": self.direction,
            "alpha": self.alpha,
        }


def mcnemar_exact(b: int, c: int, *, alpha: float = 0.05) -> McNemarResult:
    """Compute the exact two-sided McNemar test on discordant pair counts ``(b, c)``.

    ``b`` is the number of pairs where arm A passed and arm B failed; ``c`` is the
    number of pairs where arm A failed and arm B passed. Tail probabilities are
    evaluated in log-space with ``math.lgamma`` and log-sum-exp so arbitrarily large
    ``b + c`` values never overflow.
    """
    b_val = _require_strict_int(b, "b")
    c_val = _require_strict_int(c, "c")
    alpha_val = _validate_unit_interval(alpha, "alpha")
    if b_val < 0:
        raise ValueError(f"b must be >= 0, got {b_val}")
    if c_val < 0:
        raise ValueError(f"c must be >= 0, got {c_val}")

    n_disc = b_val + c_val
    if n_disc == 0:
        return McNemarResult(
            b=0,
            c=0,
            n_discordant=0,
            p_value=1.0,
            odds_ratio=None,
            odds_ratio_finite=False,
            direction="TIE",
            alpha=alpha_val,
        )

    if c_val == 0:
        odds_ratio: float | None = None
        odds_ratio_finite = False
    else:
        try:
            ratio = b_val / c_val
        except OverflowError:
            odds_ratio = None
            odds_ratio_finite = False
        else:
            if math.isfinite(ratio):
                odds_ratio = ratio
                odds_ratio_finite = True
            else:
                odds_ratio = None
                odds_ratio_finite = False

    if b_val == c_val:
        p_value = 1.0
    else:
        k = min(b_val, c_val)
        lgamma_n1 = math.lgamma(n_disc + 1)
        log_half_n = -n_disc * _LOG_TWO
        log_terms = [
            lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log_half_n
            for i in range(k + 1)
        ]
        max_log = max(log_terms)
        log_tail = max_log + math.log(math.fsum(math.exp(lt - max_log) for lt in log_terms))
        log_two_sided = _LOG_TWO + log_tail
        if not math.isfinite(log_two_sided):
            raise ValueError("mcnemar_exact encountered non-finite log p-value")
        p_value = 1.0 if log_two_sided >= 0.0 else _clamp_unit(math.exp(log_two_sided), "p_value")

    if p_value < alpha_val:
        direction: VerdictDirection = "A_BETTER" if b_val > c_val else "B_BETTER"
    else:
        direction = "TIE"

    return McNemarResult(
        b=b_val,
        c=c_val,
        n_discordant=n_disc,
        p_value=p_value,
        odds_ratio=odds_ratio,
        odds_ratio_finite=odds_ratio_finite,
        direction=direction,
        alpha=alpha_val,
    )


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    """Deterministic paired bootstrap result on ``delta_i = values_a[i] - values_b[i]``."""

    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    wins_a: int
    wins_b: int
    ties: int
    n_pairs: int
    n_resamples: int
    confidence: float
    seed: int
    lower_is_better: bool
    verdict: VerdictDirection

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_delta": self.mean_delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "p_value": self.p_value,
            "wins_a": self.wins_a,
            "wins_b": self.wins_b,
            "ties": self.ties,
            "n_pairs": self.n_pairs,
            "n_resamples": self.n_resamples,
            "confidence": self.confidence,
            "seed": self.seed,
            "lower_is_better": self.lower_is_better,
            "verdict": self.verdict,
        }


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
    lower_is_better: bool = True,
) -> PairedBootstrapResult:
    """Compute a deterministic seeded paired bootstrap on ``delta_i = values_a[i] - values_b[i]``.

    Returns the mean delta, percentile confidence interval, two-sided empirical
    bootstrap p-value (with ``+1`` finite-sample correction), win/loss/tie counts,
    and a fail-closed verdict requiring both the CI to exclude ``0`` and
    ``p_value < (1 - confidence)``.
    """
    a_vals = _validate_finite_series(values_a, "values_a")
    b_vals = _validate_finite_series(values_b, "values_b")
    if len(a_vals) != len(b_vals):
        raise ValueError(
            f"Paired sequence length mismatch: values_a={len(a_vals)} vs values_b={len(b_vals)}"
        )
    resamples = _require_strict_int(n_resamples, "n_resamples")
    if resamples < 100:
        raise ValueError(f"n_resamples must be >= 100, got {resamples}")
    conf = _validate_unit_interval(confidence, "confidence")
    seed_val = _require_strict_int(seed, "seed")
    if not isinstance(lower_is_better, bool):
        raise ValueError(f"lower_is_better must be a bool, got {type(lower_is_better).__name__}")

    deltas = [a - b for a, b in zip(a_vals, b_vals, strict=True)]
    for idx, d in enumerate(deltas):
        if not math.isfinite(d):
            raise ValueError(f"delta[{idx}] overflowed to non-finite value {d!r}")

    n = len(deltas)
    mean_delta = math.fsum(deltas) / n
    if not math.isfinite(mean_delta):
        raise ValueError(f"mean_delta overflowed to non-finite value {mean_delta!r}")

    wins_a = 0
    wins_b = 0
    ties = 0
    for d in deltas:
        if d == 0.0:
            ties += 1
        elif (d < 0.0) if lower_is_better else (d > 0.0):
            wins_a += 1
        else:
            wins_b += 1

    rng = random.Random(seed_val)
    randrange = rng.randrange
    samples: list[float] = []
    n_le = 0
    n_ge = 0
    for _ in range(resamples):
        boot_mean = math.fsum(deltas[randrange(n)] for _j in range(n)) / n
        if not math.isfinite(boot_mean):
            raise ValueError("bootstrap resample mean overflowed to non-finite value")
        samples.append(boot_mean)
        if boot_mean <= 0.0:
            n_le += 1
        if boot_mean >= 0.0:
            n_ge += 1

    samples.sort()
    alpha = 1.0 - conf
    ci_low = _quantile_sorted(samples, alpha / 2.0)
    ci_high = _quantile_sorted(samples, 1.0 - alpha / 2.0)
    p_le = (n_le + 1) / (resamples + 1)
    p_ge = (n_ge + 1) / (resamples + 1)
    p_value = _clamp_unit(2.0 * min(p_le, p_ge), "p_value")

    verdict: VerdictDirection = "TIE"
    if p_value < alpha:
        if lower_is_better:
            if ci_high < 0.0:
                verdict = "A_BETTER"
            elif ci_low > 0.0:
                verdict = "B_BETTER"
        else:
            if ci_low > 0.0:
                verdict = "A_BETTER"
            elif ci_high < 0.0:
                verdict = "B_BETTER"

    return PairedBootstrapResult(
        mean_delta=mean_delta,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        n_pairs=n,
        n_resamples=resamples,
        confidence=conf,
        seed=seed_val,
        lower_is_better=lower_is_better,
        verdict=verdict,
    )


@dataclass(frozen=True, slots=True)
class ArmEvaluation:
    """Observations for a single experimental arm at a stated byte-per-entry budget."""

    name: str
    bytes_per_entry: float
    losses: Sequence[float]
    retrieval_passes: Sequence[bool] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ArmEvaluation.name must be a non-empty string")
        cleaned_name = self.name.strip()
        bpe = _require_finite_float(self.bytes_per_entry, f"{cleaned_name}.bytes_per_entry")
        if bpe <= 0.0:
            raise ValueError(f"{cleaned_name}.bytes_per_entry must be > 0, got {bpe!r}")
        validated_losses = _validate_finite_series(self.losses, f"{cleaned_name}.losses")
        validated_retrieval = (
            None
            if self.retrieval_passes is None
            else _validate_binary_series(self.retrieval_passes, f"{cleaned_name}.retrieval_passes")
        )
        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "bytes_per_entry", bpe)
        object.__setattr__(self, "losses", validated_losses)
        object.__setattr__(self, "retrieval_passes", validated_retrieval)


@dataclass(frozen=True, slots=True)
class RetrievalComparison:
    """Paired binary pass/fail retrieval comparison with Wilson CIs and exact McNemar test."""

    n_items: int
    wilson_a: WilsonInterval
    wilson_b: WilsonInterval
    both_pass: int
    only_a_pass: int
    only_b_pass: int
    both_fail: int
    mcnemar: McNemarResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "wilson_a": self.wilson_a.to_dict(),
            "wilson_b": self.wilson_b.to_dict(),
            "both_pass": self.both_pass,
            "only_a_pass": self.only_a_pass,
            "only_b_pass": self.only_b_pass,
            "both_fail": self.both_fail,
            "mcnemar": self.mcnemar.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ByteIsoReport:
    """Combined byte-iso evaluation report over paired losses and optional retrieval."""

    arm_a_name: str
    arm_b_name: str
    bytes_per_entry_a: float
    bytes_per_entry_b: float
    byte_delta: float
    byte_tolerance: float
    byte_iso_verified: bool
    confidence: float
    loss_comparison: PairedBootstrapResult
    retrieval_comparison: RetrievalComparison | None
    verdict: ByteIsoVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_a_name": self.arm_a_name,
            "arm_b_name": self.arm_b_name,
            "bytes_per_entry_a": self.bytes_per_entry_a,
            "bytes_per_entry_b": self.bytes_per_entry_b,
            "byte_delta": self.byte_delta,
            "byte_tolerance": self.byte_tolerance,
            "byte_iso_verified": self.byte_iso_verified,
            "confidence": self.confidence,
            "loss_comparison": self.loss_comparison.to_dict(),
            "retrieval_comparison": (
                None if self.retrieval_comparison is None else self.retrieval_comparison.to_dict()
            ),
            "verdict": self.verdict,
        }


def _combine_verdicts(
    loss_verdict: VerdictDirection,
    retrieval_verdict: VerdictDirection | None,
) -> ByteIsoVerdict:
    if retrieval_verdict is None:
        return loss_verdict
    if loss_verdict == retrieval_verdict:
        return loss_verdict
    if loss_verdict == "TIE":
        return retrieval_verdict
    if retrieval_verdict == "TIE":
        return loss_verdict
    return "MIXED_TRADEOFF"


def evaluate_byte_iso_arms(
    arm_a: ArmEvaluation,
    arm_b: ArmEvaluation,
    *,
    byte_tolerance: float = 0.0,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    lower_is_better: bool = True,
) -> ByteIsoReport:
    """Compare two LLM arms at a matched byte-per-entry budget.

    Validates paired NLL/loss sequences and optional paired binary retrieval
    pass/fail sequences, verifies byte-budget parity within ``byte_tolerance``,
    and returns a strictly finite, JSON-serializable :class:`ByteIsoReport`.
    When ``byte_iso_verified`` is ``False``, the verdict fails closed to
    ``"NOT_BYTE_ISO"``.
    """
    if not isinstance(arm_a, ArmEvaluation) or not isinstance(arm_b, ArmEvaluation):
        raise ValueError("arm_a and arm_b must be ArmEvaluation instances")
    tol = _require_finite_float(byte_tolerance, "byte_tolerance")
    if tol < 0.0:
        raise ValueError(f"byte_tolerance must be >= 0, got {tol!r}")
    conf = _validate_unit_interval(confidence, "confidence")

    loss_cmp = paired_bootstrap_ci(
        arm_a.losses,
        arm_b.losses,
        n_resamples=n_resamples,
        confidence=conf,
        seed=seed,
        lower_is_better=lower_is_better,
    )

    ret_a = arm_a.retrieval_passes
    ret_b = arm_b.retrieval_passes
    if (ret_a is None) != (ret_b is None):
        raise ValueError(
            "Both arms must either provide retrieval_passes or omit it "
            f"(got {arm_a.name}={ret_a is not None}, {arm_b.name}={ret_b is not None})"
        )

    retrieval_cmp: RetrievalComparison | None = None
    retrieval_verdict: VerdictDirection | None = None
    if ret_a is not None and ret_b is not None:
        if len(ret_a) != len(ret_b):
            raise ValueError(
                f"Paired retrieval length mismatch: "
                f"{arm_a.name}={len(ret_a)} vs {arm_b.name}={len(ret_b)}"
            )
        both_pass = 0
        only_a_pass = 0
        only_b_pass = 0
        both_fail = 0
        for pass_a, pass_b in zip(ret_a, ret_b, strict=True):
            if pass_a and pass_b:
                both_pass += 1
            elif pass_a:
                only_a_pass += 1
            elif pass_b:
                only_b_pass += 1
            else:
                both_fail += 1
        n_items = len(ret_a)
        wilson_a = wilson_ci(both_pass + only_a_pass, n_items, confidence=conf)
        wilson_b = wilson_ci(both_pass + only_b_pass, n_items, confidence=conf)
        mcnemar = mcnemar_exact(only_a_pass, only_b_pass, alpha=1.0 - conf)
        retrieval_cmp = RetrievalComparison(
            n_items=n_items,
            wilson_a=wilson_a,
            wilson_b=wilson_b,
            both_pass=both_pass,
            only_a_pass=only_a_pass,
            only_b_pass=only_b_pass,
            both_fail=both_fail,
            mcnemar=mcnemar,
        )
        retrieval_verdict = mcnemar.direction

    byte_delta = abs(arm_a.bytes_per_entry - arm_b.bytes_per_entry)
    if not math.isfinite(byte_delta):
        raise ValueError(f"byte_delta overflowed to non-finite value {byte_delta!r}")
    byte_iso_verified = byte_delta <= tol
    verdict: ByteIsoVerdict = (
        _combine_verdicts(loss_cmp.verdict, retrieval_verdict)
        if byte_iso_verified
        else "NOT_BYTE_ISO"
    )

    return ByteIsoReport(
        arm_a_name=arm_a.name,
        arm_b_name=arm_b.name,
        bytes_per_entry_a=arm_a.bytes_per_entry,
        bytes_per_entry_b=arm_b.bytes_per_entry,
        byte_delta=byte_delta,
        byte_tolerance=tol,
        byte_iso_verified=byte_iso_verified,
        confidence=conf,
        loss_comparison=loss_cmp,
        retrieval_comparison=retrieval_cmp,
        verdict=verdict,
    )


def _parse_arm_mapping(raw: Any, field_name: str) -> ArmEvaluation:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    unknown = sorted(str(k) for k in raw if k not in _ALLOWED_ARM_KEYS)
    if unknown:
        raise ValueError(f"{field_name} contains unknown key(s): {unknown}")
    for req in ("name", "bytes_per_entry", "losses"):
        if req not in raw:
            raise ValueError(f"{field_name} is missing required key '{req}'")
    return ArmEvaluation(
        name=raw["name"],
        bytes_per_entry=raw["bytes_per_entry"],
        losses=raw["losses"],
        retrieval_passes=raw.get("retrieval_passes"),
    )


def evaluate_llm_eval_file(
    path: Path | str,
    *,
    byte_tolerance: float | None = None,
    confidence: float | None = None,
    n_resamples: int | None = None,
    seed: int | None = None,
    lower_is_better: bool | None = None,
) -> ByteIsoReport:
    """Load a strict RFC 8259 LLM eval JSON spec and run :func:`evaluate_byte_iso_arms`."""
    raw = load_json_strict(path)
    if not isinstance(raw, Mapping):
        raise ValueError("LLM eval input JSON must be an object")
    unknown = sorted(str(k) for k in raw if k not in _ALLOWED_SPEC_KEYS)
    if unknown:
        raise ValueError(f"LLM eval input contains unknown key(s): {unknown}")
    if "arm_a" not in raw or "arm_b" not in raw:
        raise ValueError("LLM eval input JSON must contain 'arm_a' and 'arm_b'")

    arm_a = _parse_arm_mapping(raw["arm_a"], "arm_a")
    arm_b = _parse_arm_mapping(raw["arm_b"], "arm_b")

    eff_tol = raw.get("byte_tolerance", 0.0) if byte_tolerance is None else byte_tolerance
    eff_conf = raw.get("confidence", 0.95) if confidence is None else confidence
    eff_resamples = raw.get("n_resamples", 10_000) if n_resamples is None else n_resamples
    eff_seed = raw.get("seed", 0) if seed is None else seed
    eff_lower = raw.get("lower_is_better", True) if lower_is_better is None else lower_is_better

    return evaluate_byte_iso_arms(
        arm_a,
        arm_b,
        byte_tolerance=eff_tol,
        confidence=eff_conf,
        n_resamples=eff_resamples,
        seed=eff_seed,
        lower_is_better=eff_lower,
    )


__all__ = [
    "ArmEvaluation",
    "ByteIsoReport",
    "ByteIsoVerdict",
    "McNemarResult",
    "PairedBootstrapResult",
    "RetrievalComparison",
    "VerdictDirection",
    "WilsonInterval",
    "evaluate_byte_iso_arms",
    "evaluate_llm_eval_file",
    "mcnemar_exact",
    "paired_bootstrap_ci",
    "wilson_ci",
]
