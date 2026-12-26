"""Pure-stdlib paired AB / 4-phase ABBA thermal-balance and clock-throttle audit gate.

Evaluates paired benchmark telemetry without hardware probes or third-party
dependencies. Detects thermal ceiling breaches, NVML/hardware throttle events,
paired temperature imbalance, SM clock asymmetry, 4-phase ABBA monotonic order
drift (catching un-burned-in sweeps even when ABBA averages appear balanced),
burn-in floor violations, insufficient paired conditions, and suite-wide
systematic directional clock skew.

All dataclasses are frozen and enforce fail-closed invariants in ``__post_init__``
so forged metrics, statuses, flags, or verdicts (including via
``dataclasses.replace()``) raise ``ValueError`` even under ``python -O``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import Any, Final, Literal, cast

from boylenet_bench.receipts import load_json_strict

OrderTag = Literal["A1", "B1", "B2", "A2", "A", "B"]
PhaseMode = Literal["AB", "ABBA"]
ConditionStatus = Literal["VALID", "CONFOUNDED"]
SuiteVerdict = Literal["VALID_COMPARISON", "CONFOUNDED_HOLD", "INSUFFICIENT_DATA"]
AuditFlag = Literal[
    "BURN_IN_NOT_REACHED",
    "CLOCK_ASYMMETRY",
    "INSUFFICIENT_PAIRS",
    "ORDER_DRIFT_BIAS",
    "SYSTEMATIC_CLOCK_SKEW",
    "THERMAL_CEILING_BREACH",
    "THERMAL_IMBALANCE",
    "THROTTLE_EVENT",
]

_AB_TAGS: Final[frozenset[OrderTag]] = frozenset({"A", "B"})
_ABBA_TAGS: Final[frozenset[OrderTag]] = frozenset({"A1", "B1", "B2", "A2"})
_VALID_ORDER_TAGS: Final[frozenset[str]] = frozenset(_AB_TAGS | _ABBA_TAGS)
_VALID_PHASE_MODES: Final[frozenset[str]] = frozenset({"AB", "ABBA"})
_VALID_CONDITION_STATUSES: Final[frozenset[str]] = frozenset({"VALID", "CONFOUNDED"})
_VALID_SUITE_VERDICTS: Final[frozenset[str]] = frozenset(
    {"VALID_COMPARISON", "CONFOUNDED_HOLD", "INSUFFICIENT_DATA"}
)

CONDITION_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "BURN_IN_NOT_REACHED",
        "CLOCK_ASYMMETRY",
        "ORDER_DRIFT_BIAS",
        "THERMAL_CEILING_BREACH",
        "THERMAL_IMBALANCE",
        "THROTTLE_EVENT",
    }
)
SUITE_ONLY_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "INSUFFICIENT_PAIRS",
        "SYSTEMATIC_CLOCK_SKEW",
    }
)
CANONICAL_FLAGS: Final[frozenset[str]] = CONDITION_FLAGS | SUITE_ONLY_FLAGS

_ABSOLUTE_ZERO_C: Final[float] = -273.15
_MIN_LATENCY_MS: Final[float] = 1e-6  # 1 nanosecond
_MIN_SM_CLOCK_MHZ: Final[float] = 1.0  # 1 MHz
_MIN_POWER_W: Final[float] = 1e-3  # 1 milliwatt
_DEC_PREC: Final[int] = 34
_DEC_TWO: Final[Decimal] = Decimal(2)
_DEC_FOUR: Final[Decimal] = Decimal(4)
_DEC_HUNDRED: Final[Decimal] = Decimal(100)
_ALLOWED_SPEC_KEYS: Final[frozenset[str]] = frozenset({"policy", "samples"})
_ALLOWED_POLICY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "max_pair_temp_delta_c",
        "max_temp_c",
        "max_clock_asymmetry_pct",
        "max_order_drift_pct",
        "require_burn_in_temp_c",
        "min_paired_conditions",
        "systematic_clock_skew_min_conditions",
        "systematic_clock_skew_ratio",
    }
)
_REQUIRED_SAMPLE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "condition_id",
        "arm_name",
        "order_tag",
        "latency_ms",
        "temp_c_start",
        "temp_c_end",
        "temp_c_max",
        "sm_clock_mhz_mean",
    }
)
_OPTIONAL_SAMPLE_KEYS: Final[frozenset[str]] = frozenset({"power_w_mean", "throttled_events"})
_ALLOWED_SAMPLE_KEYS: Final[frozenset[str]] = _REQUIRED_SAMPLE_KEYS | _OPTIONAL_SAMPLE_KEYS


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _require_strict_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer (not bool), got {type(value).__name__}")
    return int(value)


def _require_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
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


def _require_positive_float(value: Any, name: str) -> float:
    fval = _require_finite_float(value, name)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval!r}")
    return fval


def _require_min_float(value: Any, name: str, *, min_value: float) -> float:
    fval = _require_finite_float(value, name)
    if fval < min_value:
        raise ValueError(f"{name} must be >= {min_value:g}, got {fval!r}")
    return fval


def _require_temp_c(value: Any, name: str) -> float:
    fval = _require_finite_float(value, name)
    if fval <= _ABSOLUTE_ZERO_C:
        raise ValueError(f"{name} must be > {_ABSOLUTE_ZERO_C} C, got {fval!r}")
    return fval


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_order_tag(value: Any, name: str) -> OrderTag:
    if not isinstance(value, str) or value not in _VALID_ORDER_TAGS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_ORDER_TAGS)}, got {value!r}")
    return cast(OrderTag, value)


def _require_phase_mode(value: Any, name: str) -> PhaseMode:
    if not isinstance(value, str) or value not in _VALID_PHASE_MODES:
        raise ValueError(f"{name} must be one of {sorted(_VALID_PHASE_MODES)}, got {value!r}")
    return cast(PhaseMode, value)


def _require_condition_status(value: Any, name: str) -> ConditionStatus:
    if not isinstance(value, str) or value not in _VALID_CONDITION_STATUSES:
        raise ValueError(
            f"{name} must be one of {sorted(_VALID_CONDITION_STATUSES)}, got {value!r}"
        )
    return cast(ConditionStatus, value)


def _require_suite_verdict(value: Any, name: str) -> SuiteVerdict:
    if not isinstance(value, str) or value not in _VALID_SUITE_VERDICTS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_SUITE_VERDICTS)}, got {value!r}")
    return cast(SuiteVerdict, value)


def _require_flag_tuple(
    value: Any,
    *,
    allowed: frozenset[str],
    name: str,
) -> tuple[AuditFlag, ...]:
    if not isinstance(value, tuple):
        raise ValueError(f"{name} must be a tuple of canonical flags, got {type(value).__name__}")
    seen: set[str] = set()
    items: list[AuditFlag] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or item not in allowed:
            raise ValueError(f"{name}[{idx}] must be one of {sorted(allowed)}, got {item!r}")
        if item in seen:
            raise ValueError(f"{name} contains duplicate flag {item!r}")
        seen.add(item)
        items.append(cast(AuditFlag, item))
    if items != sorted(items):
        raise ValueError(f"{name} must be canonically sorted, got {items!r}")
    return tuple(items)


def _mean2(a: float, b: float) -> float:
    """Exact decimal128-rounded arithmetic mean of two finite floats."""
    with localcontext(Context(prec=_DEC_PREC)):
        out = float((Decimal(str(a)) + Decimal(str(b))) / _DEC_TWO)
    if not math.isfinite(out):
        raise ValueError(f"Mean of ({a!r}, {b!r}) overflowed to non-finite value")
    return out


def _mean4(a: float, b: float, c: float, d: float) -> float:
    """Exact decimal128-rounded arithmetic mean of four finite floats."""
    with localcontext(Context(prec=_DEC_PREC)):
        out = float(
            (Decimal(str(a)) + Decimal(str(b)) + Decimal(str(c)) + Decimal(str(d))) / _DEC_FOUR
        )
    if not math.isfinite(out):
        raise ValueError(f"Mean of ({a!r}, {b!r}, {c!r}, {d!r}) overflowed to non-finite value")
    return out


def _abs_diff(a: float, b: float, name: str) -> float:
    """Exact decimal128-rounded absolute difference ``|a - b|``."""
    with localcontext(Context(prec=_DEC_PREC)):
        out = float(abs(Decimal(str(a)) - Decimal(str(b))))
    if not math.isfinite(out):
        raise ValueError(f"{name} overflowed to non-finite value")
    return out


def _ratio(numerator: float, denominator: float, name: str) -> float:
    """Exact decimal128-rounded positive ratio ``numerator / denominator``."""
    with localcontext(Context(prec=_DEC_PREC)):
        d_num = Decimal(str(numerator))
        d_den = Decimal(str(denominator))
        if d_den <= 0:
            raise ValueError(f"{name} denominator must be > 0, got {denominator!r}")
        out = float(d_num / d_den)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} overflowed or underflowed to invalid value {out!r}")
    return out


def _symmetric_pct_diff(a: float, b: float, name: str) -> float:
    """Symmetric relative percentage difference ``|a - b| / mean(a, b) * 100``."""
    with localcontext(Context(prec=_DEC_PREC)):
        da = Decimal(str(a))
        db = Decimal(str(b))
        mean_val = (da + db) / _DEC_TWO
        if mean_val <= 0:
            raise ValueError(f"{name} denominator mean must be > 0, got {float(mean_val)!r}")
        pct = float((abs(da - db) / mean_val) * _DEC_HUNDRED)
    if not math.isfinite(pct):
        raise ValueError(f"{name} percentage overflowed")
    return pct


def _meets_skew_ratio(max_adv: int, n_conds: int, ratio: float) -> bool:
    """Exact decimal128 check for ``max_adv / n_conds >= ratio``."""
    with localcontext(Context(prec=_DEC_PREC)):
        return Decimal(max_adv) >= Decimal(n_conds) * Decimal(str(ratio))


def _clock_sign(clk_a: float, clk_b: float) -> int:
    if clk_a > clk_b:
        return 1
    if clk_b > clk_a:
        return -1
    return 0


def _verify_float_close(
    actual: float,
    expected: float,
    name: str,
    *,
    rel_tol: float = 1e-9,
) -> None:
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=0.0):
        raise ValueError(f"{name} ({actual!r}) does not match sample-derived value ({expected!r})")


@dataclass(frozen=True, slots=True)
class AbbaArmSample:
    """Single telemetry-paired arm measurement inside an AB or 4-phase ABBA condition."""

    condition_id: str
    arm_name: str
    order_tag: OrderTag
    latency_ms: float
    temp_c_start: float
    temp_c_end: float
    temp_c_max: float
    sm_clock_mhz_mean: float
    power_w_mean: float | None = None
    throttled_events: int = 0

    def __post_init__(self) -> None:
        cond_id = _require_nonempty_str(self.condition_id, "condition_id")
        arm = _require_nonempty_str(self.arm_name, "arm_name")
        tag = _require_order_tag(self.order_tag, "order_tag")
        lat = _require_min_float(self.latency_ms, "latency_ms", min_value=_MIN_LATENCY_MS)
        t_start = _require_temp_c(self.temp_c_start, "temp_c_start")
        t_end = _require_temp_c(self.temp_c_end, "temp_c_end")
        t_max = _require_temp_c(self.temp_c_max, "temp_c_max")
        if t_max < t_start or t_max < t_end:
            raise ValueError(
                f"temp_c_max ({t_max!r}) must be >= max(temp_c_start={t_start!r}, "
                f"temp_c_end={t_end!r})"
            )
        clk = _require_min_float(
            self.sm_clock_mhz_mean, "sm_clock_mhz_mean", min_value=_MIN_SM_CLOCK_MHZ
        )
        pwr = (
            None
            if self.power_w_mean is None
            else _require_min_float(self.power_w_mean, "power_w_mean", min_value=_MIN_POWER_W)
        )
        throttled = _require_strict_int(self.throttled_events, "throttled_events")
        if throttled < 0:
            raise ValueError(f"throttled_events must be >= 0, got {throttled}")

        object.__setattr__(self, "condition_id", cond_id)
        object.__setattr__(self, "arm_name", arm)
        object.__setattr__(self, "order_tag", tag)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "temp_c_start", t_start)
        object.__setattr__(self, "temp_c_end", t_end)
        object.__setattr__(self, "temp_c_max", t_max)
        object.__setattr__(self, "sm_clock_mhz_mean", clk)
        object.__setattr__(self, "power_w_mean", pwr)
        object.__setattr__(self, "throttled_events", throttled)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, context: str = "sample") -> AbbaArmSample:
        """Strictly parse an :class:`AbbaArmSample` from a JSON object mapping."""
        mapping = _require_mapping(raw, context)
        missing = sorted(k for k in _REQUIRED_SAMPLE_KEYS if k not in mapping)
        if missing:
            raise ValueError(f"{context} is missing required key(s): {missing}")
        unknown = sorted(str(k) for k in mapping if k not in _ALLOWED_SAMPLE_KEYS)
        if unknown:
            raise ValueError(f"{context} contains unknown key(s): {unknown}")
        return cls(
            condition_id=mapping["condition_id"],
            arm_name=mapping["arm_name"],
            order_tag=mapping["order_tag"],
            latency_ms=mapping["latency_ms"],
            temp_c_start=mapping["temp_c_start"],
            temp_c_end=mapping["temp_c_end"],
            temp_c_max=mapping["temp_c_max"],
            sm_clock_mhz_mean=mapping["sm_clock_mhz_mean"],
            power_w_mean=mapping.get("power_w_mean"),
            throttled_events=mapping.get("throttled_events", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "arm_name": self.arm_name,
            "order_tag": self.order_tag,
            "latency_ms": self.latency_ms,
            "temp_c_start": self.temp_c_start,
            "temp_c_end": self.temp_c_end,
            "temp_c_max": self.temp_c_max,
            "sm_clock_mhz_mean": self.sm_clock_mhz_mean,
            "power_w_mean": self.power_w_mean,
            "throttled_events": self.throttled_events,
        }


@dataclass(frozen=True, slots=True)
class AbbaAuditPolicy:
    """Fail-closed thermal, clock, and order-balance thresholds for ABBA auditing."""

    max_pair_temp_delta_c: float = 2.0
    max_temp_c: float = 82.0
    max_clock_asymmetry_pct: float = 5.0
    max_order_drift_pct: float = 5.0
    require_burn_in_temp_c: float | None = None
    min_paired_conditions: int = 1
    systematic_clock_skew_min_conditions: int = 8
    systematic_clock_skew_ratio: float = 0.75

    def __post_init__(self) -> None:
        max_delta = _require_finite_float(self.max_pair_temp_delta_c, "max_pair_temp_delta_c")
        if max_delta < 0.0:
            raise ValueError(f"max_pair_temp_delta_c must be >= 0, got {max_delta!r}")

        max_temp = _require_positive_float(self.max_temp_c, "max_temp_c")

        max_clk_asym = _require_finite_float(
            self.max_clock_asymmetry_pct, "max_clock_asymmetry_pct"
        )
        if not (0.0 <= max_clk_asym < 200.0):
            raise ValueError(
                f"max_clock_asymmetry_pct must satisfy 0 <= value < 200, got {max_clk_asym!r}"
            )

        max_drift = _require_finite_float(self.max_order_drift_pct, "max_order_drift_pct")
        if not (0.0 <= max_drift < 200.0):
            raise ValueError(
                f"max_order_drift_pct must satisfy 0 <= value < 200, got {max_drift!r}"
            )

        burn_in: float | None = None
        if self.require_burn_in_temp_c is not None:
            burn_in = _require_temp_c(self.require_burn_in_temp_c, "require_burn_in_temp_c")
            if burn_in >= max_temp:
                raise ValueError(
                    f"require_burn_in_temp_c ({burn_in!r}) must be < max_temp_c ({max_temp!r})"
                )

        min_conds = _require_strict_int(self.min_paired_conditions, "min_paired_conditions")
        if min_conds < 1:
            raise ValueError(f"min_paired_conditions must be >= 1, got {min_conds}")

        skew_min_conds = _require_strict_int(
            self.systematic_clock_skew_min_conditions,
            "systematic_clock_skew_min_conditions",
        )
        if skew_min_conds < 2:
            raise ValueError(
                f"systematic_clock_skew_min_conditions must be >= 2, got {skew_min_conds}"
            )

        skew_ratio = _require_finite_float(
            self.systematic_clock_skew_ratio, "systematic_clock_skew_ratio"
        )
        if not (0.5 < skew_ratio <= 1.0):
            raise ValueError(
                f"systematic_clock_skew_ratio must satisfy 0.5 < value <= 1.0, got {skew_ratio!r}"
            )

        object.__setattr__(self, "max_pair_temp_delta_c", max_delta)
        object.__setattr__(self, "max_temp_c", max_temp)
        object.__setattr__(self, "max_clock_asymmetry_pct", max_clk_asym)
        object.__setattr__(self, "max_order_drift_pct", max_drift)
        object.__setattr__(self, "require_burn_in_temp_c", burn_in)
        object.__setattr__(self, "min_paired_conditions", min_conds)
        object.__setattr__(self, "systematic_clock_skew_min_conditions", skew_min_conds)
        object.__setattr__(self, "systematic_clock_skew_ratio", skew_ratio)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, context: str = "policy") -> AbbaAuditPolicy:
        """Strictly parse an :class:`AbbaAuditPolicy` from a JSON object mapping."""
        mapping = _require_mapping(raw, context)
        unknown = sorted(str(k) for k in mapping if k not in _ALLOWED_POLICY_KEYS)
        if unknown:
            raise ValueError(f"{context} contains unknown key(s): {unknown}")
        defaults = cls()
        return cls(
            max_pair_temp_delta_c=mapping.get(
                "max_pair_temp_delta_c", defaults.max_pair_temp_delta_c
            ),
            max_temp_c=mapping.get("max_temp_c", defaults.max_temp_c),
            max_clock_asymmetry_pct=mapping.get(
                "max_clock_asymmetry_pct", defaults.max_clock_asymmetry_pct
            ),
            max_order_drift_pct=mapping.get("max_order_drift_pct", defaults.max_order_drift_pct),
            require_burn_in_temp_c=mapping.get(
                "require_burn_in_temp_c", defaults.require_burn_in_temp_c
            ),
            min_paired_conditions=mapping.get(
                "min_paired_conditions", defaults.min_paired_conditions
            ),
            systematic_clock_skew_min_conditions=mapping.get(
                "systematic_clock_skew_min_conditions",
                defaults.systematic_clock_skew_min_conditions,
            ),
            systematic_clock_skew_ratio=mapping.get(
                "systematic_clock_skew_ratio", defaults.systematic_clock_skew_ratio
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_pair_temp_delta_c": self.max_pair_temp_delta_c,
            "max_temp_c": self.max_temp_c,
            "max_clock_asymmetry_pct": self.max_clock_asymmetry_pct,
            "max_order_drift_pct": self.max_order_drift_pct,
            "require_burn_in_temp_c": self.require_burn_in_temp_c,
            "min_paired_conditions": self.min_paired_conditions,
            "systematic_clock_skew_min_conditions": self.systematic_clock_skew_min_conditions,
            "systematic_clock_skew_ratio": self.systematic_clock_skew_ratio,
        }


def _expected_condition_flags(
    *,
    temp_delta_c: float,
    max_temp_c: float,
    min_start_temp_c: float,
    clock_asymmetry_pct: float,
    order_drift_pct: float | None,
    throttled_events_total: int,
    policy: AbbaAuditPolicy,
) -> tuple[AuditFlag, ...]:
    flags: list[AuditFlag] = []
    if policy.require_burn_in_temp_c is not None and (
        min_start_temp_c < policy.require_burn_in_temp_c
    ):
        flags.append("BURN_IN_NOT_REACHED")
    if clock_asymmetry_pct > policy.max_clock_asymmetry_pct:
        flags.append("CLOCK_ASYMMETRY")
    if order_drift_pct is not None and order_drift_pct > policy.max_order_drift_pct:
        flags.append("ORDER_DRIFT_BIAS")
    if max_temp_c >= policy.max_temp_c:
        flags.append("THERMAL_CEILING_BREACH")
    if temp_delta_c > policy.max_pair_temp_delta_c:
        flags.append("THERMAL_IMBALANCE")
    if throttled_events_total > 0:
        flags.append("THROTTLE_EVENT")
    flags.sort()
    return tuple(flags)


@dataclass(frozen=True, slots=True)
class _ConditionMetrics:
    condition_id: str
    arm_a_name: str
    arm_b_name: str
    phase_mode: PhaseMode
    canonical_samples: tuple[AbbaArmSample, ...]
    arm_a_latency_ms: float
    arm_b_latency_ms: float
    speedup_ratio: float
    arm_a_temp_c_mean: float
    arm_b_temp_c_mean: float
    temp_delta_c: float
    min_start_temp_c: float
    max_temp_c: float
    arm_a_sm_clock_mhz: float
    arm_b_sm_clock_mhz: float
    clock_asymmetry_pct: float
    order_drift_pct: float | None
    arm_a_power_w_mean: float | None
    arm_b_power_w_mean: float | None
    throttled_events_total: int


def _compute_condition_metrics(samples: tuple[AbbaArmSample, ...]) -> _ConditionMetrics:
    if not samples:
        raise ValueError("Condition requires 2 (AB) or 4 (ABBA) samples, got 0")
    for idx, item in enumerate(samples):
        if not isinstance(item, AbbaArmSample):
            raise ValueError(f"samples[{idx}] must be an AbbaArmSample, got {type(item).__name__}")

    cond_ids = {s.condition_id for s in samples}
    if len(cond_ids) != 1:
        raise ValueError(f"Condition requires a single condition_id, got {sorted(cond_ids)}")
    condition_id = samples[0].condition_id

    by_tag: dict[OrderTag, AbbaArmSample] = {}
    for sample in samples:
        if sample.order_tag in by_tag:
            raise ValueError(
                f"Duplicate sample for condition_id={condition_id!r}, "
                f"order_tag={sample.order_tag!r}"
            )
        by_tag[sample.order_tag] = sample

    tag_set = frozenset(by_tag.keys())
    has_ab = bool(tag_set & _AB_TAGS)
    has_abba = bool(tag_set & _ABBA_TAGS)
    if has_ab and has_abba:
        raise ValueError(
            f"Condition {condition_id!r} mixes 2-phase (A/B) and 4-phase (A1/B1/B2/A2) "
            f"order tags: {sorted(tag_set)}"
        )

    phase_mode: PhaseMode
    canonical_samples: tuple[AbbaArmSample, ...]
    if has_abba:
        if tag_set != _ABBA_TAGS:
            missing = sorted(_ABBA_TAGS - tag_set)
            raise ValueError(
                f"Condition {condition_id!r} has incomplete 4-phase ABBA tags; missing {missing}"
            )
        phase_mode = "ABBA"
        a1 = by_tag["A1"]
        b1 = by_tag["B1"]
        b2 = by_tag["B2"]
        a2 = by_tag["A2"]
        canonical_samples = (a1, b1, b2, a2)
        if a1.arm_name != a2.arm_name:
            raise ValueError(
                f"Condition {condition_id!r} has mismatched Arm A names: "
                f"A1={a1.arm_name!r} vs A2={a2.arm_name!r}"
            )
        if b1.arm_name != b2.arm_name:
            raise ValueError(
                f"Condition {condition_id!r} has mismatched Arm B names: "
                f"B1={b1.arm_name!r} vs B2={b2.arm_name!r}"
            )
        arm_a_name = a1.arm_name
        arm_b_name = b1.arm_name
        arm_a_latency_ms = _mean2(a1.latency_ms, a2.latency_ms)
        arm_b_latency_ms = _mean2(b1.latency_ms, b2.latency_ms)
        arm_a_temp_c_mean = _mean4(a1.temp_c_start, a1.temp_c_end, a2.temp_c_start, a2.temp_c_end)
        arm_b_temp_c_mean = _mean4(b1.temp_c_start, b1.temp_c_end, b2.temp_c_start, b2.temp_c_end)
        min_start_temp_c = min(a1.temp_c_start, b1.temp_c_start, b2.temp_c_start, a2.temp_c_start)
        max_temp_c = max(a1.temp_c_max, b1.temp_c_max, b2.temp_c_max, a2.temp_c_max)
        arm_a_sm_clock_mhz = _mean2(a1.sm_clock_mhz_mean, a2.sm_clock_mhz_mean)
        arm_b_sm_clock_mhz = _mean2(b1.sm_clock_mhz_mean, b2.sm_clock_mhz_mean)
        drift_a = _symmetric_pct_diff(a1.latency_ms, a2.latency_ms, "arm_a_order_drift_pct")
        drift_b = _symmetric_pct_diff(b1.latency_ms, b2.latency_ms, "arm_b_order_drift_pct")
        order_drift_pct: float | None = max(drift_a, drift_b)
        arm_a_power_w_mean = (
            _mean2(a1.power_w_mean, a2.power_w_mean)
            if a1.power_w_mean is not None and a2.power_w_mean is not None
            else None
        )
        arm_b_power_w_mean = (
            _mean2(b1.power_w_mean, b2.power_w_mean)
            if b1.power_w_mean is not None and b2.power_w_mean is not None
            else None
        )
        throttled_events_total = (
            a1.throttled_events + b1.throttled_events + b2.throttled_events + a2.throttled_events
        )
    else:
        if tag_set != _AB_TAGS:
            missing = sorted(_AB_TAGS - tag_set)
            raise ValueError(
                f"Condition {condition_id!r} has incomplete 2-phase AB tags; missing {missing}"
            )
        phase_mode = "AB"
        a_sample = by_tag["A"]
        b_sample = by_tag["B"]
        canonical_samples = (a_sample, b_sample)
        arm_a_name = a_sample.arm_name
        arm_b_name = b_sample.arm_name
        arm_a_latency_ms = a_sample.latency_ms
        arm_b_latency_ms = b_sample.latency_ms
        arm_a_temp_c_mean = _mean2(a_sample.temp_c_start, a_sample.temp_c_end)
        arm_b_temp_c_mean = _mean2(b_sample.temp_c_start, b_sample.temp_c_end)
        min_start_temp_c = min(a_sample.temp_c_start, b_sample.temp_c_start)
        max_temp_c = max(a_sample.temp_c_max, b_sample.temp_c_max)
        arm_a_sm_clock_mhz = a_sample.sm_clock_mhz_mean
        arm_b_sm_clock_mhz = b_sample.sm_clock_mhz_mean
        order_drift_pct = None
        arm_a_power_w_mean = a_sample.power_w_mean
        arm_b_power_w_mean = b_sample.power_w_mean
        throttled_events_total = a_sample.throttled_events + b_sample.throttled_events

    if arm_a_name == arm_b_name:
        raise ValueError(
            f"Condition {condition_id!r} uses identical arm_name {arm_a_name!r} for Arm A and Arm B"
        )

    speedup_ratio = _ratio(
        arm_b_latency_ms,
        arm_a_latency_ms,
        f"Condition {condition_id!r} speedup_ratio",
    )
    temp_delta_c = _abs_diff(
        arm_a_temp_c_mean,
        arm_b_temp_c_mean,
        f"Condition {condition_id!r} temp_delta_c",
    )
    clock_asymmetry_pct = _symmetric_pct_diff(
        arm_a_sm_clock_mhz, arm_b_sm_clock_mhz, "clock_asymmetry_pct"
    )

    return _ConditionMetrics(
        condition_id=condition_id,
        arm_a_name=arm_a_name,
        arm_b_name=arm_b_name,
        phase_mode=phase_mode,
        canonical_samples=canonical_samples,
        arm_a_latency_ms=arm_a_latency_ms,
        arm_b_latency_ms=arm_b_latency_ms,
        speedup_ratio=speedup_ratio,
        arm_a_temp_c_mean=arm_a_temp_c_mean,
        arm_b_temp_c_mean=arm_b_temp_c_mean,
        temp_delta_c=temp_delta_c,
        min_start_temp_c=min_start_temp_c,
        max_temp_c=max_temp_c,
        arm_a_sm_clock_mhz=arm_a_sm_clock_mhz,
        arm_b_sm_clock_mhz=arm_b_sm_clock_mhz,
        clock_asymmetry_pct=clock_asymmetry_pct,
        order_drift_pct=order_drift_pct,
        arm_a_power_w_mean=arm_a_power_w_mean,
        arm_b_power_w_mean=arm_b_power_w_mean,
        throttled_events_total=throttled_events_total,
    )


def _verify_optional_power(
    actual: float | None,
    expected: float | None,
    name: str,
) -> float | None:
    if expected is None:
        if actual is not None:
            raise ValueError(f"{name} must be None when unavailable in samples, got {actual!r}")
        return None
    if actual is None:
        raise ValueError(f"{name} must not be None (sample-derived value is {expected!r})")
    val = _require_min_float(actual, name, min_value=_MIN_POWER_W)
    _verify_float_close(val, expected, name)
    return val


@dataclass(frozen=True, slots=True)
class AbbaConditionAudit:
    """Per-condition paired AB or 4-phase ABBA thermal and clock audit result.

    ``speedup_ratio`` is ``arm_b_latency_ms / arm_a_latency_ms`` (values ``> 1.0``
    indicate Arm A achieved lower latency than Arm B). The immutable source
    ``samples`` and ``policy`` are retained so ``__post_init__`` verifies every
    derived metric, flag, and status directly against raw telemetry.
    """

    condition_id: str
    arm_a_name: str
    arm_b_name: str
    phase_mode: PhaseMode
    arm_a_latency_ms: float
    arm_b_latency_ms: float
    speedup_ratio: float
    arm_a_temp_c_mean: float
    arm_b_temp_c_mean: float
    temp_delta_c: float
    min_start_temp_c: float
    max_temp_c: float
    arm_a_sm_clock_mhz: float
    arm_b_sm_clock_mhz: float
    clock_asymmetry_pct: float
    order_drift_pct: float | None
    arm_a_power_w_mean: float | None
    arm_b_power_w_mean: float | None
    throttled_events_total: int
    flags: tuple[AuditFlag, ...]
    condition_status: ConditionStatus
    samples: tuple[AbbaArmSample, ...]
    policy: AbbaAuditPolicy = field(default_factory=AbbaAuditPolicy)

    def __post_init__(self) -> None:
        samples_raw: Any = self.samples
        if not isinstance(samples_raw, tuple):
            raise ValueError(
                f"samples must be a tuple of AbbaArmSample, got {type(samples_raw).__name__}"
            )
        expected = _compute_condition_metrics(samples_raw)

        policy_raw: Any = self.policy
        if not isinstance(policy_raw, AbbaAuditPolicy):
            raise ValueError(f"policy must be an AbbaAuditPolicy, got {type(policy_raw).__name__}")
        policy = policy_raw

        cond_id = _require_nonempty_str(self.condition_id, "condition_id")
        if cond_id != expected.condition_id:
            raise ValueError(
                f"condition_id ({cond_id!r}) does not match samples ({expected.condition_id!r})"
            )

        arm_a = _require_nonempty_str(self.arm_a_name, "arm_a_name")
        arm_b = _require_nonempty_str(self.arm_b_name, "arm_b_name")
        if arm_a == arm_b:
            raise ValueError(f"arm_a_name and arm_b_name must be distinct, got {arm_a!r}")
        if arm_a != expected.arm_a_name or arm_b != expected.arm_b_name:
            raise ValueError(
                f"arm names ({arm_a!r}, {arm_b!r}) do not match samples "
                f"({expected.arm_a_name!r}, {expected.arm_b_name!r})"
            )

        mode = _require_phase_mode(self.phase_mode, "phase_mode")
        if mode != expected.phase_mode:
            raise ValueError(
                f"phase_mode ({mode!r}) does not match samples ({expected.phase_mode!r})"
            )

        lat_a = _require_min_float(
            self.arm_a_latency_ms, "arm_a_latency_ms", min_value=_MIN_LATENCY_MS
        )
        lat_b = _require_min_float(
            self.arm_b_latency_ms, "arm_b_latency_ms", min_value=_MIN_LATENCY_MS
        )
        _verify_float_close(lat_a, expected.arm_a_latency_ms, "arm_a_latency_ms")
        _verify_float_close(lat_b, expected.arm_b_latency_ms, "arm_b_latency_ms")

        speedup = _require_positive_float(self.speedup_ratio, "speedup_ratio")
        expected_speedup = _ratio(lat_b, lat_a, "arm_b_latency_ms / arm_a_latency_ms")
        if not math.isclose(speedup, expected_speedup, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"speedup_ratio ({speedup!r}) does not match "
                f"arm_b_latency_ms / arm_a_latency_ms ({expected_speedup!r})"
            )
        _verify_float_close(speedup, expected.speedup_ratio, "speedup_ratio")

        temp_a = _require_temp_c(self.arm_a_temp_c_mean, "arm_a_temp_c_mean")
        temp_b = _require_temp_c(self.arm_b_temp_c_mean, "arm_b_temp_c_mean")
        _verify_float_close(temp_a, expected.arm_a_temp_c_mean, "arm_a_temp_c_mean")
        _verify_float_close(temp_b, expected.arm_b_temp_c_mean, "arm_b_temp_c_mean")

        temp_delta = _require_finite_float(self.temp_delta_c, "temp_delta_c")
        if temp_delta < 0.0:
            raise ValueError(f"temp_delta_c must be >= 0, got {temp_delta!r}")
        expected_temp_delta = _abs_diff(temp_a, temp_b, "temp_delta_c")
        if not math.isclose(temp_delta, expected_temp_delta, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"temp_delta_c ({temp_delta!r}) does not match "
                f"|arm_a_temp_c_mean - arm_b_temp_c_mean| ({expected_temp_delta!r})"
            )
        _verify_float_close(temp_delta, expected.temp_delta_c, "temp_delta_c")

        min_start = _require_temp_c(self.min_start_temp_c, "min_start_temp_c")
        _verify_float_close(min_start, expected.min_start_temp_c, "min_start_temp_c")

        max_temp = _require_temp_c(self.max_temp_c, "max_temp_c")
        if max_temp < max(temp_a, temp_b, min_start):
            raise ValueError(
                f"max_temp_c ({max_temp!r}) must be >= max(arm_a_temp_c_mean={temp_a!r}, "
                f"arm_b_temp_c_mean={temp_b!r}, min_start_temp_c={min_start!r})"
            )
        _verify_float_close(max_temp, expected.max_temp_c, "max_temp_c")

        clk_a = _require_min_float(
            self.arm_a_sm_clock_mhz, "arm_a_sm_clock_mhz", min_value=_MIN_SM_CLOCK_MHZ
        )
        clk_b = _require_min_float(
            self.arm_b_sm_clock_mhz, "arm_b_sm_clock_mhz", min_value=_MIN_SM_CLOCK_MHZ
        )
        _verify_float_close(clk_a, expected.arm_a_sm_clock_mhz, "arm_a_sm_clock_mhz")
        _verify_float_close(clk_b, expected.arm_b_sm_clock_mhz, "arm_b_sm_clock_mhz")
        if _clock_sign(clk_a, clk_b) != _clock_sign(
            expected.arm_a_sm_clock_mhz, expected.arm_b_sm_clock_mhz
        ):
            raise ValueError(
                "arm_a_sm_clock_mhz vs arm_b_sm_clock_mhz ordering does not match samples"
            )

        clk_asym = _require_finite_float(self.clock_asymmetry_pct, "clock_asymmetry_pct")
        if not (0.0 <= clk_asym <= 200.0):
            raise ValueError(
                f"clock_asymmetry_pct must satisfy 0 <= value <= 200, got {clk_asym!r}"
            )
        expected_clk_asym = _symmetric_pct_diff(clk_a, clk_b, "clock_asymmetry_pct")
        if not math.isclose(clk_asym, expected_clk_asym, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"clock_asymmetry_pct ({clk_asym!r}) does not match "
                f"computed asymmetry ({expected_clk_asym!r})"
            )
        _verify_float_close(clk_asym, expected.clock_asymmetry_pct, "clock_asymmetry_pct")

        drift: float | None
        if mode == "AB":
            if self.order_drift_pct is not None:
                raise ValueError(
                    "order_drift_pct must be None for 2-phase AB mode, "
                    f"got {self.order_drift_pct!r}"
                )
            drift = None
        else:
            if self.order_drift_pct is None:
                raise ValueError("order_drift_pct is required for 4-phase ABBA mode")
            drift = _require_finite_float(self.order_drift_pct, "order_drift_pct")
            if not (0.0 <= drift <= 200.0):
                raise ValueError(f"order_drift_pct must satisfy 0 <= value <= 200, got {drift!r}")
            if expected.order_drift_pct is None:
                raise ValueError("sample-derived order_drift_pct missing for 4-phase ABBA mode")
            _verify_float_close(drift, expected.order_drift_pct, "order_drift_pct")

        pwr_a = _verify_optional_power(
            self.arm_a_power_w_mean, expected.arm_a_power_w_mean, "arm_a_power_w_mean"
        )
        pwr_b = _verify_optional_power(
            self.arm_b_power_w_mean, expected.arm_b_power_w_mean, "arm_b_power_w_mean"
        )

        throttled = _require_strict_int(self.throttled_events_total, "throttled_events_total")
        if throttled < 0:
            raise ValueError(f"throttled_events_total must be >= 0, got {throttled}")
        if throttled != expected.throttled_events_total:
            raise ValueError(
                f"throttled_events_total ({throttled}) does not match "
                f"samples ({expected.throttled_events_total})"
            )

        validated_flags = _require_flag_tuple(self.flags, allowed=CONDITION_FLAGS, name="flags")
        if mode == "AB" and "ORDER_DRIFT_BIAS" in validated_flags:
            raise ValueError("ORDER_DRIFT_BIAS flag is invalid for 2-phase AB mode")
        if throttled > 0 and "THROTTLE_EVENT" not in validated_flags:
            raise ValueError(f"throttled_events_total={throttled} requires THROTTLE_EVENT in flags")
        if throttled == 0 and "THROTTLE_EVENT" in validated_flags:
            raise ValueError("THROTTLE_EVENT flag requires throttled_events_total > 0")

        expected_flags_samples = _expected_condition_flags(
            temp_delta_c=expected.temp_delta_c,
            max_temp_c=expected.max_temp_c,
            min_start_temp_c=expected.min_start_temp_c,
            clock_asymmetry_pct=expected.clock_asymmetry_pct,
            order_drift_pct=expected.order_drift_pct,
            throttled_events_total=expected.throttled_events_total,
            policy=policy,
        )
        expected_flags_self = _expected_condition_flags(
            temp_delta_c=temp_delta,
            max_temp_c=max_temp,
            min_start_temp_c=min_start,
            clock_asymmetry_pct=clk_asym,
            order_drift_pct=drift,
            throttled_events_total=throttled,
            policy=policy,
        )
        if validated_flags != expected_flags_samples or validated_flags != expected_flags_self:
            raise ValueError(
                f"flags {validated_flags!r} do not match policy-evaluated flags "
                f"{expected_flags_samples!r}"
            )

        status = _require_condition_status(self.condition_status, "condition_status")
        expected_status: ConditionStatus = "CONFOUNDED" if validated_flags else "VALID"
        if status != expected_status:
            raise ValueError(
                f"condition_status={status!r} inconsistent with flags={validated_flags!r} "
                f"(expected {expected_status!r})"
            )

        object.__setattr__(self, "condition_id", cond_id)
        object.__setattr__(self, "arm_a_name", arm_a)
        object.__setattr__(self, "arm_b_name", arm_b)
        object.__setattr__(self, "phase_mode", mode)
        object.__setattr__(self, "arm_a_latency_ms", lat_a)
        object.__setattr__(self, "arm_b_latency_ms", lat_b)
        object.__setattr__(self, "speedup_ratio", speedup)
        object.__setattr__(self, "arm_a_temp_c_mean", temp_a)
        object.__setattr__(self, "arm_b_temp_c_mean", temp_b)
        object.__setattr__(self, "temp_delta_c", temp_delta)
        object.__setattr__(self, "min_start_temp_c", min_start)
        object.__setattr__(self, "max_temp_c", max_temp)
        object.__setattr__(self, "arm_a_sm_clock_mhz", clk_a)
        object.__setattr__(self, "arm_b_sm_clock_mhz", clk_b)
        object.__setattr__(self, "clock_asymmetry_pct", clk_asym)
        object.__setattr__(self, "order_drift_pct", drift)
        object.__setattr__(self, "arm_a_power_w_mean", pwr_a)
        object.__setattr__(self, "arm_b_power_w_mean", pwr_b)
        object.__setattr__(self, "throttled_events_total", throttled)
        object.__setattr__(self, "flags", validated_flags)
        object.__setattr__(self, "condition_status", status)
        object.__setattr__(self, "samples", expected.canonical_samples)
        object.__setattr__(self, "policy", policy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "arm_a_name": self.arm_a_name,
            "arm_b_name": self.arm_b_name,
            "phase_mode": self.phase_mode,
            "arm_a_latency_ms": self.arm_a_latency_ms,
            "arm_b_latency_ms": self.arm_b_latency_ms,
            "speedup_ratio": self.speedup_ratio,
            "arm_a_temp_c_mean": self.arm_a_temp_c_mean,
            "arm_b_temp_c_mean": self.arm_b_temp_c_mean,
            "temp_delta_c": self.temp_delta_c,
            "min_start_temp_c": self.min_start_temp_c,
            "max_temp_c": self.max_temp_c,
            "arm_a_sm_clock_mhz": self.arm_a_sm_clock_mhz,
            "arm_b_sm_clock_mhz": self.arm_b_sm_clock_mhz,
            "clock_asymmetry_pct": self.clock_asymmetry_pct,
            "order_drift_pct": self.order_drift_pct,
            "arm_a_power_w_mean": self.arm_a_power_w_mean,
            "arm_b_power_w_mean": self.arm_b_power_w_mean,
            "throttled_events_total": self.throttled_events_total,
            "flags": list(self.flags),
            "condition_status": self.condition_status,
            "samples": [s.to_dict() for s in self.samples],
            "policy": self.policy.to_dict(),
        }


def _verify_condition_for_suite(
    cond: AbbaConditionAudit,
    *,
    policy: AbbaAuditPolicy,
) -> _ConditionMetrics:
    """Re-verify a condition audit directly against its source samples and suite policy."""
    samples_raw: Any = cond.samples
    if not isinstance(samples_raw, tuple):
        raise ValueError(
            f"Condition {cond.condition_id!r} samples must be a tuple of AbbaArmSample"
        )
    expected = _compute_condition_metrics(samples_raw)
    validated_flags = _require_flag_tuple(cond.flags, allowed=CONDITION_FLAGS, name="flags")
    status = _require_condition_status(cond.condition_status, "condition_status")
    if cond.condition_id != expected.condition_id:
        raise ValueError(
            f"Condition {cond.condition_id!r} does not match samples ({expected.condition_id!r})"
        )
    if cond.arm_a_name != expected.arm_a_name or cond.arm_b_name != expected.arm_b_name:
        raise ValueError(
            f"Condition {cond.condition_id!r} arm names do not match samples "
            f"({expected.arm_a_name!r}, {expected.arm_b_name!r})"
        )
    if cond.phase_mode != expected.phase_mode:
        raise ValueError(
            f"Condition {cond.condition_id!r} phase_mode {cond.phase_mode!r} does not match "
            f"samples ({expected.phase_mode!r})"
        )
    _verify_float_close(cond.arm_a_latency_ms, expected.arm_a_latency_ms, "arm_a_latency_ms")
    _verify_float_close(cond.arm_b_latency_ms, expected.arm_b_latency_ms, "arm_b_latency_ms")
    _verify_float_close(cond.speedup_ratio, expected.speedup_ratio, "speedup_ratio")
    _verify_float_close(cond.arm_a_temp_c_mean, expected.arm_a_temp_c_mean, "arm_a_temp_c_mean")
    _verify_float_close(cond.arm_b_temp_c_mean, expected.arm_b_temp_c_mean, "arm_b_temp_c_mean")
    _verify_float_close(cond.temp_delta_c, expected.temp_delta_c, "temp_delta_c")
    _verify_float_close(cond.min_start_temp_c, expected.min_start_temp_c, "min_start_temp_c")
    _verify_float_close(cond.max_temp_c, expected.max_temp_c, "max_temp_c")
    _verify_float_close(cond.arm_a_sm_clock_mhz, expected.arm_a_sm_clock_mhz, "arm_a_sm_clock_mhz")
    _verify_float_close(cond.arm_b_sm_clock_mhz, expected.arm_b_sm_clock_mhz, "arm_b_sm_clock_mhz")
    if _clock_sign(cond.arm_a_sm_clock_mhz, cond.arm_b_sm_clock_mhz) != _clock_sign(
        expected.arm_a_sm_clock_mhz, expected.arm_b_sm_clock_mhz
    ):
        raise ValueError(
            f"Condition {cond.condition_id!r} SM clock ordering does not match samples"
        )
    _verify_float_close(
        cond.clock_asymmetry_pct, expected.clock_asymmetry_pct, "clock_asymmetry_pct"
    )
    if expected.order_drift_pct is None:
        if cond.order_drift_pct is not None:
            raise ValueError(f"Condition {cond.condition_id!r} order_drift_pct must be None for AB")
    else:
        if cond.order_drift_pct is None:
            raise ValueError(
                f"Condition {cond.condition_id!r} order_drift_pct is required for ABBA"
            )
        _verify_float_close(cond.order_drift_pct, expected.order_drift_pct, "order_drift_pct")
    _verify_optional_power(
        cond.arm_a_power_w_mean, expected.arm_a_power_w_mean, "arm_a_power_w_mean"
    )
    _verify_optional_power(
        cond.arm_b_power_w_mean, expected.arm_b_power_w_mean, "arm_b_power_w_mean"
    )
    if cond.throttled_events_total != expected.throttled_events_total:
        raise ValueError(
            f"Condition {cond.condition_id!r} throttled_events_total "
            f"({cond.throttled_events_total}) does not match samples "
            f"({expected.throttled_events_total})"
        )

    expected_c_flags = _expected_condition_flags(
        temp_delta_c=expected.temp_delta_c,
        max_temp_c=expected.max_temp_c,
        min_start_temp_c=expected.min_start_temp_c,
        clock_asymmetry_pct=expected.clock_asymmetry_pct,
        order_drift_pct=expected.order_drift_pct,
        throttled_events_total=expected.throttled_events_total,
        policy=policy,
    )
    expected_c_flags_cond = _expected_condition_flags(
        temp_delta_c=cond.temp_delta_c,
        max_temp_c=cond.max_temp_c,
        min_start_temp_c=cond.min_start_temp_c,
        clock_asymmetry_pct=cond.clock_asymmetry_pct,
        order_drift_pct=cond.order_drift_pct,
        throttled_events_total=cond.throttled_events_total,
        policy=policy,
    )
    if validated_flags != expected_c_flags or validated_flags != expected_c_flags_cond:
        raise ValueError(
            f"Condition {cond.condition_id!r} flags {validated_flags!r} do not match "
            f"policy-evaluated flags {expected_c_flags!r}"
        )
    if cond.policy != policy:
        raise ValueError(f"Condition {cond.condition_id!r} policy does not match suite policy")
    expected_status: ConditionStatus = "CONFOUNDED" if validated_flags else "VALID"
    if status != expected_status:
        raise ValueError(
            f"Condition {cond.condition_id!r} condition_status={status!r} "
            f"inconsistent with flags={validated_flags!r}"
        )
    return expected


@dataclass(frozen=True, slots=True)
class AbbaSuiteAudit:
    """Suite-level fail-closed ABBA thermal-balance and clock-throttle audit verdict."""

    arm_a_name: str | None
    arm_b_name: str | None
    policy: AbbaAuditPolicy
    condition_audits: tuple[AbbaConditionAudit, ...]
    verdict: SuiteVerdict
    admissible: bool
    valid_conditions: int
    confounded_conditions: int
    max_observed_temp_c: float | None
    max_pair_temp_delta_c: float | None
    max_clock_asymmetry_pct: float | None
    max_order_drift_pct: float | None
    clock_advantage_arm_a_count: int
    clock_advantage_arm_b_count: int
    flags: tuple[AuditFlag, ...]

    def __post_init__(self) -> None:
        policy_obj: Any = self.policy
        if not isinstance(policy_obj, AbbaAuditPolicy):
            raise ValueError(f"policy must be an AbbaAuditPolicy, got {type(policy_obj).__name__}")
        policy = policy_obj

        conds_raw: Any = self.condition_audits
        if not isinstance(conds_raw, tuple):
            raise ValueError(
                "condition_audits must be a tuple of AbbaConditionAudit, "
                f"got {type(conds_raw).__name__}"
            )
        seen_ids: set[str] = set()
        conds: list[AbbaConditionAudit] = []
        for idx, item in enumerate(conds_raw):
            if not isinstance(item, AbbaConditionAudit):
                raise ValueError(
                    f"condition_audits[{idx}] must be an AbbaConditionAudit, "
                    f"got {type(item).__name__}"
                )
            if item.condition_id in seen_ids:
                raise ValueError(
                    f"condition_audits contains duplicate condition_id {item.condition_id!r}"
                )
            seen_ids.add(item.condition_id)
            conds.append(item)

        expected_metrics: list[_ConditionMetrics] = []
        if not conds:
            if self.arm_a_name is not None or self.arm_b_name is not None:
                raise ValueError(
                    "arm_a_name and arm_b_name must be None when condition_audits is empty"
                )
            arm_a: str | None = None
            arm_b: str | None = None
        else:
            arm_a = _require_nonempty_str(self.arm_a_name, "arm_a_name")
            arm_b = _require_nonempty_str(self.arm_b_name, "arm_b_name")
            if arm_a == arm_b:
                raise ValueError(f"arm_a_name and arm_b_name must be distinct, got {arm_a!r}")
            for cond in conds:
                if cond.arm_a_name != arm_a or cond.arm_b_name != arm_b:
                    raise ValueError(
                        f"Condition {cond.condition_id!r} arm names "
                        f"({cond.arm_a_name!r}, {cond.arm_b_name!r}) do not match suite "
                        f"({arm_a!r}, {arm_b!r})"
                    )
                expected_metrics.append(_verify_condition_for_suite(cond, policy=policy))

        valid_cnt = _require_strict_int(self.valid_conditions, "valid_conditions")
        confounded_cnt = _require_strict_int(self.confounded_conditions, "confounded_conditions")
        expected_valid = sum(1 for c in conds if c.condition_status == "VALID")
        expected_confounded = sum(1 for c in conds if c.condition_status == "CONFOUNDED")
        if valid_cnt != expected_valid:
            raise ValueError(
                f"valid_conditions ({valid_cnt}) does not match condition_audits ({expected_valid})"
            )
        if confounded_cnt != expected_confounded:
            raise ValueError(
                f"confounded_conditions ({confounded_cnt}) does not match "
                f"condition_audits ({expected_confounded})"
            )

        adv_a = _require_strict_int(self.clock_advantage_arm_a_count, "clock_advantage_arm_a_count")
        adv_b = _require_strict_int(self.clock_advantage_arm_b_count, "clock_advantage_arm_b_count")
        expected_adv_a = sum(
            1 for m in expected_metrics if m.arm_a_sm_clock_mhz > m.arm_b_sm_clock_mhz
        )
        expected_adv_b = sum(
            1 for m in expected_metrics if m.arm_b_sm_clock_mhz > m.arm_a_sm_clock_mhz
        )
        if adv_a != expected_adv_a:
            raise ValueError(
                f"clock_advantage_arm_a_count ({adv_a}) does not match "
                f"condition_audits ({expected_adv_a})"
            )
        if adv_b != expected_adv_b:
            raise ValueError(
                f"clock_advantage_arm_b_count ({adv_b}) does not match "
                f"condition_audits ({expected_adv_b})"
            )

        expected_max_temp: float | None = max(
            (m.max_temp_c for m in expected_metrics), default=None
        )
        expected_max_delta: float | None = max(
            (m.temp_delta_c for m in expected_metrics), default=None
        )
        expected_max_clk: float | None = max(
            (m.clock_asymmetry_pct for m in expected_metrics), default=None
        )
        drift_vals = [m.order_drift_pct for m in expected_metrics if m.order_drift_pct is not None]
        expected_max_drift: float | None = max(drift_vals) if drift_vals else None

        max_temp = _validate_opt_summary_float(
            self.max_observed_temp_c,
            expected_max_temp,
            "max_observed_temp_c",
            min_exclusive=_ABSOLUTE_ZERO_C,
        )
        max_delta = _validate_opt_summary_float(
            self.max_pair_temp_delta_c,
            expected_max_delta,
            "max_pair_temp_delta_c",
            non_negative=True,
        )
        max_clk = _validate_opt_summary_float(
            self.max_clock_asymmetry_pct,
            expected_max_clk,
            "max_clock_asymmetry_pct",
            non_negative=True,
            max_inclusive=200.0,
        )
        max_drift = _validate_opt_summary_float(
            self.max_order_drift_pct,
            expected_max_drift,
            "max_order_drift_pct",
            non_negative=True,
            max_inclusive=200.0,
        )

        expected_suite_flags: set[AuditFlag] = set()
        for cond in conds:
            expected_suite_flags.update(cond.flags)
        n_conds = len(conds)
        if n_conds < policy.min_paired_conditions:
            expected_suite_flags.add("INSUFFICIENT_PAIRS")
        if n_conds >= policy.systematic_clock_skew_min_conditions and _meets_skew_ratio(
            max(expected_adv_a, expected_adv_b), n_conds, policy.systematic_clock_skew_ratio
        ):
            expected_suite_flags.add("SYSTEMATIC_CLOCK_SKEW")
        expected_flags_tuple = tuple(sorted(expected_suite_flags))

        validated_flags = _require_flag_tuple(self.flags, allowed=CANONICAL_FLAGS, name="flags")
        if validated_flags != expected_flags_tuple:
            raise ValueError(
                f"suite flags {validated_flags!r} do not match "
                f"policy-evaluated flags {expected_flags_tuple!r}"
            )

        has_confounder = expected_confounded > 0 or any(
            flag != "INSUFFICIENT_PAIRS" for flag in validated_flags
        )
        has_insufficient = "INSUFFICIENT_PAIRS" in validated_flags
        expected_verdict: SuiteVerdict
        if has_confounder:
            expected_verdict = "CONFOUNDED_HOLD"
        elif has_insufficient:
            expected_verdict = "INSUFFICIENT_DATA"
        else:
            expected_verdict = "VALID_COMPARISON"

        expected_admissible = (
            expected_verdict == "VALID_COMPARISON"
            and expected_confounded == 0
            and len(validated_flags) == 0
            and n_conds >= policy.min_paired_conditions
        )

        verdict = _require_suite_verdict(self.verdict, "verdict")
        admissible = _require_strict_bool(self.admissible, "admissible")
        if verdict != expected_verdict:
            raise ValueError(
                f"verdict={verdict!r} inconsistent with suite state "
                f"(expected {expected_verdict!r}, flags={validated_flags!r})"
            )
        if admissible is not expected_admissible:
            raise ValueError(
                f"admissible={admissible!r} inconsistent with verdict={verdict!r}, "
                f"confounded_conditions={expected_confounded}, flags={validated_flags!r}"
            )

        object.__setattr__(self, "arm_a_name", arm_a)
        object.__setattr__(self, "arm_b_name", arm_b)
        object.__setattr__(self, "condition_audits", tuple(conds))
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "admissible", admissible)
        object.__setattr__(self, "valid_conditions", valid_cnt)
        object.__setattr__(self, "confounded_conditions", confounded_cnt)
        object.__setattr__(self, "max_observed_temp_c", max_temp)
        object.__setattr__(self, "max_pair_temp_delta_c", max_delta)
        object.__setattr__(self, "max_clock_asymmetry_pct", max_clk)
        object.__setattr__(self, "max_order_drift_pct", max_drift)
        object.__setattr__(self, "clock_advantage_arm_a_count", adv_a)
        object.__setattr__(self, "clock_advantage_arm_b_count", adv_b)
        object.__setattr__(self, "flags", validated_flags)

    @property
    def total_conditions(self) -> int:
        """Total number of audited paired conditions."""
        return len(self.condition_audits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_a_name": self.arm_a_name,
            "arm_b_name": self.arm_b_name,
            "policy": self.policy.to_dict(),
            "verdict": self.verdict,
            "admissible": self.admissible,
            "total_conditions": self.total_conditions,
            "valid_conditions": self.valid_conditions,
            "confounded_conditions": self.confounded_conditions,
            "max_observed_temp_c": self.max_observed_temp_c,
            "max_pair_temp_delta_c": self.max_pair_temp_delta_c,
            "max_clock_asymmetry_pct": self.max_clock_asymmetry_pct,
            "max_order_drift_pct": self.max_order_drift_pct,
            "clock_advantage_arm_a_count": self.clock_advantage_arm_a_count,
            "clock_advantage_arm_b_count": self.clock_advantage_arm_b_count,
            "flags": list(self.flags),
            "condition_audits": [c.to_dict() for c in self.condition_audits],
        }


def _validate_opt_summary_float(
    actual: Any,
    expected: float | None,
    name: str,
    *,
    non_negative: bool = False,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
) -> float | None:
    if expected is None:
        if actual is not None:
            raise ValueError(f"{name} must be None when unavailable, got {actual!r}")
        return None
    if actual is None:
        raise ValueError(f"{name} must not be None (expected {expected!r})")
    fval = _require_finite_float(actual, name)
    if non_negative and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    if min_exclusive is not None and fval <= min_exclusive:
        raise ValueError(f"{name} must be > {min_exclusive!r}, got {fval!r}")
    if max_inclusive is not None and fval > max_inclusive:
        raise ValueError(f"{name} must be <= {max_inclusive!r}, got {fval!r}")
    if not math.isclose(fval, expected, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(f"{name} ({fval!r}) does not match condition_audits ({expected!r})")
    return 0.0 if fval == 0.0 else fval


def _validate_sample_sequence(samples: Any) -> tuple[AbbaArmSample, ...]:
    if isinstance(samples, (str, bytes, bytearray)) or not isinstance(samples, Sequence):
        raise ValueError("samples must be a sequence of AbbaArmSample instances")
    out: list[AbbaArmSample] = []
    for idx, item in enumerate(samples):
        if not isinstance(item, AbbaArmSample):
            raise ValueError(f"samples[{idx}] must be an AbbaArmSample, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


def _resolve_policy(policy: Any) -> AbbaAuditPolicy:
    if policy is None:
        return AbbaAuditPolicy()
    if not isinstance(policy, AbbaAuditPolicy):
        raise ValueError(f"policy must be an AbbaAuditPolicy or None, got {type(policy).__name__}")
    return policy


def audit_abba_condition(
    samples: Sequence[AbbaArmSample],
    *,
    policy: AbbaAuditPolicy | None = None,
) -> AbbaConditionAudit:
    """Audit one complete paired AB (2 samples) or 4-phase ABBA (4 samples) condition."""
    eff_policy = _resolve_policy(policy)
    validated = _validate_sample_sequence(samples)
    metrics = _compute_condition_metrics(validated)

    flags = _expected_condition_flags(
        temp_delta_c=metrics.temp_delta_c,
        max_temp_c=metrics.max_temp_c,
        min_start_temp_c=metrics.min_start_temp_c,
        clock_asymmetry_pct=metrics.clock_asymmetry_pct,
        order_drift_pct=metrics.order_drift_pct,
        throttled_events_total=metrics.throttled_events_total,
        policy=eff_policy,
    )
    condition_status: ConditionStatus = "CONFOUNDED" if flags else "VALID"

    return AbbaConditionAudit(
        condition_id=metrics.condition_id,
        arm_a_name=metrics.arm_a_name,
        arm_b_name=metrics.arm_b_name,
        phase_mode=metrics.phase_mode,
        arm_a_latency_ms=metrics.arm_a_latency_ms,
        arm_b_latency_ms=metrics.arm_b_latency_ms,
        speedup_ratio=metrics.speedup_ratio,
        arm_a_temp_c_mean=metrics.arm_a_temp_c_mean,
        arm_b_temp_c_mean=metrics.arm_b_temp_c_mean,
        temp_delta_c=metrics.temp_delta_c,
        min_start_temp_c=metrics.min_start_temp_c,
        max_temp_c=metrics.max_temp_c,
        arm_a_sm_clock_mhz=metrics.arm_a_sm_clock_mhz,
        arm_b_sm_clock_mhz=metrics.arm_b_sm_clock_mhz,
        clock_asymmetry_pct=metrics.clock_asymmetry_pct,
        order_drift_pct=metrics.order_drift_pct,
        arm_a_power_w_mean=metrics.arm_a_power_w_mean,
        arm_b_power_w_mean=metrics.arm_b_power_w_mean,
        throttled_events_total=metrics.throttled_events_total,
        flags=flags,
        condition_status=condition_status,
        samples=metrics.canonical_samples,
        policy=eff_policy,
    )


def audit_abba_suite(
    samples: Sequence[AbbaArmSample],
    *,
    policy: AbbaAuditPolicy | None = None,
) -> AbbaSuiteAudit:
    """Audit a paired AB / 4-phase ABBA benchmark sweep with fail-closed admissibility."""
    eff_policy = _resolve_policy(policy)
    validated = _validate_sample_sequence(samples)

    grouped: dict[str, list[AbbaArmSample]] = {}
    for sample in validated:
        grouped.setdefault(sample.condition_id, []).append(sample)

    condition_audits: list[AbbaConditionAudit] = []
    suite_arm_a: str | None = None
    suite_arm_b: str | None = None
    for cond_samples in grouped.values():
        cond_audit = audit_abba_condition(cond_samples, policy=eff_policy)
        if suite_arm_a is None:
            suite_arm_a = cond_audit.arm_a_name
            suite_arm_b = cond_audit.arm_b_name
        elif cond_audit.arm_a_name != suite_arm_a or cond_audit.arm_b_name != suite_arm_b:
            raise ValueError(
                f"Condition {cond_audit.condition_id!r} arm names "
                f"({cond_audit.arm_a_name!r}, {cond_audit.arm_b_name!r}) do not match "
                f"preceding conditions ({suite_arm_a!r}, {suite_arm_b!r})"
            )
        condition_audits.append(cond_audit)

    valid_conditions = sum(1 for c in condition_audits if c.condition_status == "VALID")
    confounded_conditions = sum(1 for c in condition_audits if c.condition_status == "CONFOUNDED")
    adv_a = sum(1 for c in condition_audits if c.arm_a_sm_clock_mhz > c.arm_b_sm_clock_mhz)
    adv_b = sum(1 for c in condition_audits if c.arm_b_sm_clock_mhz > c.arm_a_sm_clock_mhz)

    max_observed_temp_c = max((c.max_temp_c for c in condition_audits), default=None)
    max_pair_temp_delta_c = max((c.temp_delta_c for c in condition_audits), default=None)
    max_clock_asymmetry_pct = max((c.clock_asymmetry_pct for c in condition_audits), default=None)
    drift_vals = [c.order_drift_pct for c in condition_audits if c.order_drift_pct is not None]
    max_order_drift_pct = max(drift_vals) if drift_vals else None

    suite_flags_set: set[AuditFlag] = set()
    for cond in condition_audits:
        suite_flags_set.update(cond.flags)

    n_conds = len(condition_audits)
    if n_conds < eff_policy.min_paired_conditions:
        suite_flags_set.add("INSUFFICIENT_PAIRS")
    if n_conds >= eff_policy.systematic_clock_skew_min_conditions and _meets_skew_ratio(
        max(adv_a, adv_b), n_conds, eff_policy.systematic_clock_skew_ratio
    ):
        suite_flags_set.add("SYSTEMATIC_CLOCK_SKEW")

    flags = tuple(sorted(suite_flags_set))
    has_confounder = confounded_conditions > 0 or any(f != "INSUFFICIENT_PAIRS" for f in flags)
    verdict: SuiteVerdict
    if has_confounder:
        verdict = "CONFOUNDED_HOLD"
    elif "INSUFFICIENT_PAIRS" in flags:
        verdict = "INSUFFICIENT_DATA"
    else:
        verdict = "VALID_COMPARISON"

    admissible = verdict == "VALID_COMPARISON" and confounded_conditions == 0 and len(flags) == 0

    return AbbaSuiteAudit(
        arm_a_name=suite_arm_a,
        arm_b_name=suite_arm_b,
        policy=eff_policy,
        condition_audits=tuple(condition_audits),
        verdict=verdict,
        admissible=admissible,
        valid_conditions=valid_conditions,
        confounded_conditions=confounded_conditions,
        max_observed_temp_c=max_observed_temp_c,
        max_pair_temp_delta_c=max_pair_temp_delta_c,
        max_clock_asymmetry_pct=max_clock_asymmetry_pct,
        max_order_drift_pct=max_order_drift_pct,
        clock_advantage_arm_a_count=adv_a,
        clock_advantage_arm_b_count=adv_b,
        flags=flags,
    )


def audit_abba_mapping(
    raw: Mapping[str, Any],
    *,
    policy: AbbaAuditPolicy | None = None,
    max_pair_temp_delta_c: float | None = None,
    max_temp_c: float | None = None,
    max_clock_asymmetry_pct: float | None = None,
    max_order_drift_pct: float | None = None,
    require_burn_in_temp_c: float | None = None,
    min_paired_conditions: int | None = None,
) -> AbbaSuiteAudit:
    """Validate a JSON object mapping ``{"samples": [...], "policy": {...}}`` and audit it."""
    mapping = _require_mapping(raw, "ABBA audit input JSON")
    unknown = sorted(str(k) for k in mapping if k not in _ALLOWED_SPEC_KEYS)
    if unknown:
        raise ValueError(f"ABBA audit input contains unknown key(s): {unknown}")
    if "samples" not in mapping:
        raise ValueError("ABBA audit input JSON must contain 'samples'")

    raw_samples = mapping["samples"]
    if not isinstance(raw_samples, list):
        raise ValueError("'samples' must be a JSON array")
    samples = [
        AbbaArmSample.from_mapping(item, context=f"samples[{idx}]")
        for idx, item in enumerate(raw_samples)
    ]

    explicit_policy = None if policy is None else _resolve_policy(policy)
    embedded_policy: AbbaAuditPolicy | None = None
    if "policy" in mapping and mapping["policy"] is not None:
        embedded_policy = AbbaAuditPolicy.from_mapping(mapping["policy"], context="policy")

    if explicit_policy is not None:
        base_policy = explicit_policy
    elif embedded_policy is not None:
        base_policy = embedded_policy
    else:
        base_policy = AbbaAuditPolicy()

    eff_policy = AbbaAuditPolicy(
        max_pair_temp_delta_c=(
            base_policy.max_pair_temp_delta_c
            if max_pair_temp_delta_c is None
            else max_pair_temp_delta_c
        ),
        max_temp_c=base_policy.max_temp_c if max_temp_c is None else max_temp_c,
        max_clock_asymmetry_pct=(
            base_policy.max_clock_asymmetry_pct
            if max_clock_asymmetry_pct is None
            else max_clock_asymmetry_pct
        ),
        max_order_drift_pct=(
            base_policy.max_order_drift_pct if max_order_drift_pct is None else max_order_drift_pct
        ),
        require_burn_in_temp_c=(
            base_policy.require_burn_in_temp_c
            if require_burn_in_temp_c is None
            else require_burn_in_temp_c
        ),
        min_paired_conditions=(
            base_policy.min_paired_conditions
            if min_paired_conditions is None
            else min_paired_conditions
        ),
        systematic_clock_skew_min_conditions=base_policy.systematic_clock_skew_min_conditions,
        systematic_clock_skew_ratio=base_policy.systematic_clock_skew_ratio,
    )
    return audit_abba_suite(samples, policy=eff_policy)


def audit_abba_file(
    path: Path | str,
    *,
    policy: AbbaAuditPolicy | None = None,
    max_pair_temp_delta_c: float | None = None,
    max_temp_c: float | None = None,
    max_clock_asymmetry_pct: float | None = None,
    max_order_drift_pct: float | None = None,
    require_burn_in_temp_c: float | None = None,
    min_paired_conditions: int | None = None,
) -> AbbaSuiteAudit:
    """Load a strict RFC 8259 ABBA audit JSON spec and run :func:`audit_abba_suite`."""
    raw = load_json_strict(path)
    return audit_abba_mapping(
        raw,
        policy=policy,
        max_pair_temp_delta_c=max_pair_temp_delta_c,
        max_temp_c=max_temp_c,
        max_clock_asymmetry_pct=max_clock_asymmetry_pct,
        max_order_drift_pct=max_order_drift_pct,
        require_burn_in_temp_c=require_burn_in_temp_c,
        min_paired_conditions=min_paired_conditions,
    )


__all__ = [
    "CANONICAL_FLAGS",
    "CONDITION_FLAGS",
    "SUITE_ONLY_FLAGS",
    "AbbaArmSample",
    "AbbaAuditPolicy",
    "AbbaConditionAudit",
    "AbbaSuiteAudit",
    "AuditFlag",
    "ConditionStatus",
    "OrderTag",
    "PhaseMode",
    "SuiteVerdict",
    "audit_abba_condition",
    "audit_abba_file",
    "audit_abba_mapping",
    "audit_abba_suite",
]
