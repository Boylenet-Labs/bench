"""Tests for pure-stdlib paired AB / 4-phase ABBA thermal and clock audit gate."""

from __future__ import annotations

import ast
import dataclasses
import decimal
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

import boylenet_bench
from boylenet_bench import abba_audit
from boylenet_bench.abba_audit import (
    AbbaArmSample,
    AbbaAuditPolicy,
    AbbaConditionAudit,
    AbbaSuiteAudit,
    OrderTag,
    audit_abba_condition,
    audit_abba_file,
    audit_abba_mapping,
    audit_abba_suite,
)
from boylenet_bench.cli import main
from boylenet_bench.opsec import scan_paths
from boylenet_bench.receipts import (
    dump_json_strict,
    dumps_json_strict,
    load_json_strict,
    loads_json_strict,
)
from boylenet_bench.replay import EXIT_ERROR, EXIT_OK, EXIT_THERMAL_REJECT

REPO_ROOT = Path(__file__).resolve().parent.parent
ABBA_SRC = REPO_ROOT / "src" / "boylenet_bench" / "abba_audit.py"
SAMPLE_EXAMPLE = REPO_ROOT / "examples" / "sample_abba_audit.json"
SYNTHETIC_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "abba" / "synthetic_abba_sweeps.json"


def _make_sample(
    condition_id: str = "c1",
    arm_name: str = "arm_a",
    order_tag: OrderTag = "A1",
    *,
    latency_ms: float = 20.0,
    temp_c_start: float = 70.0,
    temp_c_end: float = 71.0,
    temp_c_max: float = 71.5,
    sm_clock_mhz_mean: float = 1455.0,
    power_w_mean: float | None = 68.5,
    throttled_events: int = 0,
) -> AbbaArmSample:
    return AbbaArmSample(
        condition_id=condition_id,
        arm_name=arm_name,
        order_tag=order_tag,
        latency_ms=latency_ms,
        temp_c_start=temp_c_start,
        temp_c_end=temp_c_end,
        temp_c_max=temp_c_max,
        sm_clock_mhz_mean=sm_clock_mhz_mean,
        power_w_mean=power_w_mean,
        throttled_events=throttled_events,
    )


def _make_clean_abba(
    condition_id: str,
    *,
    arm_a: str = "candidate",
    arm_b: str = "baseline",
    a1_lat: float = 20.0,
    a2_lat: float = 20.2,
    b1_lat: float = 24.0,
    b2_lat: float = 24.2,
    clk_a: float = 1455.0,
    clk_b: float = 1455.0,
    temp_a: float = 71.0,
    temp_b: float = 71.2,
    throttled_b: int = 0,
) -> list[AbbaArmSample]:
    return [
        _make_sample(
            condition_id,
            arm_a,
            "A1",
            latency_ms=a1_lat,
            temp_c_start=temp_a - 0.5,
            temp_c_end=temp_a + 0.5,
            temp_c_max=temp_a + 0.8,
            sm_clock_mhz_mean=clk_a,
        ),
        _make_sample(
            condition_id,
            arm_b,
            "B1",
            latency_ms=b1_lat,
            temp_c_start=temp_b - 0.5,
            temp_c_end=temp_b + 0.5,
            temp_c_max=temp_b + 0.8,
            sm_clock_mhz_mean=clk_b,
            throttled_events=throttled_b,
        ),
        _make_sample(
            condition_id,
            arm_b,
            "B2",
            latency_ms=b2_lat,
            temp_c_start=temp_b - 0.5,
            temp_c_end=temp_b + 0.5,
            temp_c_max=temp_b + 0.8,
            sm_clock_mhz_mean=clk_b,
        ),
        _make_sample(
            condition_id,
            arm_a,
            "A2",
            latency_ms=a2_lat,
            temp_c_start=temp_a - 0.5,
            temp_c_end=temp_a + 0.5,
            temp_c_max=temp_a + 0.8,
            sm_clock_mhz_mean=clk_a,
        ),
    ]


def test_public_exports_and_ast_zero_asserts_pure_stdlib_opsec() -> None:
    assert boylenet_bench.AbbaArmSample is abba_audit.AbbaArmSample
    assert boylenet_bench.AbbaAuditPolicy is abba_audit.AbbaAuditPolicy
    assert boylenet_bench.AbbaConditionAudit is abba_audit.AbbaConditionAudit
    assert boylenet_bench.AbbaSuiteAudit is abba_audit.AbbaSuiteAudit
    assert boylenet_bench.audit_abba_condition is abba_audit.audit_abba_condition
    assert boylenet_bench.audit_abba_suite is abba_audit.audit_abba_suite
    assert boylenet_bench.audit_abba_mapping is abba_audit.audit_abba_mapping
    assert boylenet_bench.audit_abba_file is abba_audit.audit_abba_file

    tree = ast.parse(ABBA_SRC.read_text(encoding="utf-8"), filename=str(ABBA_SRC))
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], "abba_audit.py must contain zero bare assert statements (-O safety)"

    forbidden_hardware_or_io = {
        "subprocess",
        "socket",
        "urllib",
        "http",
        "ctypes",
        "os",
        "shutil",
        "pynvml",
        "nvidia_smi",
    }
    allowed_roots = sys.stdlib_module_names | {"__future__", "boylenet_bench"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root in allowed_roots
                assert root not in forbidden_hardware_or_io
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            assert root in allowed_roots
            assert root not in forbidden_hardware_or_io

    assert scan_paths([ABBA_SRC, SAMPLE_EXAMPLE, SYNTHETIC_FIXTURE]) == []


def test_sample_normalization_roundtrip_and_invalid_rejections() -> None:
    sample = AbbaArmSample(
        condition_id="  cond_01  ",
        arm_name="  fused  ",
        order_tag="A1",
        latency_ms=10,
        temp_c_start=65,
        temp_c_end=67,
        temp_c_max=68,
        sm_clock_mhz_mean=1440,
        power_w_mean=None,
        throttled_events=0,
    )
    assert sample.condition_id == "cond_01"
    assert sample.arm_name == "fused"
    assert isinstance(sample.latency_ms, float)
    assert isinstance(sample.sm_clock_mhz_mean, float)
    assert sample.power_w_mean is None
    assert loads_json_strict(dumps_json_strict(sample.to_dict())) == sample.to_dict()
    assert AbbaArmSample.from_mapping(sample.to_dict()) == sample


@pytest.mark.parametrize(
    "kwargs",
    [
        {"condition_id": ""},
        {"condition_id": "   "},
        {"condition_id": 123},
        {"arm_name": ""},
        {"arm_name": "  "},
        {"order_tag": "a1"},
        {"order_tag": "C1"},
        {"order_tag": 1},
        {"latency_ms": 0.0},
        {"latency_ms": -0.0},
        {"latency_ms": -1.5},
        {"latency_ms": float("nan")},
        {"latency_ms": float("inf")},
        {"latency_ms": float("-inf")},
        {"latency_ms": True},
        {"latency_ms": False},
        {"temp_c_start": float("nan")},
        {"temp_c_start": float("inf")},
        {"temp_c_start": True},
        {"temp_c_start": -273.15},
        {"temp_c_end": float("nan")},
        {"temp_c_end": -300.0},
        {"temp_c_max": 70.9},  # < temp_c_end (71.0)
        {"temp_c_start": 72.0, "temp_c_max": 71.5},  # < temp_c_start
        {"temp_c_max": float("inf")},
        {"temp_c_max": False},
        {"sm_clock_mhz_mean": 0.0},
        {"sm_clock_mhz_mean": -100.0},
        {"sm_clock_mhz_mean": float("nan")},
        {"sm_clock_mhz_mean": float("inf")},
        {"sm_clock_mhz_mean": True},
        {"power_w_mean": 0.0},
        {"power_w_mean": -5.0},
        {"power_w_mean": float("nan")},
        {"power_w_mean": float("inf")},
        {"power_w_mean": True},
        {"throttled_events": -1},
        {"throttled_events": True},
        {"throttled_events": False},
        {"throttled_events": 1.0},
    ],
)
def test_abba_arm_sample_rejects_invalid_and_replace_forgery(kwargs: dict[str, Any]) -> None:
    base = _make_sample()
    with pytest.raises(ValueError):
        dataclasses.replace(base, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_pair_temp_delta_c": -0.1},
        {"max_pair_temp_delta_c": float("nan")},
        {"max_pair_temp_delta_c": float("inf")},
        {"max_pair_temp_delta_c": True},
        {"max_temp_c": 0.0},
        {"max_temp_c": -10.0},
        {"max_temp_c": float("nan")},
        {"max_temp_c": False},
        {"max_clock_asymmetry_pct": -0.1},
        {"max_clock_asymmetry_pct": 200.0},
        {"max_clock_asymmetry_pct": float("nan")},
        {"max_clock_asymmetry_pct": True},
        {"max_order_drift_pct": -1.0},
        {"max_order_drift_pct": 200.0},
        {"max_order_drift_pct": float("inf")},
        {"require_burn_in_temp_c": 82.0},  # == max_temp_c
        {"require_burn_in_temp_c": 90.0},  # > max_temp_c
        {"require_burn_in_temp_c": -273.15},
        {"require_burn_in_temp_c": float("nan")},
        {"require_burn_in_temp_c": True},
        {"min_paired_conditions": 0},
        {"min_paired_conditions": -2},
        {"min_paired_conditions": True},
        {"min_paired_conditions": 1.0},
        {"systematic_clock_skew_min_conditions": 1},
        {"systematic_clock_skew_min_conditions": True},
        {"systematic_clock_skew_ratio": 0.5},
        {"systematic_clock_skew_ratio": 1.01},
        {"systematic_clock_skew_ratio": float("nan")},
        {"systematic_clock_skew_ratio": True},
    ],
)
def test_abba_audit_policy_rejects_invalid_and_replace_forgery(kwargs: dict[str, Any]) -> None:
    base = AbbaAuditPolicy()
    with pytest.raises(ValueError):
        dataclasses.replace(base, **kwargs)


def test_abba_condition_and_ab_mode_analytical_identities() -> None:
    # 4-phase ABBA clean condition.
    samples_abba = _make_clean_abba(
        "cond_abba",
        a1_lat=19.8,
        a2_lat=20.2,
        b1_lat=24.8,
        b2_lat=25.2,
        clk_a=1470.0,
        clk_b=1440.0,
        temp_a=71.0,
        temp_b=72.0,
    )
    cond = audit_abba_condition(samples_abba)
    assert cond.phase_mode == "ABBA"
    assert cond.condition_status == "VALID"
    assert cond.flags == ()
    assert math.isclose(cond.arm_a_latency_ms, 20.0, rel_tol=1e-12)
    assert math.isclose(cond.arm_b_latency_ms, 25.0, rel_tol=1e-12)
    assert math.isclose(cond.speedup_ratio, 1.25, rel_tol=1e-12)
    assert math.isclose(cond.temp_delta_c, 1.0, rel_tol=1e-12)
    expected_clk_asym = abs(1470.0 - 1440.0) / 1455.0 * 100.0
    assert math.isclose(cond.clock_asymmetry_pct, expected_clk_asym, rel_tol=1e-12)
    expected_drift = abs(20.2 - 19.8) / 20.0 * 100.0
    assert cond.order_drift_pct is not None
    assert math.isclose(cond.order_drift_pct, expected_drift, rel_tol=1e-12)
    assert loads_json_strict(dumps_json_strict(cond.to_dict())) == cond.to_dict()

    # 2-phase paired AB mode: order_drift_pct is None.
    samples_ab = [
        _make_sample("cond_ab", "candidate", "A", latency_ms=10.0, sm_clock_mhz_mean=1440.0),
        _make_sample("cond_ab", "baseline", "B", latency_ms=12.5, sm_clock_mhz_mean=1455.0),
    ]
    cond_ab = audit_abba_condition(samples_ab)
    assert cond_ab.phase_mode == "AB"
    assert cond_ab.order_drift_pct is None
    assert cond_ab.condition_status == "VALID"
    assert math.isclose(cond_ab.speedup_ratio, 1.25, rel_tol=1e-12)
    assert loads_json_strict(dumps_json_strict(cond_ab.to_dict())) == cond_ab.to_dict()

    # Partial power_w_mean in ABBA yields None (zero fabrication).
    partial_pwr = [
        dataclasses.replace(samples_abba[0], power_w_mean=None),
        samples_abba[1],
        samples_abba[2],
        samples_abba[3],
    ]
    cond_partial = audit_abba_condition(partial_pwr)
    assert cond_partial.arm_a_power_w_mean is None
    assert cond_partial.arm_b_power_w_mean == 68.5


def test_abba_catches_unburned_in_order_drift_despite_balanced_averages() -> None:
    # Monotonic thermal ramp across A1 -> B1 -> B2 -> A2 produces identical
    # ABBA arm averages (mean temp 65 C, mean latency 11 ms, 0% clock asym),
    # yet Arm A latency drifts 18.18% between A1 and A2.
    samples = [
        _make_sample(
            "ramp_c1",
            "candidate",
            "A1",
            latency_ms=10.0,
            temp_c_start=55.0,
            temp_c_end=60.0,
            temp_c_max=60.0,
            sm_clock_mhz_mean=1440.0,
        ),
        _make_sample(
            "ramp_c1",
            "baseline",
            "B1",
            latency_ms=10.8,
            temp_c_start=60.0,
            temp_c_end=65.0,
            temp_c_max=65.0,
            sm_clock_mhz_mean=1440.0,
        ),
        _make_sample(
            "ramp_c1",
            "baseline",
            "B2",
            latency_ms=11.2,
            temp_c_start=65.0,
            temp_c_end=70.0,
            temp_c_max=70.0,
            sm_clock_mhz_mean=1440.0,
        ),
        _make_sample(
            "ramp_c1",
            "candidate",
            "A2",
            latency_ms=12.0,
            temp_c_start=70.0,
            temp_c_end=75.0,
            temp_c_max=75.0,
            sm_clock_mhz_mean=1440.0,
        ),
    ]
    suite = audit_abba_suite(samples)
    cond = suite.condition_audits[0]
    assert cond.temp_delta_c == 0.0
    assert cond.clock_asymmetry_pct == 0.0
    assert cond.max_temp_c == 75.0
    assert cond.order_drift_pct is not None
    assert math.isclose(cond.order_drift_pct, 2.0 / 11.0 * 100.0, rel_tol=1e-12)
    assert cond.flags == ("ORDER_DRIFT_BIAS",)
    assert cond.condition_status == "CONFOUNDED"
    assert suite.verdict == "CONFOUNDED_HOLD"
    assert suite.admissible is False
    assert suite.flags == ("ORDER_DRIFT_BIAS",)

    # Also verify B1-vs-B2 drift alone triggers ORDER_DRIFT_BIAS when A1 == A2.
    b_drift = _make_clean_abba("b_drift", a1_lat=20.0, a2_lat=20.0, b1_lat=20.0, b2_lat=22.0)
    cond_b = audit_abba_condition(b_drift)
    assert cond_b.flags == ("ORDER_DRIFT_BIAS",)
    assert cond_b.condition_status == "CONFOUNDED"


def test_70w_gpu_thermal_throttle_confounder_and_exact_boundaries() -> None:
    # Arm B hits 82+ C ceiling, throttles, collapses SM clocks, and creates >2 C delta.
    throttled = _make_clean_abba(
        "throttled_c1",
        a1_lat=40.0,
        a2_lat=40.2,
        b1_lat=54.0,
        b2_lat=54.4,
        clk_a=1470.0,
        clk_b=1290.0,
        temp_a=74.0,
        temp_b=81.5,  # max = 82.3 >= 82.0, delta = 7.5 > 2.0
        throttled_b=3,
    )
    suite = audit_abba_suite(throttled)
    assert suite.verdict == "CONFOUNDED_HOLD"
    assert suite.admissible is False
    assert suite.flags == (
        "CLOCK_ASYMMETRY",
        "THERMAL_CEILING_BREACH",
        "THERMAL_IMBALANCE",
        "THROTTLE_EVENT",
    )
    assert suite.confounded_conditions == 1
    assert suite.valid_conditions == 0

    # Exact inclusive ceiling boundary (max_temp_c == 82.0 breaches).
    ceiling_eq = _make_clean_abba("ceil_eq", temp_a=81.2, temp_b=81.2)
    assert ceiling_eq[0].temp_c_max == 82.0
    assert audit_abba_condition(ceiling_eq).flags == ("THERMAL_CEILING_BREACH",)

    # Exact tolerance boundary passes (delta == 2.0, burn-in start == 65.0).
    policy = AbbaAuditPolicy(require_burn_in_temp_c=65.0)
    exact_ok = [
        _make_sample(
            "edge_ok", "candidate", "A", temp_c_start=65.0, temp_c_end=69.0, temp_c_max=70.0
        ),
        _make_sample(
            "edge_ok", "baseline", "B", temp_c_start=69.0, temp_c_end=69.0, temp_c_max=70.0
        ),
    ]
    cond_ok = audit_abba_condition(exact_ok, policy=policy)
    assert cond_ok.temp_delta_c == 2.0
    assert cond_ok.condition_status == "VALID"
    assert cond_ok.flags == ()

    # Starting 0.1 C below burn-in floor triggers BURN_IN_NOT_REACHED alone with balanced means.
    cold_start_only = [
        dataclasses.replace(exact_ok[0], temp_c_start=64.9, temp_c_end=69.1),
        exact_ok[1],
    ]
    cond_cold = audit_abba_condition(cold_start_only, policy=policy)
    assert cond_cold.temp_delta_c == 2.0
    assert cond_cold.flags == ("BURN_IN_NOT_REACHED",)
    assert cond_cold.condition_status == "CONFOUNDED"

    # Dropping start temp without compensating end temp breaches both burn-in and delta > 2.0 C.
    cold_and_imbalanced = [
        dataclasses.replace(exact_ok[0], temp_c_start=64.9),
        exact_ok[1],
    ]
    assert audit_abba_condition(cold_and_imbalanced, policy=policy).flags == (
        "BURN_IN_NOT_REACHED",
        "THERMAL_IMBALANCE",
    )


def test_systematic_clock_skew_and_insufficient_pairs_suite_rules() -> None:
    # Empty samples -> INSUFFICIENT_DATA with None peak telemetry.
    empty_suite = audit_abba_suite([])
    assert empty_suite.verdict == "INSUFFICIENT_DATA"
    assert empty_suite.admissible is False
    assert empty_suite.flags == ("INSUFFICIENT_PAIRS",)
    assert empty_suite.valid_conditions == 0
    assert empty_suite.confounded_conditions == 0
    assert empty_suite.max_observed_temp_c is None
    assert empty_suite.max_pair_temp_delta_c is None
    assert empty_suite.max_clock_asymmetry_pct is None
    assert empty_suite.max_order_drift_pct is None
    assert empty_suite.arm_a_name is None
    assert empty_suite.arm_b_name is None
    assert loads_json_strict(dumps_json_strict(empty_suite.to_dict())) == empty_suite.to_dict()

    # 2 clean conditions with min_paired_conditions=4 -> INSUFFICIENT_DATA.
    two_clean = _make_clean_abba("c1") + _make_clean_abba("c2")
    insuff = audit_abba_suite(two_clean, policy=AbbaAuditPolicy(min_paired_conditions=4))
    assert insuff.verdict == "INSUFFICIENT_DATA"
    assert insuff.admissible is False
    assert insuff.flags == ("INSUFFICIENT_PAIRS",)
    assert insuff.valid_conditions == 2

    # 2 conditions (< 4) with 1 confounded -> CONFOUNDED_HOLD AND INSUFFICIENT_PAIRS in flags.
    two_mixed = _make_clean_abba("c1") + _make_clean_abba("c2", throttled_b=1)
    both_bad = audit_abba_suite(two_mixed, policy=AbbaAuditPolicy(min_paired_conditions=4))
    assert both_bad.verdict == "CONFOUNDED_HOLD"
    assert both_bad.admissible is False
    assert both_bad.flags == ("INSUFFICIENT_PAIRS", "THROTTLE_EVENT")

    # 8 conditions, each individually clean (2.1% clock asym <= 5%), 6/8 Arm A higher (75%).
    skew_6_of_8: list[AbbaArmSample] = []
    for idx in range(8):
        clk_a, clk_b = (1440.0, 1410.0) if idx < 6 else (1410.0, 1440.0)
        skew_6_of_8.extend(_make_clean_abba(f"c{idx}", clk_a=clk_a, clk_b=clk_b))
    skew_suite = audit_abba_suite(skew_6_of_8)
    assert skew_suite.valid_conditions == 8
    assert skew_suite.confounded_conditions == 0
    assert skew_suite.clock_advantage_arm_a_count == 6
    assert skew_suite.clock_advantage_arm_b_count == 2
    assert skew_suite.flags == ("SYSTEMATIC_CLOCK_SKEW",)
    assert skew_suite.verdict == "CONFOUNDED_HOLD"
    assert skew_suite.admissible is False

    # 5/8 Arm A higher (62.5% < 75%) -> VALID_COMPARISON.
    ok_5_of_8: list[AbbaArmSample] = []
    for idx in range(8):
        clk_a, clk_b = (1440.0, 1410.0) if idx < 5 else (1410.0, 1440.0)
        ok_5_of_8.extend(_make_clean_abba(f"c{idx}", clk_a=clk_a, clk_b=clk_b))
    ok_suite = audit_abba_suite(ok_5_of_8)
    assert ok_suite.verdict == "VALID_COMPARISON"
    assert ok_suite.admissible is True
    assert ok_suite.flags == ()

    # 7/7 Arm A higher (n=7 < 8) -> VALID_COMPARISON.
    ok_7_of_7: list[AbbaArmSample] = []
    for idx in range(7):
        ok_7_of_7.extend(_make_clean_abba(f"c{idx}", clk_a=1440.0, clk_b=1410.0))
    ok_n7 = audit_abba_suite(ok_7_of_7)
    assert ok_n7.verdict == "VALID_COMPARISON"
    assert ok_n7.admissible is True

    # 7/8 Arm B higher -> SYSTEMATIC_CLOCK_SKEW catches Arm B directional bias too.
    skew_b: list[AbbaArmSample] = []
    for idx in range(8):
        clk_a, clk_b = (1410.0, 1440.0) if idx < 7 else (1440.0, 1410.0)
        skew_b.extend(_make_clean_abba(f"c{idx}", clk_a=clk_a, clk_b=clk_b))
    skew_b_suite = audit_abba_suite(skew_b)
    assert skew_b_suite.verdict == "CONFOUNDED_HOLD"
    assert skew_b_suite.admissible is False
    assert skew_b_suite.flags == ("SYSTEMATIC_CLOCK_SKEW",)
    assert skew_b_suite.clock_advantage_arm_b_count == 7

    # 8/8 tied clocks -> VALID_COMPARISON (adv_a == 0, adv_b == 0).
    tied_8: list[AbbaArmSample] = []
    for idx in range(8):
        tied_8.extend(_make_clean_abba(f"c{idx}", clk_a=1440.0, clk_b=1440.0))
    tied_suite = audit_abba_suite(tied_8)
    assert tied_suite.verdict == "VALID_COMPARISON"
    assert tied_suite.admissible is True
    assert tied_suite.clock_advantage_arm_a_count == 0
    assert tied_suite.clock_advantage_arm_b_count == 0


def test_malformed_pairing_duplicate_and_overflow_rejections() -> None:
    clean = _make_clean_abba("c1")

    # Duplicate (condition_id, order_tag) including whitespace-normalized duplicate.
    dup = [*clean, dataclasses.replace(clean[0], condition_id=" c1 ")]
    with pytest.raises(ValueError, match="Duplicate"):
        audit_abba_suite(dup)

    # Incomplete 4-phase ABBA (missing A2).
    with pytest.raises(ValueError, match="incomplete 4-phase"):
        audit_abba_suite(clean[:-1])

    # Incomplete 2-phase AB (missing B).
    with pytest.raises(ValueError, match="incomplete 2-phase"):
        audit_abba_suite([_make_sample("c1", "candidate", "A")])

    # Mixed 2-phase and 4-phase tags in same condition.
    mixed_tags = [
        _make_sample("c1", "candidate", "A1"),
        _make_sample("c1", "baseline", "B"),
    ]
    with pytest.raises(ValueError, match="mixes 2-phase"):
        audit_abba_suite(mixed_tags)

    # Identical arm names for Arm A and Arm B.
    same_arms = [
        _make_sample("c1", "same_arm", "A"),
        _make_sample("c1", "same_arm", "B"),
    ]
    with pytest.raises(ValueError, match="identical arm_name"):
        audit_abba_suite(same_arms)

    # Mismatched Arm A name between A1 and A2.
    bad_a2 = [*clean[:-1], dataclasses.replace(clean[-1], arm_name="other_arm")]
    with pytest.raises(ValueError, match="mismatched Arm A names"):
        audit_abba_suite(bad_a2)

    # Swapped arm names across conditions in a suite.
    swapped_suite = _make_clean_abba("c1", arm_a="fast", arm_b="slow") + _make_clean_abba(
        "c2", arm_a="slow", arm_b="fast"
    )
    with pytest.raises(ValueError, match="do not match preceding conditions"):
        audit_abba_suite(swapped_suite)

    # Multiple conditions passed to single-condition audit_abba_condition.
    with pytest.raises(ValueError, match="single condition_id"):
        audit_abba_condition(_make_clean_abba("c1") + _make_clean_abba("c2"))

    # Bad container/element types.
    with pytest.raises(ValueError):
        audit_abba_suite("not_samples")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_abba_suite([{"not": "sample"}])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        audit_abba_suite(clean, policy="bad")  # type: ignore[arg-type]

    # Overflow-safe mean for 1e308 latencies, fail-closed on speedup overflow.
    huge = _make_clean_abba("huge", a1_lat=1e308, a2_lat=1e308, b1_lat=1e308, b2_lat=1e308)
    huge_cond = audit_abba_condition(huge)
    assert math.isclose(huge_cond.speedup_ratio, 1.0, rel_tol=1e-12)

    overflow_speedup = [
        _make_sample("ovf", "a", "A", latency_ms=1e-6),
        _make_sample("ovf", "b", "B", latency_ms=1e308),
    ]
    with pytest.raises(ValueError, match="overflow"):
        audit_abba_condition(overflow_speedup)


def test_dataclasses_replace_anti_forgery_condition_and_suite() -> None:
    valid_suite = audit_abba_suite(_make_clean_abba("c1") + _make_clean_abba("c2"))
    valid_cond = valid_suite.condition_audits[0]

    confounded_suite = audit_abba_suite(
        _make_clean_abba("c1") + _make_clean_abba("c2", temp_a=70.0, temp_b=75.0, throttled_b=2)
    )
    confounded_cond = confounded_suite.condition_audits[1]

    # Direct constructor also enforces fail-closed invariants.
    direct_samples = (
        _make_sample(
            "direct_c1",
            "candidate",
            "A",
            latency_ms=10.0,
            temp_c_start=69.0,
            temp_c_end=71.0,
            temp_c_max=71.0,
            sm_clock_mhz_mean=1440.0,
            power_w_mean=68.0,
        ),
        _make_sample(
            "direct_c1",
            "baseline",
            "B",
            latency_ms=20.0,
            temp_c_start=69.0,
            temp_c_end=71.0,
            temp_c_max=71.0,
            sm_clock_mhz_mean=1440.0,
            power_w_mean=68.0,
        ),
    )
    with pytest.raises(ValueError, match="speedup_ratio"):
        AbbaConditionAudit(
            condition_id="direct_c1",
            arm_a_name="candidate",
            arm_b_name="baseline",
            phase_mode="AB",
            arm_a_latency_ms=10.0,
            arm_b_latency_ms=20.0,
            speedup_ratio=3.0,
            arm_a_temp_c_mean=70.0,
            arm_b_temp_c_mean=70.0,
            temp_delta_c=0.0,
            min_start_temp_c=69.0,
            max_temp_c=71.0,
            arm_a_sm_clock_mhz=1440.0,
            arm_b_sm_clock_mhz=1440.0,
            clock_asymmetry_pct=0.0,
            order_drift_pct=None,
            arm_a_power_w_mean=68.0,
            arm_b_power_w_mean=68.0,
            throttled_events_total=0,
            flags=(),
            condition_status="VALID",
            samples=direct_samples,
        )

    # Condition-level replace() forgery attempts.
    condition_forgeries: list[dict[str, Any]] = [
        {"condition_status": "VALID"},  # confounded with flags -> VALID
        {"flags": (), "condition_status": "VALID"},  # throttled_events_total=2 requires flag
        {"flags": ("INSUFFICIENT_PAIRS",)},  # suite-only flag on condition
        {"flags": ("THROTTLE_EVENT", "THROTTLE_EVENT")},  # duplicate flag
        {"flags": ("THROTTLE_EVENT", "THERMAL_IMBALANCE")},  # unsorted flags
        {"speedup_ratio": 99.0},
        {"temp_delta_c": 0.0},
        {"clock_asymmetry_pct": 10.0},
        {"order_drift_pct": None},  # ABBA requires order_drift_pct
        {"max_temp_c": 60.0},  # < mean temp
        {"arm_b_name": confounded_cond.arm_a_name},
    ]
    for patch in condition_forgeries:
        with pytest.raises(ValueError):
            dataclasses.replace(confounded_cond, **patch)

    with pytest.raises(ValueError):
        dataclasses.replace(valid_cond, condition_status="CONFOUNDED")
    with pytest.raises(ValueError):
        dataclasses.replace(valid_cond, flags=("THROTTLE_EVENT",), condition_status="CONFOUNDED")

    # 2-phase AB condition cannot have order_drift_pct or ORDER_DRIFT_BIAS.
    ab_cond = audit_abba_condition([_make_sample("ab1", "a", "A"), _make_sample("ab1", "b", "B")])
    with pytest.raises(ValueError):
        dataclasses.replace(ab_cond, order_drift_pct=0.0)
    with pytest.raises(ValueError):
        dataclasses.replace(ab_cond, flags=("ORDER_DRIFT_BIAS",), condition_status="CONFOUNDED")

    # Suite-level replace() forgery attempts (single-field and coordinated multi-field).
    suite_forgeries: list[tuple[AbbaSuiteAudit, dict[str, Any]]] = [
        (confounded_suite, {"admissible": True}),
        (confounded_suite, {"verdict": "VALID_COMPARISON"}),
        (confounded_suite, {"verdict": "VALID_COMPARISON", "admissible": True}),
        (confounded_suite, {"verdict": "VALID_COMPARISON", "admissible": True, "flags": ()}),
        (
            confounded_suite,
            {
                "verdict": "VALID_COMPARISON",
                "admissible": True,
                "flags": (),
                "confounded_conditions": 0,
                "valid_conditions": 2,
            },
        ),
        (valid_suite, {"admissible": False}),
        (valid_suite, {"admissible": 1}),
        (valid_suite, {"verdict": "CONFOUNDED_HOLD", "admissible": False}),
        (valid_suite, {"verdict": "INSUFFICIENT_DATA", "admissible": False}),
        (valid_suite, {"max_observed_temp_c": 50.0}),
        (valid_suite, {"clock_advantage_arm_a_count": 2}),
        (valid_suite, {"flags": ("THERMAL_IMBALANCE",)}),
    ]
    for target, patch in suite_forgeries:
        with pytest.raises(ValueError):
            dataclasses.replace(target, **patch)

    # Coordinated forgery attempting to clear throttled_events_total/flags on the condition
    # fails immediately against retained source samples.
    with pytest.raises(ValueError, match="throttled_events_total"):
        dataclasses.replace(
            confounded_cond,
            throttled_events_total=0,
            flags=(),
            condition_status="VALID",
        )

    # Even a genuinely VALID condition audited under a permissive policy cannot be injected
    # into a stricter AbbaSuiteAudit via coordinated replace().
    imbalanced_samples = _make_clean_abba("c2", temp_a=70.0, temp_b=75.0, throttled_b=0)
    strict_imbalanced_suite = audit_abba_suite(_make_clean_abba("c1") + imbalanced_samples)
    permissive_cond = audit_abba_condition(
        imbalanced_samples,
        policy=AbbaAuditPolicy(max_pair_temp_delta_c=10.0),
    )
    assert permissive_cond.condition_status == "VALID"
    assert permissive_cond.temp_delta_c == 5.0
    with pytest.raises(ValueError, match="do not match policy-evaluated flags"):
        dataclasses.replace(
            strict_imbalanced_suite,
            condition_audits=(strict_imbalanced_suite.condition_audits[0], permissive_cond),
            verdict="VALID_COMPARISON",
            admissible=True,
            valid_conditions=2,
            confounded_conditions=0,
            flags=(),
        )

    # Forging INSUFFICIENT_DATA suite to VALID_COMPARISON fails policy min_paired_conditions check.
    insuff_suite = audit_abba_suite(
        _make_clean_abba("c1"), policy=AbbaAuditPolicy(min_paired_conditions=3)
    )
    with pytest.raises(ValueError, match="do not match policy-evaluated flags"):
        dataclasses.replace(
            insuff_suite,
            verdict="VALID_COMPARISON",
            admissible=True,
            flags=(),
        )

    # Forging SYSTEMATIC_CLOCK_SKEW suite to VALID_COMPARISON fails re-derived skew check.
    skew_samples: list[AbbaArmSample] = []
    for idx in range(8):
        skew_samples.extend(_make_clean_abba(f"s{idx}", clk_a=1440.0, clk_b=1410.0))
    skew_suite = audit_abba_suite(skew_samples)
    with pytest.raises(ValueError, match="do not match policy-evaluated flags"):
        dataclasses.replace(
            skew_suite,
            verdict="VALID_COMPARISON",
            admissible=True,
            flags=(),
        )


def test_synthetic_fixture_clean_and_confounded_sweeps() -> None:
    raw = load_json_strict(SYNTHETIC_FIXTURE)
    assert set(raw.keys()) == {"clean_sweep", "confounded_sweep"}

    clean = audit_abba_mapping(raw["clean_sweep"])
    assert clean.verdict == "VALID_COMPARISON"
    assert clean.admissible is True
    assert clean.valid_conditions == 2
    assert clean.confounded_conditions == 0
    assert clean.flags == ()
    assert clean.max_observed_temp_c is not None and clean.max_observed_temp_c < 82.0
    assert clean.max_pair_temp_delta_c is not None and clean.max_pair_temp_delta_c <= 2.0
    assert clean.max_clock_asymmetry_pct is not None and clean.max_clock_asymmetry_pct <= 5.0
    assert clean.max_order_drift_pct is not None and clean.max_order_drift_pct <= 5.0
    assert loads_json_strict(dumps_json_strict(clean.to_dict())) == clean.to_dict()

    confounded = audit_abba_mapping(raw["confounded_sweep"])
    assert confounded.verdict == "CONFOUNDED_HOLD"
    assert confounded.admissible is False
    assert confounded.valid_conditions == 0
    assert confounded.confounded_conditions == 2
    assert set(confounded.flags) == {
        "BURN_IN_NOT_REACHED",
        "CLOCK_ASYMMETRY",
        "ORDER_DRIFT_BIAS",
        "THERMAL_CEILING_BREACH",
        "THERMAL_IMBALANCE",
        "THROTTLE_EVENT",
    }
    assert confounded.condition_audits[0].flags == ("BURN_IN_NOT_REACHED", "ORDER_DRIFT_BIAS")
    assert confounded.condition_audits[1].flags == (
        "CLOCK_ASYMMETRY",
        "THERMAL_CEILING_BREACH",
        "THERMAL_IMBALANCE",
        "THROTTLE_EVENT",
    )
    assert loads_json_strict(dumps_json_strict(confounded.to_dict())) == confounded.to_dict()


def test_cli_abba_audit_end_to_end_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Clean example sweep -> exit 0 (JSON and text).
    rc_json = main(["abba-audit", str(SAMPLE_EXAMPLE), "--json"])
    assert rc_json == EXIT_OK
    payload = loads_json_strict(capsys.readouterr().out)
    assert payload["verdict"] == "VALID_COMPARISON"
    assert payload["admissible"] is True
    assert payload["valid_conditions"] == 4
    assert payload["confounded_conditions"] == 0
    assert payload["flags"] == []

    rc_txt = main(["abba-audit", str(SAMPLE_EXAMPLE)])
    assert rc_txt == EXIT_OK
    txt_out = capsys.readouterr().out
    assert "verdict=VALID_COMPARISON" in txt_out
    assert "admissible=True" in txt_out
    assert "bs1_ctx512" in txt_out

    # Direct file helper matches CLI output.
    file_audit = audit_abba_file(SAMPLE_EXAMPLE)
    assert file_audit.to_dict() == payload

    # Confounded sweep from synthetic fixture -> exit 3 (EXIT_THERMAL_REJECT).
    fixture_data = load_json_strict(SYNTHETIC_FIXTURE)
    confounded_path = tmp_path / "confounded.json"
    dump_json_strict(fixture_data["confounded_sweep"], confounded_path)
    rc_conf = main(["abba-audit", str(confounded_path), "--json"])
    assert rc_conf == EXIT_THERMAL_REJECT
    conf_payload = json.loads(capsys.readouterr().out)
    assert conf_payload["verdict"] == "CONFOUNDED_HOLD"
    assert conf_payload["admissible"] is False
    assert "THERMAL_CEILING_BREACH" in conf_payload["flags"]
    assert "THROTTLE_EVENT" in conf_payload["flags"]

    # CLI threshold overrides force hold on clean example.
    rc_tight = main(["abba-audit", str(SAMPLE_EXAMPLE), "--max-temp-c", "72.0", "--json"])
    assert rc_tight == EXIT_THERMAL_REJECT
    tight_payload = json.loads(capsys.readouterr().out)
    assert tight_payload["verdict"] == "CONFOUNDED_HOLD"
    assert tight_payload["admissible"] is False
    assert "THERMAL_CEILING_BREACH" in tight_payload["flags"]

    rc_min_cond = main(
        ["abba-audit", str(SAMPLE_EXAMPLE), "--min-paired-conditions", "6", "--json"]
    )
    assert rc_min_cond == EXIT_THERMAL_REJECT
    min_payload = json.loads(capsys.readouterr().out)
    assert min_payload["verdict"] == "INSUFFICIENT_DATA"
    assert min_payload["admissible"] is False
    assert min_payload["flags"] == ["INSUFFICIENT_PAIRS"]

    # Empty samples file -> exit 3 with text output.
    empty_path = tmp_path / "empty.json"
    dump_json_strict({"samples": []}, empty_path)
    rc_empty = main(["abba-audit", str(empty_path)])
    assert rc_empty == EXIT_THERMAL_REJECT
    assert "INSUFFICIENT_DATA" in capsys.readouterr().out

    # Malformed inputs -> exit 1 (EXIT_ERROR).
    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"samples":[{"latency_ms":NaN}]}', encoding="utf-8")
    assert main(["abba-audit", str(bad_nan)]) == EXIT_ERROR

    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"samples":[],"samples":[]}', encoding="utf-8")
    assert main(["abba-audit", str(bad_dup)]) == EXIT_ERROR

    bad_top_key = tmp_path / "bad_top.json"
    dump_json_strict({"samples": [], "unexpected": 1}, bad_top_key)
    assert main(["abba-audit", str(bad_top_key)]) == EXIT_ERROR

    bad_policy_key = tmp_path / "bad_policy.json"
    dump_json_strict({"samples": [], "policy": {"max_temp_celcius": 80.0}}, bad_policy_key)
    assert main(["abba-audit", str(bad_policy_key)]) == EXIT_ERROR

    bad_sample_key = tmp_path / "bad_sample.json"
    dump_json_strict(
        {
            "samples": [
                {
                    "condition_id": "c1",
                    "arm_name": "a",
                    "order_tag": "A",
                    "latency_ms": 10.0,
                    "temp_c_start": 70.0,
                    "temp_c_end": 70.0,
                    "temp_c_max": 70.0,
                    "sm_clock_mhz_mean": 1440.0,
                    "extra_field": 1,
                }
            ]
        },
        bad_sample_key,
    )
    assert main(["abba-audit", str(bad_sample_key)]) == EXIT_ERROR

    assert main(["abba-audit", str(tmp_path / "missing.json")]) == EXIT_ERROR


def test_coordinated_replace_forgery_on_confounded_sweep_first4_blocked() -> None:
    """Close coordinated dataclasses.replace() forgery on confounded_sweep's first 4 samples."""
    raw = load_json_strict(SYNTHETIC_FIXTURE)
    first4_raw = raw["confounded_sweep"]["samples"][:4]
    first4 = [AbbaArmSample.from_mapping(item) for item in first4_raw]

    suite = audit_abba_suite(first4)
    assert suite.verdict == "CONFOUNDED_HOLD"
    assert suite.admissible is False
    assert suite.flags == ("ORDER_DRIFT_BIAS",)
    cond = suite.condition_audits[0]
    assert cond.order_drift_pct is not None
    assert math.isclose(cond.order_drift_pct, 12.576064908722109, rel_tol=1e-9)
    assert cond.flags == ("ORDER_DRIFT_BIAS",)
    assert cond.condition_status == "CONFOUNDED"
    assert len(cond.samples) == 4

    # Exact Astra repro: coordinated replace() altering drift, flags, status fails immediately.
    with pytest.raises(ValueError, match="order_drift_pct"):
        forged_cond = dataclasses.replace(
            cond,
            order_drift_pct=0.0,
            flags=(),
            condition_status="VALID",
        )
        dataclasses.replace(
            suite,
            condition_audits=(forged_cond,),
            verdict="VALID_COMPARISON",
            admissible=True,
            valid_conditions=1,
            confounded_conditions=0,
            max_order_drift_pct=0.0,
            flags=(),
        )

    # Clearing only flags/status on standalone condition fails against its retained policy.
    with pytest.raises(ValueError, match="policy-evaluated flags"):
        dataclasses.replace(cond, flags=(), condition_status="VALID")

    # Under the sweep's burn-in policy (min_paired_conditions=1), forging both min_start_temp_c
    # and order_drift_pct fails against retained source samples.
    sweep_pol = dataclasses.replace(
        AbbaAuditPolicy.from_mapping(raw["confounded_sweep"]["policy"]),
        min_paired_conditions=1,
    )
    burn_suite = audit_abba_suite(first4, policy=sweep_pol)
    burn_cond = burn_suite.condition_audits[0]
    assert burn_cond.flags == ("BURN_IN_NOT_REACHED", "ORDER_DRIFT_BIAS")
    with pytest.raises(ValueError):
        dataclasses.replace(
            burn_cond,
            min_start_temp_c=70.0,
            order_drift_pct=0.0,
            flags=(),
            condition_status="VALID",
        )

    # Even auditing the same 4 samples with a relaxed policy (VALID) and injecting into the
    # strict suite via coordinated replace() raises ValueError.
    relaxed_cond = audit_abba_condition(first4, policy=AbbaAuditPolicy(max_order_drift_pct=20.0))
    assert relaxed_cond.condition_status == "VALID"
    with pytest.raises(ValueError, match="policy-evaluated flags"):
        dataclasses.replace(
            suite,
            condition_audits=(relaxed_cond,),
            verdict="VALID_COMPARISON",
            admissible=True,
            valid_conditions=1,
            confounded_conditions=0,
            flags=(),
        )

    # Tampering samples container or policy type on condition raises ValueError.
    with pytest.raises(ValueError):
        dataclasses.replace(cond, samples=())
    with pytest.raises(ValueError):
        dataclasses.replace(cond, samples=list(cond.samples))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dataclasses.replace(cond, policy=None)  # type: ignore[arg-type]

    # Microscopic ULP shaving across the 5.0% drift threshold or tied clock ordering is blocked.
    barely_over = _make_clean_abba("shave", a1_lat=97.499999999, a2_lat=102.500000001)
    barely_cond = audit_abba_condition(barely_over)
    assert barely_cond.flags == ("ORDER_DRIFT_BIAS",)
    with pytest.raises(ValueError, match="policy-evaluated flags"):
        dataclasses.replace(
            barely_cond,
            order_drift_pct=5.0,
            flags=(),
            condition_status="VALID",
        )

    tied_cond = audit_abba_condition(_make_clean_abba("tied", clk_a=1440.0, clk_b=1440.0))
    with pytest.raises(ValueError, match="ordering"):
        dataclasses.replace(tied_cond, arm_a_sm_clock_mhz=1440.0 + 1e-10)

    # Even a subclass bypassing AbbaConditionAudit.__post_init__ is rejected by AbbaSuiteAudit.
    class _ForgedConditionBypass(AbbaConditionAudit):
        def __post_init__(self) -> None:
            pass

    bypass_cond = _ForgedConditionBypass(
        condition_id=cond.condition_id,
        arm_a_name=cond.arm_a_name,
        arm_b_name=cond.arm_b_name,
        phase_mode=cond.phase_mode,
        arm_a_latency_ms=cond.arm_a_latency_ms,
        arm_b_latency_ms=cond.arm_b_latency_ms,
        speedup_ratio=cond.speedup_ratio,
        arm_a_temp_c_mean=cond.arm_a_temp_c_mean,
        arm_b_temp_c_mean=cond.arm_b_temp_c_mean,
        temp_delta_c=cond.temp_delta_c,
        min_start_temp_c=cond.min_start_temp_c,
        max_temp_c=cond.max_temp_c,
        arm_a_sm_clock_mhz=cond.arm_a_sm_clock_mhz,
        arm_b_sm_clock_mhz=cond.arm_b_sm_clock_mhz,
        clock_asymmetry_pct=cond.clock_asymmetry_pct,
        order_drift_pct=0.0,
        arm_a_power_w_mean=cond.arm_a_power_w_mean,
        arm_b_power_w_mean=cond.arm_b_power_w_mean,
        throttled_events_total=0,
        flags=(),
        condition_status="VALID",
        samples=cond.samples,
        policy=cond.policy,
    )
    with pytest.raises(ValueError, match="order_drift_pct"):
        dataclasses.replace(
            suite,
            condition_audits=(bypass_cond,),
            verdict="VALID_COMPARISON",
            admissible=True,
            valid_conditions=1,
            confounded_conditions=0,
            max_order_drift_pct=0.0,
            flags=(),
        )


def test_subnormal_and_below_floor_latency_clock_power_rejected() -> None:
    """Reject subnormal 5e-324 and physically impossible latency/clock/power floors."""
    subnormal = 5e-324
    assert subnormal > 0.0

    for bad_kwargs in (
        {"latency_ms": subnormal},
        {"latency_ms": 9.999999e-7},
        {"sm_clock_mhz_mean": subnormal},
        {"sm_clock_mhz_mean": 0.999999},
        {"power_w_mean": subnormal},
        {"power_w_mean": 9.99e-4},
    ):
        with pytest.raises(ValueError):
            _make_sample(**bad_kwargs)  # type: ignore[arg-type]

    # Equal subnormal pairs cannot sneak through mapping ingestion either.
    subnormal_sample = _make_sample("sub", "a", "A").to_dict()
    subnormal_sample["latency_ms"] = subnormal
    subnormal_sample["sm_clock_mhz_mean"] = subnormal
    with pytest.raises(ValueError):
        audit_abba_mapping({"samples": [subnormal_sample]})

    # Exact physical floors (1 ns, 1 MHz, 1 mW) are accepted cleanly.
    at_floor = [
        _make_sample(
            "floor_c1",
            "candidate",
            "A",
            latency_ms=1e-6,
            sm_clock_mhz_mean=1.0,
            power_w_mean=1e-3,
        ),
        _make_sample(
            "floor_c1",
            "baseline",
            "B",
            latency_ms=1e-6,
            sm_clock_mhz_mean=1.0,
            power_w_mean=1e-3,
        ),
    ]
    floor_suite = audit_abba_suite(at_floor)
    assert floor_suite.verdict == "VALID_COMPARISON"
    assert floor_suite.admissible is True
    assert floor_suite.condition_audits[0].speedup_ratio == 1.0


def test_embedded_policy_validated_even_with_explicit_policy_override(tmp_path: Path) -> None:
    """Embedded policy schema/unknown keys must fail closed even when explicit policy is passed."""
    clean_samples = [s.to_dict() for s in _make_clean_abba("p1")]
    override = AbbaAuditPolicy(max_temp_c=85.0)

    # Unknown embedded policy key raises ValueError despite explicit policy override.
    bad_unknown = {"samples": clean_samples, "policy": {"unknown_threshold": 42.0}}
    with pytest.raises(ValueError, match="unknown key"):
        audit_abba_mapping(bad_unknown, policy=override)

    bad_file = tmp_path / "bad_embedded_policy.json"
    dump_json_strict(bad_unknown, bad_file)
    with pytest.raises(ValueError, match="unknown key"):
        audit_abba_file(bad_file, policy=override)

    # Invalid embedded policy value or wrong type also fails closed despite explicit override.
    with pytest.raises(ValueError):
        audit_abba_mapping(
            {"samples": clean_samples, "policy": {"max_temp_c": -10.0}}, policy=override
        )
    with pytest.raises(ValueError):
        audit_abba_mapping({"samples": clean_samples, "policy": "not_a_dict"}, policy=override)

    # Valid embedded policy passes validation and the explicit override governs evaluation.
    valid_embedded = {"samples": clean_samples, "policy": {"max_temp_c": 60.0}}
    overridden = audit_abba_mapping(valid_embedded, policy=override)
    assert overridden.policy == override
    assert overridden.verdict == "VALID_COMPARISON"
    assert overridden.admissible is True


def test_exact_decimal_boundary_precision_order_drift_clock_and_temp() -> None:
    """Exact 5.0% order drift (10.53 / 11.07 ms) must not trip ORDER_DRIFT_BIAS; 5.001% must."""
    # Exact 5.0% order drift:
    # |11.07 - 10.53| / ((11.07 + 10.53) / 2) * 100 == 0.54 / 10.8 * 100 == 5.0.
    exact_5pct = _make_clean_abba(
        "exact_5pct",
        a1_lat=10.53,
        a2_lat=11.07,
        b1_lat=10.8,
        b2_lat=10.8,
    )
    suite_exact = audit_abba_suite(exact_5pct, policy=AbbaAuditPolicy(max_order_drift_pct=5.0))
    cond_exact = suite_exact.condition_audits[0]
    assert cond_exact.order_drift_pct == 5.0
    assert cond_exact.flags == ()
    assert cond_exact.condition_status == "VALID"
    assert suite_exact.verdict == "VALID_COMPARISON"
    assert suite_exact.admissible is True

    # 5.001% order drift must trip ORDER_DRIFT_BIAS.
    for cid, a1_lat, a2_lat in (
        ("drift_5001_exact", 97.4995, 102.5005),
        ("drift_5001_near", 10.53, 11.070111),
    ):
        over_samples = _make_clean_abba(
            cid,
            a1_lat=a1_lat,
            a2_lat=a2_lat,
            b1_lat=10.8,
            b2_lat=10.8,
        )
        suite_over = audit_abba_suite(over_samples, policy=AbbaAuditPolicy(max_order_drift_pct=5.0))
        cond_over = suite_over.condition_audits[0]
        assert cond_over.order_drift_pct is not None and cond_over.order_drift_pct > 5.0
        assert cond_over.flags == ("ORDER_DRIFT_BIAS",)
        assert cond_over.condition_status == "CONFOUNDED"
        assert suite_over.verdict == "CONFOUNDED_HOLD"
        assert suite_over.admissible is False

    # Exact 5.0% clock asymmetry (1053.0 / 1107.0 MHz) and exact 2.0 C temp delta (62.4 / 64.4 C).
    exact_clk_temp = [
        _make_sample(
            "exact_ct",
            "candidate",
            "A",
            temp_c_start=62.4,
            temp_c_end=62.4,
            temp_c_max=62.5,
            sm_clock_mhz_mean=1053.0,
        ),
        _make_sample(
            "exact_ct",
            "baseline",
            "B",
            temp_c_start=64.4,
            temp_c_end=64.4,
            temp_c_max=64.5,
            sm_clock_mhz_mean=1107.0,
        ),
    ]
    cond_ct = audit_abba_condition(exact_clk_temp)
    assert cond_ct.clock_asymmetry_pct == 5.0
    assert cond_ct.temp_delta_c == 2.0
    assert cond_ct.flags == ()
    assert cond_ct.condition_status == "VALID"

    # Caller's decimal context mutations (low prec, Inexact trap) must not affect auditing.
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.traps[decimal.Inexact] = True
        cond_iso = audit_abba_condition(exact_5pct)
        assert cond_iso.order_drift_pct == 5.0
        assert cond_iso.condition_status == "VALID"


def test_neon_edge_cases_speedup_rel_tol_negative_summary_and_mixed_keys() -> None:
    """Regression coverage for relative speedup tol, non-negative summaries, and mixed dict keys."""
    # 1. AbbaConditionAudit uses relative tolerance (abs_tol=0.0) on speedup_ratio:
    #    1e-13 must NOT be accepted when expected_speedup is 1e-14 (or 1e-314).
    tiny_speedup_samples = [
        _make_sample("tiny_sp", "candidate", "A", latency_ms=1e8),
        _make_sample("tiny_sp", "baseline", "B", latency_ms=1e-6),
    ]
    tiny_cond = audit_abba_condition(tiny_speedup_samples)
    assert math.isclose(tiny_cond.speedup_ratio, 1e-14, rel_tol=1e-12, abs_tol=0.0)
    with pytest.raises(ValueError, match="speedup_ratio"):
        dataclasses.replace(tiny_cond, speedup_ratio=1e-13)

    extreme_samples = [
        _make_sample("ext_sp", "candidate", "A", latency_ms=1e308),
        _make_sample("ext_sp", "baseline", "B", latency_ms=1e-6),
    ]
    extreme_cond = audit_abba_condition(extreme_samples)
    assert extreme_cond.speedup_ratio > 0.0
    with pytest.raises(ValueError, match="speedup_ratio"):
        dataclasses.replace(extreme_cond, speedup_ratio=1e-13)

    # 2. _validate_opt_summary_float rejects negative -1e-13 (and non-zero +1e-13 when expected 0).
    zero_suite = audit_abba_suite(
        _make_clean_abba(
            "zero_c1",
            a1_lat=20.0,
            a2_lat=20.0,
            b1_lat=25.0,
            b2_lat=25.0,
            clk_a=1440.0,
            clk_b=1440.0,
            temp_a=71.0,
            temp_b=71.0,
        )
    )
    assert zero_suite.max_pair_temp_delta_c == 0.0
    assert zero_suite.max_clock_asymmetry_pct == 0.0
    assert zero_suite.max_order_drift_pct == 0.0
    for field_name in (
        "max_pair_temp_delta_c",
        "max_clock_asymmetry_pct",
        "max_order_drift_pct",
    ):
        with pytest.raises(ValueError, match=">= 0"):
            dataclasses.replace(zero_suite, **{field_name: -1e-13})
        with pytest.raises(ValueError, match="does not match"):
            dataclasses.replace(zero_suite, **{field_name: 1e-13})

    # 3. Mixed non-string and string unknown keys raise ValueError (never TypeError).
    valid_dict: dict[Any, Any] = _make_sample().to_dict()
    valid_dict[1] = "int_key"
    valid_dict["extra_key"] = "str_key"
    with pytest.raises(ValueError, match="unknown key"):
        AbbaArmSample.from_mapping(valid_dict)

    with pytest.raises(ValueError, match="unknown key"):
        AbbaAuditPolicy.from_mapping({1: "int_key", "extra_key": "str_key"})  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown key"):
        audit_abba_mapping({"samples": [], 1: "int_key", "extra_key": "str_key"})  # type: ignore[arg-type]
