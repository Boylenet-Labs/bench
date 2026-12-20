"""Tests for strict RFC 8259 JSON I/O, receipt schemas, and binary unit checks."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from boylenet_bench.receipts import (
    SCHEMA_VERSION,
    BenchmarkTrial,
    HardwareMetadata,
    NvmlThermalSummary,
    PowerMeterSource,
    RaplPowerSummary,
    ReceiptEnvelope,
    ReceiptValidationError,
    SkippedReason,
    StrictJsonError,
    TrialStatus,
    bytes_to_gib,
    bytes_to_mib,
    check_binary_vs_decimal_slip,
    dump_json_strict,
    dumps_json_strict,
    gib_to_mib,
    load_json_strict,
    loads_json_strict,
    mib_to_gib,
    validate_receipt_file,
)


def _sample_envelope() -> ReceiptEnvelope:
    return ReceiptEnvelope(
        run_id="unit-test-001",
        created_utc="2026-12-20T00:00:00Z",
        hardware=HardwareMetadata(
            device_model="Test GPU",
            device_vendor="nvidia",
            device_count=1,
            vram_total_mib=24576.0,
            system_ram_mib=65536.0,
        ),
        trials=(
            BenchmarkTrial(
                trial_id="t0",
                variant="baseline",
                workload="gemm",
                status=TrialStatus.OK,
                seed=0,
                duration_s=1.25,
                metrics={"throughput": 123.4},
                nvml_thermal=NvmlThermalSummary(
                    start_temp_c=45.0,
                    end_temp_c=60.0,
                    peak_temp_c=62.0,
                    mean_temp_c=55.0,
                    throttle_events=0,
                ),
                rapl_power=RaplPowerSummary(
                    meter_source=PowerMeterSource.RAPL_PKG,
                    includes_wall_overhead=False,
                    energy_j=80.0,
                    mean_power_w=64.0,
                    peak_power_w=75.0,
                    duration_s=1.25,
                    domains_measured=("package-0",),
                ),
                peak_vram_mib=8192.0,
                timestamp_utc="2026-12-20T00:00:01Z",
            ),
        ),
        summary_metrics={"speedup": 1.0},
    )


def test_loads_json_strict_valid() -> None:
    parsed = loads_json_strict('{"a": 1, "b": [2.5, "ok", true, null]}')
    assert parsed == {"a": 1, "b": [2.5, "ok", True, None]}


@pytest.mark.parametrize(
    "payload",
    [
        '{"a": 1, "a": 2}',
        '{"nested": {"k": 1, "k": 2}}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        "{bad json}",
        b"\xff\xfe",
    ],
)
def test_loads_json_strict_rejects_violations(payload: str | bytes) -> None:
    with pytest.raises(StrictJsonError):
        loads_json_strict(payload)


def test_dumps_json_strict_rejects_nonfinite_and_non_str_keys() -> None:
    with pytest.raises(StrictJsonError):
        dumps_json_strict({"v": float("nan")})
    with pytest.raises(StrictJsonError):
        dumps_json_strict({"v": math.inf})
    with pytest.raises(StrictJsonError):
        dumps_json_strict({1: "bad_key"})


def test_dump_and_load_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "receipt.json"
    env = _sample_envelope()
    env.save(out)
    loaded = validate_receipt_file(out)
    assert loaded == env
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.hardware.vram_total_gib == 24.0
    assert loaded.hardware.system_ram_gib == 64.0
    assert loaded.trials[0].peak_vram_gib == 8.0


def test_dump_json_strict_preserves_utf8_and_trailing_newline(tmp_path: Path) -> None:
    out = tmp_path / "utf8.json"
    dump_json_strict({"symbol": "Δμ"}, out)
    text = out.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "Δμ" in text
    assert load_json_strict(out) == {"symbol": "Δμ"}


def test_binary_unit_conversions() -> None:
    assert mib_to_gib(24576.0) == 24.0
    assert mib_to_gib(1024.0) == 1.0
    assert gib_to_mib(24.0) == 24576.0
    assert bytes_to_mib(1024 * 1024) == 1.0
    assert bytes_to_gib(1024 * 1024 * 1024) == 1.0
    with pytest.raises(ReceiptValidationError):
        mib_to_gib(True)


def test_check_binary_vs_decimal_slip() -> None:
    ok = check_binary_vs_decimal_slip(24576.0, 24.0)
    assert ok.ok
    assert ok.suspected_slip == "none"

    slip_1000 = check_binary_vs_decimal_slip(24576.0, 24.576)
    assert not slip_1000.ok
    assert slip_1000.suspected_slip == "mib_div_1000"

    slip_gb = check_binary_vs_decimal_slip(24576.0, 24576.0 * 1048576.0 / 1e9)
    assert not slip_gb.ok
    assert slip_gb.suspected_slip == "mib_to_decimal_gb_1e9"

    unknown = check_binary_vs_decimal_slip(24576.0, 32.0)
    assert not unknown.ok
    assert unknown.suspected_slip == "unknown_mismatch"

    zero_ok = check_binary_vs_decimal_slip(0.0, 0.0)
    assert zero_ok.ok
    zero_bad = check_binary_vs_decimal_slip(0.0, 1.0)
    assert not zero_bad.ok


def test_rapl_vs_wall_meter_invariants() -> None:
    RaplPowerSummary(
        meter_source=PowerMeterSource.RAPL_PSYS,
        includes_wall_overhead=False,
        energy_j=110.0,
        domains_measured=("psys",),
    )
    RaplPowerSummary(
        meter_source=PowerMeterSource.EXTERNAL_WALL_METER,
        includes_wall_overhead=True,
        mean_power_w=320.0,
        domains_measured=("wall_outlet",),
    )
    RaplPowerSummary(
        meter_source=PowerMeterSource.UNAVAILABLE,
        includes_wall_overhead=False,
    )

    with pytest.raises(ReceiptValidationError, match="includes_wall_overhead=False"):
        RaplPowerSummary(
            meter_source=PowerMeterSource.RAPL_PKG,
            includes_wall_overhead=True,
            energy_j=50.0,
        )
    with pytest.raises(ReceiptValidationError, match="includes_wall_overhead=False"):
        RaplPowerSummary(
            meter_source=PowerMeterSource.RAPL_PSYS,
            includes_wall_overhead=True,
            energy_j=50.0,
        )
    with pytest.raises(ReceiptValidationError, match="wall-meter domain"):
        RaplPowerSummary(
            meter_source=PowerMeterSource.RAPL_PKG,
            includes_wall_overhead=False,
            energy_j=50.0,
            domains_measured=("wall",),
        )
    with pytest.raises(ReceiptValidationError, match="includes_wall_overhead=True"):
        RaplPowerSummary(
            meter_source=PowerMeterSource.EXTERNAL_WALL_METER,
            includes_wall_overhead=False,
            mean_power_w=200.0,
        )
    with pytest.raises(ReceiptValidationError, match="requires energy_j or mean_power_w"):
        RaplPowerSummary(
            meter_source=PowerMeterSource.RAPL_PKG,
            includes_wall_overhead=False,
        )


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (TrialStatus.SKIPPED, SkippedReason.SKIPPED_VRAM_SPILL),
        (TrialStatus.SKIPPED, SkippedReason.SKIPPED_THERMAL),
        (TrialStatus.REJECTED, SkippedReason.REJECTED_THERMAL_THROTTLE),
        (TrialStatus.BLOCKED, SkippedReason.BLOCKED_TOPOLOGY_AND_STUB),
        (TrialStatus.SKIPPED, SkippedReason.BLOCKED_TOPOLOGY_AND_STUB),
    ],
)
def test_skipped_reason_enum_and_status_mapping(status: TrialStatus, reason: SkippedReason) -> None:
    trial = BenchmarkTrial(
        trial_id="skip-1",
        variant="candidate",
        workload="w",
        status=status,
        skipped_reason=reason,
    )
    assert trial.skipped_reason is reason


def test_skipped_reason_and_thermal_throttle_rejections() -> None:
    with pytest.raises(ReceiptValidationError, match="cannot have skipped_reason"):
        BenchmarkTrial(
            trial_id="bad-1",
            variant="base",
            workload="w",
            status=TrialStatus.OK,
            skipped_reason=SkippedReason.SKIPPED_THERMAL,
            metrics={"lat_ms": 5.0},
        )
    with pytest.raises(ReceiptValidationError, match="requires status"):
        BenchmarkTrial(
            trial_id="bad-2",
            variant="base",
            workload="w",
            status=TrialStatus.SKIPPED,
            skipped_reason=SkippedReason.REJECTED_THERMAL_THROTTLE,
        )
    with pytest.raises(ReceiptValidationError, match="at least one metric"):
        BenchmarkTrial(
            trial_id="bad-3",
            variant="base",
            workload="w",
            status=TrialStatus.OK,
            metrics={},
        )

    throttled_dict = _sample_envelope().to_dict()
    throttled_dict["trials"][0]["nvml_thermal"]["throttle_events"] = 2
    with pytest.raises(ReceiptValidationError, match="thermal throttling"):
        ReceiptEnvelope.from_dict(throttled_dict)
    allowed = ReceiptEnvelope.from_dict(throttled_dict, allow_throttled_ok=True)
    assert allowed.trials[0].nvml_thermal is not None
    assert allowed.trials[0].nvml_thermal.throttled


def test_schema_rejects_unknown_fields_and_bool_numbers() -> None:
    data = _sample_envelope().to_dict()
    data["unexpected"] = 123
    with pytest.raises(ReceiptValidationError, match="unknown fields"):
        ReceiptEnvelope.from_dict(data)

    data2 = _sample_envelope().to_dict()
    data2["hardware"]["device_count"] = True
    with pytest.raises(ReceiptValidationError, match="must be an int"):
        ReceiptEnvelope.from_dict(data2)

    with pytest.raises(ReceiptValidationError, match="peak_temp_c"):
        NvmlThermalSummary(start_temp_c=60.0, end_temp_c=70.0, peak_temp_c=65.0)
    # Dip below start/end mid-run is physically plausible as long as 0 <= mean <= peak.
    dip = NvmlThermalSummary(start_temp_c=55.0, end_temp_c=62.0, peak_temp_c=70.0, mean_temp_c=52.0)
    assert dip.mean_temp_c == 52.0


def test_example_receipt_is_valid() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "examples" / "sample_receipt.json"
    env = validate_receipt_file(sample_path)
    assert env.run_id == "synthetic-example-001"
    assert len(env.trials) == 3
    assert env.trials[2].skipped_reason is SkippedReason.SKIPPED_VRAM_SPILL
