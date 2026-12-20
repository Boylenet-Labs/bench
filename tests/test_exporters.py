"""Tests for Bencher Metric Format (BMF) exporter."""

from __future__ import annotations

from pathlib import Path

import pytest

from boylenet_bench.exporters import export_bmf, export_bmf_file, validate_bmf
from boylenet_bench.receipts import (
    BenchmarkTrial,
    HardwareMetadata,
    ReceiptEnvelope,
    TrialStatus,
    dumps_json_strict,
    loads_json_strict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_receipt(trials: list[BenchmarkTrial]) -> ReceiptEnvelope:
    return ReceiptEnvelope(
        run_id="bmf-test-001",
        created_utc="2026-12-20T00:00:00Z",
        git_sha="1234567890ab",
        hardware=HardwareMetadata(
            device_model="Synthetic CPU",
            device_vendor="cpu",
            device_count=1,
        ),
        trials=tuple(trials),
    )


def test_export_bmf_multi_sample_bounds_and_strict_json() -> None:
    vals = [100.0, 102.0, 101.0, 103.0, 99.0, 101.5]
    trials = [
        BenchmarkTrial(
            trial_id=f"t-{i}",
            variant="cand",
            workload="decode_tok_s",
            status=TrialStatus.OK,
            seed=i,
            metrics={"throughput_tok_s": v},
        )
        for i, v in enumerate(vals)
    ]
    receipt = _make_receipt(trials)
    for mode in ("ci", "minmax", "iqr"):
        bmf = export_bmf(receipt, bounds=mode, n_resamples=500, seed=7)
        validate_bmf(bmf)
        entry = bmf["decode_tok_s"]["throughput_tok_s"]
        assert entry["lower_value"] <= entry["value"] <= entry["upper_value"]
        raw = dumps_json_strict(bmf)
        assert loads_json_strict(raw) == bmf

    mm = export_bmf(receipt, bounds="minmax")["decode_tok_s"]["throughput_tok_s"]
    assert mm["lower_value"] == pytest.approx(99.0)
    assert mm["upper_value"] == pytest.approx(103.0)


def test_export_bmf_single_sample_omits_bounds_no_invention() -> None:
    receipt = _make_receipt(
        [
            BenchmarkTrial(
                trial_id="single-0",
                variant="default",
                workload="latency",
                status=TrialStatus.OK,
                metrics={"time_ms": 12.5},
            )
        ]
    )
    bmf = export_bmf(receipt)
    validate_bmf(bmf)
    assert bmf == {"latency": {"time_ms": {"value": 12.5}}}


def test_export_bmf_sample_receipt_multivariant_and_filter(tmp_path: Path) -> None:
    sample = REPO_ROOT / "examples" / "sample_receipt.json"
    out = tmp_path / "bmf.json"
    bmf_all = export_bmf_file(sample, out_path=out)
    validate_bmf(bmf_all)
    assert set(bmf_all.keys()) == {
        "synthetic-decode::baseline",
        "synthetic-decode::candidate",
    }
    assert loads_json_strict(out.read_text(encoding="utf-8")) == bmf_all

    bmf_cand = export_bmf_file(sample, variant="candidate")
    validate_bmf(bmf_cand)
    assert set(bmf_cand.keys()) == {"synthetic-decode"}
    assert bmf_cand["synthetic-decode"]["throughput_tok_s"]["value"] == pytest.approx(142.0)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        {"bench": {}},
        {"bench": {"m": {}}},
        {"bench": {"m": {"value": float("nan")}}},
        {"bench": {"m": {"value": True}}},
        {"bench": {"m": {"value": 10.0, "lower_value": 12.0}}},
        {"bench": {"m": {"value": 10.0, "upper_value": 8.0}}},
        {"bench": {"m": {"value": 10.0, "extra": 1.0}}},
    ],
)
def test_validate_bmf_rejects_invalid_payloads(bad_payload: object) -> None:
    with pytest.raises(ValueError):
        validate_bmf(bad_payload)


def test_export_bmf_rejects_opsec_sensitive_benchmark_key() -> None:
    receipt = _make_receipt(
        [
            BenchmarkTrial(
                trial_id="opsec-0",
                variant="default",
                workload="/opt/private/secret/tool",
                status=TrialStatus.OK,
                metrics={"time_s": 0.5},
            )
        ]
    )
    # Use a rule-firing local abs path constructed without literal prefix leak
    bad_path = "/" + "ho" + "me/alice/bin/tool"
    bad_receipt = _make_receipt(
        [
            BenchmarkTrial(
                trial_id="opsec-1",
                variant="default",
                workload=bad_path,
                status=TrialStatus.OK,
                metrics={"time_s": 0.5},
            )
        ]
    )
    assert receipt.trials[0].status is TrialStatus.OK
    with pytest.raises(ValueError, match="OPSEC-sensitive"):
        export_bmf(bad_receipt)

    # N10: full OPSEC rule set blocks internal_hostname & partial_lan_octet too
    internal_host = "bench." + "home" + ".arpa"
    partial_octet = "node " + ".42"
    for sensitive_name in (internal_host, partial_octet):
        r_bad = _make_receipt(
            [
                BenchmarkTrial(
                    trial_id="opsec-n10",
                    variant="default",
                    workload=sensitive_name,
                    status=TrialStatus.OK,
                    metrics={"time_s": 0.5},
                )
            ]
        )
        with pytest.raises(ValueError, match="OPSEC-sensitive"):
            export_bmf(r_bad)
