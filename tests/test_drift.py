"""Tests for README-vs-Receipt drift checker and mutation self-test."""

from __future__ import annotations

from pathlib import Path

import pytest

from boylenet_bench.drift import (
    CLAIMS_SCHEMA_VERSION,
    DriftConfigError,
    check_drift,
    run_drift_self_test,
)
from boylenet_bench.receipts import dump_json_strict


def test_drift_mutation_self_test_passes() -> None:
    res = run_drift_self_test()
    assert res.passed, f"Drift self-test failed: {res.to_dict()}"
    assert res.baseline_passed
    assert res.numeric_drift_caught
    assert res.decimal_slip_caught
    assert res.missing_claim_caught
    assert res.duplicate_json_rejected
    assert res.duplicate_yaml_rejected in (True, None)


def test_yaml_claims_and_duplicate_yaml_key_rejection(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    dump_json_strict(
        {"hardware": {"vram_total_mib": 24576.0}, "trials": [{"metrics": {"tok_s": 1234.5}}]},
        tmp_path / "receipt.json",
    )
    (tmp_path / "README.md").write_text(
        "VRAM: **24.0 GiB**\nThroughput: **1,234.5 tok/s**\n",
        encoding="utf-8",
    )
    claims_yaml = tmp_path / "claims.yaml"
    claims_yaml.write_text(
        "\n".join(
            (
                f"schema_version: {CLAIMS_SCHEMA_VERSION}",
                "readme: README.md",
                "claims:",
                "  - id: vram",
                "    receipt: receipt.json",
                "    metric_path: hardware.vram_total_mib",
                "    unit_conversion: mib_to_gib",
                r'    pattern: "VRAM:\\s*\\*\\*([0-9.]+) GiB\\*\\*"',
                "    abs_tol: 0.01",
                "  - id: tok",
                "    receipt: receipt.json",
                "    metric_path: trials[0].metrics.tok_s",
                r'    pattern: "Throughput:\\s*\\*\\*([0-9,.]+) tok/s\\*\\*"',
                "    abs_tol: 0.1",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    report = check_drift(claims_yaml)
    assert report.passed

    dup_yaml = tmp_path / "dup.yaml"
    dup_yaml.write_text(
        f"schema_version: {CLAIMS_SCHEMA_VERSION}\nschema_version: {CLAIMS_SCHEMA_VERSION}\n",
        encoding="utf-8",
    )
    with pytest.raises(DriftConfigError, match="Duplicate YAML"):
        check_drift(dup_yaml)


def test_drift_detects_ambiguous_and_bad_metric_path(tmp_path: Path) -> None:
    dump_json_strict({"summary_metrics": {"speedup": 1.5}}, tmp_path / "r.json")
    (tmp_path / "README.md").write_text("Speedup: 1.5x\nSpeedup: 1.5x\n", encoding="utf-8")
    claims = tmp_path / "claims.json"
    dump_json_strict(
        {
            "schema_version": CLAIMS_SCHEMA_VERSION,
            "readme": "README.md",
            "claims": [
                {
                    "id": "dup_occ",
                    "receipt": "r.json",
                    "metric_path": "summary_metrics.speedup",
                    "pattern": r"Speedup:\s*([0-9.]+)x",
                },
                {
                    "id": "bad_path",
                    "receipt": "r.json",
                    "metric_path": "summary_metrics..speedup",
                    "pattern": r"Speedup:\s*([0-9.]+)x",
                },
            ],
        },
        claims,
    )
    report = check_drift(claims)
    assert not report.passed
    statuses = {r.claim_id: r.status for r in report.results}
    assert statuses["dup_occ"] == "ambiguous"
    assert statuses["bad_path"] == "error"


def test_example_claims_match_example_readme() -> None:
    claims_path = Path(__file__).resolve().parent.parent / "examples" / "sample_claims.json"
    report = check_drift(claims_path)
    assert report.passed, f"Example drift check failed: {report.to_dict()}"
