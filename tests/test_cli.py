"""End-to-end CLI tests for boylenet-bench."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boylenet_bench.cli import main
from boylenet_bench.receipts import dump_json_strict

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_validate_receipts_ok_and_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = REPO_ROOT / "examples" / "sample_receipt.json"
    rc = main(["validate-receipts", str(sample), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["valid"] == 1

    bad = tmp_path / "bad.json"
    bad.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    rc_bad = main(["validate-receipts", str(bad), "--json"])
    assert rc_bad == 1
    payload_bad = json.loads(capsys.readouterr().out)
    assert payload_bad["passed"] is False
    assert payload_bad["invalid"] == 1


def test_cli_opsec_self_test_and_repo_scan(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["opsec-check", "--self-test", str(REPO_ROOT), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["self_test"]["rules_passed"] == 13
    assert payload["self_test"]["rules_total"] == 13
    assert payload["finding_count"] == 0


def test_cli_drift_self_test_and_example(capsys: pytest.CaptureFixture[str]) -> None:
    claims = REPO_ROOT / "examples" / "sample_claims.json"
    rc = main(["drift-check", "--self-test", str(claims), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["self_test"]["passed"] is True
    assert payload["report"]["passed"] is True


def test_cli_stats_compare_single_and_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    single_file = tmp_path / "single.json"
    dump_json_strict(
        {
            "name": "lat_ms",
            "baseline": [20.0, 20.1, 19.9, 20.2, 20.3, 19.8, 20.1, 20.0],
            "candidate": [17.0, 17.2, 16.9, 17.1, 17.3, 16.8, 17.0, 17.1],
        },
        single_file,
    )
    rc = main(
        [
            "stats-compare",
            str(single_file),
            "--lower-is-better",
            "--min-rel-effect",
            "0.05",
            "--n-resamples",
            "1000",
            "--seed",
            "0",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "single"
    assert payload["comparisons"][0]["region"] == "WIN_STAT_AND_PRACTICAL"

    batch_file = tmp_path / "batch.json"
    dump_json_strict(
        {
            "comparisons": [
                {
                    "name": "win_case",
                    "baseline": [10.0, 10.1, 9.9, 10.2, 10.3, 9.8, 10.1, 10.0],
                    "candidate": [12.0, 12.1, 11.9, 12.2, 12.4, 11.8, 12.1, 12.0],
                },
                {
                    "name": "regress_case",
                    "baseline": [12.0, 12.1, 11.9, 12.2, 12.4, 11.8, 12.1, 12.0],
                    "candidate": [10.0, 10.1, 9.9, 10.2, 10.3, 9.8, 10.1, 10.0],
                },
            ]
        },
        batch_file,
    )
    rc_batch = main(
        ["stats-compare", str(batch_file), "--n-resamples", "1000", "--seed", "1", "--json"]
    )
    assert rc_batch == 0
    batch_payload = json.loads(capsys.readouterr().out)
    assert batch_payload["mode"] == "batch"
    regions = {c["name"]: c["region"] for c in batch_payload["comparisons"]}
    assert regions["win_case"] == "WIN_STAT_AND_PRACTICAL"
    assert regions["regress_case"] == "REGRESSION_CONFIRMED"
