"""Tests for Replay v0.1 leaf benchmark adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boylenet_bench.adapters import (
    UNAVAILABLE,
    adapt_file,
    parse_benchdnn,
    parse_benchdnn_file,
    parse_hyperfine,
    parse_hyperfine_file,
    parse_llama_bench,
    parse_llama_bench_file,
    parse_pytest_benchmark,
    parse_pytest_benchmark_file,
)
from boylenet_bench.receipts import (
    ReceiptValidationError,
    SkippedReason,
    StrictJsonError,
    TrialStatus,
    dumps_json_strict,
    loads_json_strict,
    validate_receipt_file,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "replay"


def test_llama_bench_json_with_samples_roundtrip(tmp_path: Path) -> None:
    receipt = parse_llama_bench_file(FIXTURES / "llama_bench_sample.json", variant="cand")
    assert receipt.git_sha == "a1b2c3d4e5f6"
    assert receipt.hardware.device_vendor == "nvidia"
    assert receipt.hardware.cpu_model == "Synthetic 16-Core CPU"
    assert len(receipt.trials) == 6
    assert {t.workload for t in receipt.trials} == {"pp512", "tg128"}
    assert all(t.variant == "cand" for t in receipt.trials)
    assert receipt.metadata["cases"]["pp512"]["sample_count"] == 3
    assert receipt.metadata["cases"]["pp512"]["model_size_mib"] == pytest.approx(4096.0)
    assert receipt.metadata["metrics_units"]["throughput_tok_s"] == "tokens/s"
    assert receipt.metadata["metrics_units"]["duration_ms"] == "ms"
    assert "nvml_thermal" in receipt.metadata["unavailable_fields"]
    assert "rapl_power" in receipt.metadata["unavailable_fields"]

    out = tmp_path / "llama_receipt.json"
    receipt.save(out)
    reloaded = validate_receipt_file(out)
    assert reloaded.run_id == receipt.run_id
    assert len(reloaded.trials) == 6


def test_llama_bench_jsonl_summary_marks_unavailable_sample_count() -> None:
    receipt = parse_llama_bench_file(FIXTURES / "llama_bench_sample.jsonl")
    assert receipt.git_sha == "f0e1d2c3b4a5"
    assert receipt.hardware.device_vendor == "cpu"
    assert len(receipt.trials) == 2
    assert receipt.metadata["source_format"] == "jsonl"
    assert receipt.metadata["cases"]["pp128"]["sample_count"] == UNAVAILABLE
    assert receipt.metadata["cases"]["pp128"]["model_filename"] == UNAVAILABLE
    assert receipt.metadata["cases"]["pp128"]["model_size_mib"] == UNAVAILABLE
    assert "samples_ts/samples_ns unavailable" in (receipt.trials[0].notes or "")


def test_llama_bench_rejects_nan_and_duplicate_keys() -> None:
    with pytest.raises(StrictJsonError):
        parse_llama_bench('[{"avg_ts": NaN, "n_prompt": 16}]')
    with pytest.raises(StrictJsonError):
        parse_llama_bench('[{"avg_ts": 10.0, "avg_ts": 11.0, "n_prompt": 16}]')
    with pytest.raises(ReceiptValidationError):
        parse_llama_bench('[{"n_prompt": 16}]')


def test_benchdnn_csv_preserves_units_and_skipped_row(tmp_path: Path) -> None:
    receipt = parse_benchdnn_file(FIXTURES / "benchdnn_sample.csv")
    assert receipt.git_sha == "deadbeef1234"
    assert receipt.hardware.device_vendor == "cpu"
    assert receipt.metadata["source_format"] == "csv"
    assert len(receipt.trials) == 3

    by_status = [t.status for t in receipt.trials]
    assert by_status == [TrialStatus.OK, TrialStatus.OK, TrialStatus.SKIPPED]
    assert receipt.trials[2].skipped_reason is SkippedReason.BLOCKED_TOPOLOGY_AND_STUB
    assert receipt.trials[0].metrics["avg_ms"] == pytest.approx(0.45)
    assert receipt.trials[0].metrics["gflops"] == pytest.approx(4772.2)
    assert receipt.metadata["metrics_units"]["avg_ms"] == "ms"
    assert receipt.metadata["metrics_units"]["gflops"] == "GFLOP/s"
    assert receipt.metadata["metrics_units"]["gb_s"] == "GB/s"
    assert receipt.metadata["cases"]["matmul:1024x1024:1024x1024"]["sample_count"] == 50

    out = tmp_path / "benchdnn_receipt.json"
    receipt.save(out)
    assert len(validate_receipt_file(out).trials) == 3


def test_benchdnn_log_parses_keyed_perf_lines() -> None:
    receipt = parse_benchdnn_file(FIXTURES / "benchdnn_sample.log")
    assert receipt.git_sha == "cafebabe5678"
    assert receipt.metadata["source_format"] == "log"
    assert len(receipt.trials) == 2
    assert receipt.trials[0].workload == "matmul:512x512:512x512"
    assert receipt.trials[0].metrics["min_ms"] == pytest.approx(0.125)
    assert receipt.trials[0].metrics["gops"] == pytest.approx(1917.4)
    assert receipt.trials[0].metrics["gb_s"] == pytest.approx(22.5)
    assert receipt.metadata["cases"]["matmul:512x512:512x512"]["sample_count"] == UNAVAILABLE
    with pytest.raises(ReceiptValidationError):
        parse_benchdnn("unrelated log line without perf metrics\n")


def test_hyperfine_preserves_seconds_mib_exit_codes_and_unavailable_hw() -> None:
    receipt = parse_hyperfine_file(FIXTURES / "hyperfine_sample.json")
    assert receipt.git_sha == UNAVAILABLE
    assert receipt.hardware.device_model == UNAVAILABLE
    assert receipt.hardware.device_vendor == UNAVAILABLE
    assert "git_sha" in receipt.metadata["unavailable_fields"]
    assert "hardware.device_model" in receipt.metadata["unavailable_fields"]
    assert len(receipt.trials) == 10

    fast_trials = [t for t in receipt.trials if "mode=fast" in t.workload]
    assert len(fast_trials) == 5
    assert fast_trials[0].metrics["memory_usage_mib"] == pytest.approx(16.0)
    assert receipt.metadata["metrics_units"] == {"time_s": "s", "memory_usage_mib": "MiB"}

    safe_label = "synth-encode --mode=safe"
    assert receipt.metadata["cases"][safe_label]["nonzero_exit_count"] == 1
    safe_trials = [t for t in receipt.trials if t.workload == safe_label]
    assert safe_trials[2].notes == "exit_code=1"

    strict_text = dumps_json_strict(receipt.to_dict())
    assert loads_json_strict(strict_text)["git_sha"] == UNAVAILABLE


def test_hyperfine_rejects_bad_inputs() -> None:
    with pytest.raises(StrictJsonError):
        parse_hyperfine('{"results": [{"command": "x", "times": [Infinity]}]}')
    with pytest.raises(ReceiptValidationError):
        parse_hyperfine('{"results": []}')


def test_pytest_benchmark_redacts_node_and_preserves_commit_and_samples() -> None:
    receipt = parse_pytest_benchmark_file(FIXTURES / "pytest_benchmark_sample.json")
    assert receipt.git_sha == "0123456789abcdef0123456789abcdef01234567"
    assert receipt.hardware.device_vendor == "cpu"
    assert receipt.hardware.cpu_model == "Synthetic 8-Core CPU"
    assert receipt.hardware.os_kernel == "Linux 6.x"
    assert receipt.metadata["datetime_tz_assumed_utc"] is True
    assert "machine_info.node" in receipt.metadata["opsec_omitted_fields"]
    assert "synthetic-ci-runner" not in json.dumps(receipt.to_dict())
    assert len(receipt.trials) == 5
    assert receipt.metadata["cases"]["tests/test_codec.py::test_pack_tensor"]["rounds"] == 5
    assert receipt.metadata["cases"]["tests/test_codec.py::test_pack_tensor"]["sample_count"] == 5
    assert receipt.summary_metrics["ops_per_s"] == pytest.approx(833.33)
    assert "time_s" in receipt.trials[0].metrics
    assert "ops_per_s" not in receipt.trials[0].metrics  # No invented per-sample ops

    no_meta = parse_pytest_benchmark(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "name": "test_min",
                        "stats": {"median": 0.05},
                    }
                ]
            }
        )
    )
    assert no_meta.git_sha == UNAVAILABLE
    assert no_meta.hardware.device_model == UNAVAILABLE
    assert no_meta.metadata["cases"]["test_min"]["sample_count"] == UNAVAILABLE


def test_adapt_file_dispatch_all_four() -> None:
    r1 = adapt_file("llama-bench", FIXTURES / "llama_bench_sample.json")
    r2 = adapt_file("benchdnn", FIXTURES / "benchdnn_sample.csv")
    r3 = adapt_file("hyperfine", FIXTURES / "hyperfine_sample.json")
    r4 = adapt_file("pytest-benchmark", FIXTURES / "pytest_benchmark_sample.json")
    assert [
        r1.metadata["source_adapter"],
        r2.metadata["source_adapter"],
        r3.metadata["source_adapter"],
        r4.metadata["source_adapter"],
    ] == ["llama-bench", "benchdnn", "hyperfine", "pytest-benchmark"]
