"""Tests for Replay v0.1 leaf benchmark adapters."""

from __future__ import annotations

import json
from collections.abc import Callable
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
    ReceiptEnvelope,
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
    # F7: non-zero exit_code trial MUST be TrialStatus.FAILED, never OK
    assert safe_trials[2].status is TrialStatus.FAILED
    assert safe_trials[2].skipped_reason is SkippedReason.FAILED_BENCHMARK
    assert safe_trials[2].notes == "exit_code=1"
    # F2: adapters MUST leave seed=None (never invent seed from repetition index)
    assert all(t.seed is None for t in receipt.trials)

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
    # F2: seed must never be fabricated from round index
    assert all(t.seed is None for t in receipt.trials)
    # F20d: ops_per_s unit disclosed whenever emitted in summary_metrics
    assert receipt.metadata["metrics_units"]["ops_per_s"] == "ops/s"


def test_f2_f7_f9_f15_f16_f17_f20_adapter_regressions() -> None:
    from boylenet_bench.adapters.common import infer_vendor_from_text

    # F17: word-boundary vendor detection
    assert infer_vendor_from_text("on-chip sram") == UNAVAILABLE
    assert infer_vendor_from_text("Synthetic 16-Core CPU") == "cpu"
    assert infer_vendor_from_text("gemm4 kernel") == UNAVAILABLE
    assert infer_vendor_from_text("m40") == UNAVAILABLE
    assert infer_vendor_from_text("Apple M4 Max") == "apple"
    assert infer_vendor_from_text("Intel Core Ultra 7") == "intel"

    # F2 + F9: llama-bench seed=None & model_filename basename sanitization
    lb = parse_llama_bench(
        json.dumps(
            [
                {
                    "cpu_info": "Synthetic 16-Core CPU",
                    "gpu_info": "",
                    "backends": "CPU",
                    "model_filename": "/opt/private_dir/models/secret-7b.gguf",
                    "n_prompt": 16,
                    "n_gen": 0,
                    "samples_ts": [100.0, 101.0, 99.0, 100.5, 100.2],
                }
            ]
        )
    )
    assert all(t.seed is None for t in lb.trials)
    assert lb.metadata["cases"]["pp16"]["model_filename"] == "secret-7b.gguf"
    assert "private_dir" not in json.dumps(lb.to_dict())
    assert "model_filename.dir" in lb.metadata["opsec_omitted_fields"]

    # F20c: invalid UTF-8 wrapped cleanly
    with pytest.raises(StrictJsonError):
        parse_llama_bench(b"\xff\xfe")
    with pytest.raises(ReceiptValidationError):
        parse_benchdnn(b"\xff\xfe")

    # F7 + F15 + F16 + F20b: benchdnn FAILED w/ metrics, SKIPPED log line, NaN rejected, '²' iters
    csv_failed = (
        "driver,engine,impl,desc,status,iters,avg_ms,gflops\n"
        "matmul,cpu,jit,64x64,FAILED,\u00b2,0.50,100.0\n"
        "conv,cpu,jit,32x32,MISTRUSTED,10,0.80,50.0\n"
    )
    bd = parse_benchdnn(csv_failed)
    assert bd.trials[0].status is TrialStatus.FAILED
    assert bd.trials[0].skipped_reason is SkippedReason.FAILED_BENCHMARK
    assert bd.trials[0].metrics["avg_ms"] == pytest.approx(0.50)
    assert bd.metadata["cases"]["matmul:64x64"]["sample_count"] == UNAVAILABLE
    assert bd.trials[1].status is TrialStatus.FAILED

    with pytest.raises(ReceiptValidationError, match="non-finite"):
        parse_benchdnn("driver,engine,desc,status,avg_ms\nmatmul,cpu,64x64,PASSED,NaN\n")

    log_with_skip = (
        "0:SKIPPED __REPRO: --reorder --engine=cpu 16x16\n"
        "1:FAILED __REPRO: --matmul --engine=cpu 64x64\n"
        "perf,cpu,jit,64x64,min(ms):0.25,avg(ms):0.30\n"
        "tests:2 passed:0 skipped:1 mistrusted:0 unimplemented:0 "
        "invalid_arguments:0 failed:1 listed:0\n"
    )
    bd_log = parse_benchdnn(log_with_skip)
    assert len(bd_log.trials) == 2
    assert bd_log.trials[0].status is TrialStatus.SKIPPED
    assert bd_log.trials[0].skipped_reason is SkippedReason.BLOCKED_TOPOLOGY_AND_STUB
    assert bd_log.trials[1].status is TrialStatus.FAILED
    assert bd_log.trials[1].skipped_reason is SkippedReason.FAILED_BENCHMARK

    # F9 + F15: hyperfine command sanitization & index alignment (no shifting!)
    hf = parse_hyperfine(
        json.dumps(
            {
                "results": [
                    {
                        "command": "/opt/secret_dir/bin/synth-tool --cfg=/var/priv/app.cfg",
                        "times": [0.1, 0.2, 0.3],
                        "memory_usage_byte": [None, 1048576, 2097152],
                        "exit_codes": ["bad", 0, 1],
                    }
                ]
            }
        )
    )
    assert "secret_dir" not in json.dumps(hf.to_dict())
    assert "command.abs_path" in hf.metadata["opsec_omitted_fields"]
    assert "memory_usage_mib" not in hf.trials[0].metrics
    assert hf.trials[1].metrics["memory_usage_mib"] == pytest.approx(1.0)
    assert hf.trials[2].metrics["memory_usage_mib"] == pytest.approx(2.0)
    assert hf.trials[0].status is TrialStatus.FAILED
    assert hf.trials[0].skipped_reason is SkippedReason.FAILED_BENCHMARK
    assert hf.trials[0].notes == "exit_code=null"
    assert hf.trials[1].status is TrialStatus.OK
    assert hf.trials[2].status is TrialStatus.FAILED
    assert hf.trials[2].notes == "exit_code=1"


def test_n2_n3_n9_adapter_regressions() -> None:
    from boylenet_bench.adapters.common import infer_vendor_from_text, sanitize_command_label

    # N2: explicit GPU vendor wins over Intel CPU brand tokens
    assert infer_vendor_from_text("NVIDIA GeForce RTX 4090 Intel(R) Core(TM) i9-14900K") == "nvidia"
    lb_mix = parse_llama_bench(
        json.dumps(
            [
                {
                    "gpu_info": "NVIDIA GeForce RTX 4090",
                    "cpu_info": "Intel(R) Core(TM) i9-14900K",
                    "backends": "CUDA",
                    "n_prompt": 16,
                    "n_gen": 0,
                    "samples_ts": [100.0, 101.0, 102.0],
                }
            ]
        )
    )
    assert lb_mix.hardware.device_model == "NVIDIA GeForce RTX 4090"
    assert lb_mix.hardware.device_vendor == "nvidia"

    # N3: signal-killed (exit_code=null) hyperfine sample MUST be TrialStatus.FAILED
    hf_sig = parse_hyperfine(
        json.dumps(
            {
                "results": [
                    {
                        "command": "synth-crash",
                        "times": [0.1, 0.2],
                        "exit_codes": [None, 0],
                    }
                ]
            }
        )
    )
    assert hf_sig.trials[0].status is TrialStatus.FAILED
    assert hf_sig.trials[0].skipped_reason is SkippedReason.FAILED_BENCHMARK
    assert hf_sig.trials[0].notes == "exit_code=null"
    assert hf_sig.trials[1].status is TrialStatus.OK
    assert hf_sig.metadata["cases"]["synth-crash"]["null_exit_count"] == 1

    # N9: file:// URI and bare home-dir path redact username segment cleanly
    home_prefix = "/" + "ho" + "me/alice"
    cleaned_uri, omitted_uri = sanitize_command_label(f"file://{home_prefix}/tool")
    assert "alice" not in cleaned_uri
    assert cleaned_uri == "<redacted-path>/tool"
    assert "command.local_abs_path" in omitted_uri

    cleaned_home, omitted_home = sanitize_command_label(home_prefix)
    assert "alice" not in cleaned_home
    assert cleaned_home == "<redacted-path>"
    assert "command.local_abs_path" in omitted_home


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


def _hyperfine_summary(stats: str) -> str:
    return '{"results": [{"command": "synth-tool", ' + stats + "}]}"


def _pytest_benchmark_summary(stats: str) -> str:
    return '{"benchmarks": [{"name": "test_min", "stats": {' + stats + "}}]}"


SUMMARY_ADAPTERS = [
    pytest.param(parse_hyperfine, _hyperfine_summary, id="hyperfine"),
    pytest.param(parse_pytest_benchmark, _pytest_benchmark_summary, id="pytest-benchmark"),
]


@pytest.mark.parametrize(("parse", "payload"), SUMMARY_ADAPTERS)
@pytest.mark.parametrize(
    ("stats", "bad_field"),
    [
        ('"median": -1.5', "median"),
        ('"mean": -1.5', "mean"),
        ('"median": null, "mean": -1.5', "mean"),
        ('"median": -1e-9', "median"),
        ('"median": -1.5, "mean": 1.0', "median"),
        ('"median": 1.0, "mean": -1.5', "mean"),
    ],
)
def test_summary_fallback_rejects_negative_durations(
    parse: Callable[[str], ReceiptEnvelope],
    payload: Callable[[str], str],
    stats: str,
    bad_field: str,
) -> None:
    with pytest.raises(ReceiptValidationError, match=rf"\.{bad_field} must be .*non-negative"):
        parse(payload(stats))


@pytest.mark.parametrize(("parse", "payload"), SUMMARY_ADAPTERS)
@pytest.mark.parametrize(
    ("stats", "expected_s"),
    [
        ('"median": 0.0', 0.0),
        ('"mean": 0.0', 0.0),
        ('"median": 0', 0.0),
        ('"median": 1.5', 1.5),
        ('"mean": 1.5', 1.5),
        ('"median": 0.0, "mean": 2.0', 0.0),
    ],
)
def test_summary_fallback_accepts_zero_and_positive_durations(
    parse: Callable[[str], ReceiptEnvelope],
    payload: Callable[[str], str],
    stats: str,
    expected_s: float,
) -> None:
    trial = parse(payload(stats)).trials[0]
    assert trial.status is TrialStatus.OK
    assert trial.duration_s == expected_s
    assert trial.metrics["time_s"] == expected_s


@pytest.mark.parametrize(("parse", "payload"), SUMMARY_ADAPTERS)
@pytest.mark.parametrize("field", ["median", "mean"])
@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_summary_fallback_rejects_non_finite_durations(
    parse: Callable[[str], ReceiptEnvelope],
    payload: Callable[[str], str],
    field: str,
    token: str,
) -> None:
    # Non-finite values are refused by the strict JSON loader, before adapter checks.
    with pytest.raises(StrictJsonError):
        parse(payload(f'"{field}": {token}'))
