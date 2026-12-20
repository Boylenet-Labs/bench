"""Leaf benchmark adapters converting external outputs into validated receipts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from boylenet_bench.adapters.benchdnn import parse_benchdnn, parse_benchdnn_file
from boylenet_bench.adapters.common import UNAVAILABLE
from boylenet_bench.adapters.hyperfine import parse_hyperfine, parse_hyperfine_file
from boylenet_bench.adapters.llama_bench import parse_llama_bench, parse_llama_bench_file
from boylenet_bench.adapters.pytest_benchmark import (
    parse_pytest_benchmark,
    parse_pytest_benchmark_file,
)
from boylenet_bench.receipts import ReceiptEnvelope

AdapterName = Literal["llama-bench", "benchdnn", "hyperfine", "pytest-benchmark"]

ADAPTER_NAMES: tuple[AdapterName, ...] = (
    "llama-bench",
    "benchdnn",
    "hyperfine",
    "pytest-benchmark",
)


def adapt_file(
    adapter: AdapterName,
    path: Path | str,
    *,
    run_id: str | None = None,
    variant: str = "default",
    git_sha: str | None = None,
    repo: str | None = None,
    created_utc: str | None = None,
) -> ReceiptEnvelope:
    """Dispatch a leaf benchmark output file to the matching adapter."""
    if adapter == "llama-bench":
        return parse_llama_bench_file(
            path,
            run_id=run_id,
            variant=variant,
            git_sha=git_sha,
            repo=repo,
            created_utc=created_utc,
        )
    if adapter == "benchdnn":
        return parse_benchdnn_file(
            path,
            run_id=run_id,
            variant=variant,
            git_sha=git_sha,
            repo=repo,
            created_utc=created_utc,
        )
    if adapter == "hyperfine":
        return parse_hyperfine_file(
            path,
            run_id=run_id,
            variant=variant,
            git_sha=git_sha,
            repo=repo,
            created_utc=created_utc,
        )
    if adapter == "pytest-benchmark":
        return parse_pytest_benchmark_file(
            path,
            run_id=run_id,
            variant=variant,
            git_sha=git_sha,
            repo=repo,
            created_utc=created_utc,
        )
    raise ValueError(f"Unsupported adapter: {adapter!r}")


__all__ = [
    "ADAPTER_NAMES",
    "UNAVAILABLE",
    "AdapterName",
    "adapt_file",
    "parse_benchdnn",
    "parse_benchdnn_file",
    "parse_hyperfine",
    "parse_hyperfine_file",
    "parse_llama_bench",
    "parse_llama_bench_file",
    "parse_pytest_benchmark",
    "parse_pytest_benchmark_file",
]
