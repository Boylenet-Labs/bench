# boylenet-bench

**Shared, zero-dependency reproducibility primitives for Boylenet Labs benchmarks — strict receipts, honest paired statistics, OPSEC hygiene, and drift-checked claims.**

`boylenet-bench` is a lightweight Python 3.12+ library and CLI with zero mandatory runtime dependencies (optional `PyYAML` extra for YAML claim manifests). It standardizes the verification plumbing across Boylenet Labs repositories so benchmark receipts, statistical verdicts, documentation claims, and publication hygiene follow one auditable contract.

## Modules

- **`boylenet_bench.receipts`** — Strict RFC 8259 JSON loader and atomic writer (`allow_nan=False`, duplicate-key rejection via `object_pairs_hook`), typed receipt envelope schemas (`HardwareMetadata`, `NvmlThermalSummary`, `RaplPowerSummary`, `BenchmarkTrial`, `ReceiptEnvelope`), canonical `SkippedReason` enum (`SKIPPED_VRAM_SPILL`, `SKIPPED_THERMAL`, `REJECTED_THERMAL_THROTTLE`, `BLOCKED_TOPOLOGY_AND_STUB`), explicit separation of RAPL `pkg`/`psys` domains from external wall meters, and exact binary unit conversion (`mib_to_gib(mib) = mib / 1024.0`) with decimal-slip detection.
- **`boylenet_bench.stats`** — Pure-stdlib deterministic paired statistics engine: `median`, `iqr`, `mad`, seeded paired bootstrap 95% confidence intervals, exact/asymptotic two-sided Wilcoxon signed-rank test (`wilcox` and `pratt` zero handling), Holm–Bonferroni step-down `p_holm` adjuster, and four-state operating-region classifier (`WIN_STAT_AND_PRACTICAL`, `WIN_STAT_MARGINAL`, `INCONCLUSIVE`, `REGRESSION_CONFIRMED`).
- **`boylenet_bench.llm_eval`** — Pure-stdlib statistical evaluation and byte-iso regression gate for LLM quantization, KV-cache, and passkey-retrieval experiments: Wilson score binomial intervals (`wilson_ci`), overflow-safe log-space exact two-sided McNemar test (`mcnemar_exact`), deterministic paired bootstrap (`paired_bootstrap_ci`, re-exported at top level as `llm_paired_bootstrap_ci` to preserve `boylenet_bench.stats.paired_bootstrap_ci`), and combined byte-budget parity evaluation (`evaluate_byte_iso_arms`, `evaluate_llm_eval_file`).
- **`boylenet_bench.abba_audit`** — Pure-stdlib paired AB and 4-phase ABBA thermal-balance and clock-throttle audit gate (`AbbaArmSample`, `AbbaAuditPolicy`, `AbbaConditionAudit`, `AbbaSuiteAudit`, `audit_abba_condition`, `audit_abba_suite`, `audit_abba_file`). Detects thermal ceiling breaches, throttle events, paired temperature imbalance, SM clock asymmetry, 4-phase ABBA monotonic order drift, burn-in floor violations, insufficient paired conditions, and suite-wide systematic directional clock skew with fail-closed admissibility and anti-forgery dataclass invariants.
- **`boylenet_bench.opsec`** — Thirteen-class OPSEC and publication-hygiene scanner (`private_ipv4`, `partial_lan_octet`, `internal_hostname`, `internal_username`, `local_abs_path`, `mac_address`, `enx_mac`, `gpu_uuid`, `secret_token`, `banned_hype`, `pending_marker`, `non_noreply_email`, `symlink_check`) with secret redaction in findings and built-in `--self-test` positive and negative controls.
- **`boylenet_bench.drift`** — Declarative JSON/YAML README-vs-Receipt drift checker verifying headline claims match raw strict-JSON receipts within explicit tolerances and unit conversions, with a built-in mutation self-test proving drifted numbers, decimal slips, and missing claims fail.
- **`boylenet_bench.replay`** — Replay v0.1 git-commit regression tracking (`compare_receipts` with paired Wilcoxon / unpaired Mann–Whitney U, deterministic bootstrap 95% CIs, Holm–Bonferroni correction, 4-state `OperatingRegion` verdicts, Markdown diff tables, exit code `2` only on `REGRESSION_CONFIRMED`), safe dry-run isolated-worktree `bisect-plan` / `run_bisect`, and fail-closed `ThermalGateConfig` purity gating (`max_start_temp_c`, `require_pstate="P8"`, `require_zero_sw_thermal_slowdown=True`).
- **`boylenet_bench.adapters`** — Zero-invention leaf benchmark adapters converting `llama-bench` (JSON/JSONL), `oneDNN benchdnn` (CSV/keyed perf log), `hyperfine` (JSON), and `pytest-benchmark` (JSON, omitting `machine_info.node`) into validated strict-JSON receipts with explicit `UNAVAILABLE` disclosures.
- **`boylenet_bench.exporters`** — Bencher Metric Format (BMF) JSON exporter (`export_bmf`, `validate_bmf`) preserving exact bounds invariants without fabricating intervals for single-sample runs.
- **`boylenet_bench.cli`** — Unified `boylenet-bench` command-line entrypoint.

## Installation

```bash
pip install -e .
# With optional YAML claim binding support and dev tools:
pip install -e ".[dev]"
```

## CLI Usage

```bash
# 1. Validate benchmark receipts (strict RFC 8259 + schema + RAPL wall-meter invariant)
boylenet-bench validate-receipts examples/sample_receipt.json

# 2. Run OPSEC detector self-test and scan a repository
boylenet-bench opsec-check --self-test
boylenet-bench opsec-check .

# 3. Run drift checker mutation self-test and verify README claims against receipts
boylenet-bench drift-check --self-test
boylenet-bench drift-check examples/sample_claims.json

# 4. Run deterministic paired statistical comparison (single pair or Holm-adjusted batch)
boylenet-bench stats-compare pair_input.json --lower-is-better --min-rel-effect 0.05 --seed 0

# 5. Evaluate two LLM arms at a matched byte-per-entry budget (Wilson + McNemar + bootstrap)
boylenet-bench llm-eval examples/sample_llm_eval.json
boylenet-bench llm-eval examples/sample_llm_eval.json --json

# 6. Audit paired AB / 4-phase ABBA benchmark telemetry for thermal and clock confounders
boylenet-bench abba-audit examples/sample_abba_audit.json
boylenet-bench abba-audit examples/sample_abba_audit.json --json

# 7. Replay v0.1: adapt leaf outputs, compare commits, check thermals, plan bisect, export BMF
boylenet-bench replay adapt --adapter llama-bench --input bench.json --out receipt.json
boylenet-bench replay compare --baseline base.json --candidate cand.json --practical-pct 3.0 \
  --json-out diff.json --md-out diff.md
boylenet-bench replay check-thermal telemetry.json --max-start-temp-c 55.0 --require-pstate P8
boylenet-bench replay bisect-plan --repo . --good <good_ref> --bad <bad_ref> \
  --bench-cmd "python3 bench.py" --dry-run
boylenet-bench replay export-bmf receipt.json --out bmf.json
```

Add `--json` to any subcommand for strict RFC 8259 machine-readable output.

Project-specific OPSEC deny lists can be passed via `--deny-username`, `--deny-hostname`, `--deny-octet`, or environment variables (`BOYLENET_OPSEC_DENY_USERNAMES`, `BOYLENET_OPSEC_DENY_HOSTNAMES`, `BOYLENET_OPSEC_DENY_OCTETS`, `BOYLENET_OPSEC_ALLOW_EMAIL_DOMAINS`) without embedding private values in public configs.

## Python Quickstart

```python
from boylenet_bench import (
    PracticalThreshold,
    check_binary_vs_decimal_slip,
    compare_paired,
    mib_to_gib,
    validate_receipt_file,
)

receipt = validate_receipt_file("examples/sample_receipt.json")
assert mib_to_gib(24576.0) == 24.0
assert check_binary_vs_decimal_slip(24576.0, 24.0).ok

result = compare_paired(
    baseline=[10.2, 10.0, 10.1, 10.3, 9.9, 10.2],
    candidate=[11.4, 11.2, 11.5, 11.6, 11.1, 11.3],
    name="decode_tok_s",
    threshold=PracticalThreshold(min_rel_effect=0.05, alpha=0.05, higher_is_better=True),
    seed=42,
)
print(result.region.value, result.wilcoxon.p_value, result.bootstrap_ci.ci_low)
```

## Power & Unit Conventions

- **RAPL vs Wall Power**: `RaplPowerSummary` requires `includes_wall_overhead=False` for `rapl_pkg` and `rapl_psys` and forbids wall/PSU/AC domain labels on RAPL records. External wall meters (`external_wall_meter`) require `includes_wall_overhead=True`.
- **Binary Units**: Memory capacities use exact IEC binary conversion (`1 GiB = 1024 MiB`, `1 MiB = 1024^2 bytes`). `check_binary_vs_decimal_slip` flags both `MiB / 1000` (+2.4%) and `bytes / 1e9` (+7.37%) slips.
- **No Unflagged Thermal Throttling**: `validate_receipt_file` rejects `status="ok"` trials when NVML records throttling unless `--allow-throttled-ok` is passed explicitly.

## Verification

```bash
ruff check src tests
ruff format --check src tests
mypy
pytest -v
boylenet-bench opsec-check --self-test
boylenet-bench opsec-check .
boylenet-bench drift-check --self-test
boylenet-bench validate-receipts examples/sample_receipt.json
boylenet-bench drift-check examples/sample_claims.json
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
