"""README-vs-Receipt drift checker supporting declarative JSON and YAML claim bindings."""

from __future__ import annotations

import math
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from boylenet_bench.receipts import (
    ReceiptValidationError,
    bytes_to_gib,
    bytes_to_mib,
    dump_json_strict,
    gib_to_mib,
    load_json_strict,
    mib_to_gib,
)

CLAIMS_SCHEMA_VERSION: Final[str] = "boylenet-bench-claims/v1"

UnitConversion = Literal[
    "none",
    "mib_to_gib",
    "gib_to_mib",
    "bytes_to_mib",
    "bytes_to_gib",
    "percent",
    "s_to_ms",
    "ms_to_s",
]

_CONVERTERS: Final[dict[str, Callable[[float], float]]] = {
    "none": lambda x: x,
    "mib_to_gib": mib_to_gib,
    "gib_to_mib": gib_to_mib,
    "bytes_to_mib": bytes_to_mib,
    "bytes_to_gib": bytes_to_gib,
    "percent": lambda x: x * 100.0,
    "s_to_ms": lambda x: x * 1000.0,
    "ms_to_s": lambda x: x / 1000.0,
}

_PATH_FULL_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[A-Za-z0-9_-]+|\[\d+\])(?:\.[A-Za-z0-9_-]+|\[\d+\])*$"
)
_PATH_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"([A-Za-z0-9_-]+)|\[(\d+)\]")


class DriftConfigError(ValueError):
    """Raised when a declarative claim binding file is malformed or unsupported."""


def _load_yaml_strict(path: Path) -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise DriftConfigError(
            "YAML claim bindings require PyYAML. Install with: pip install 'boylenet-bench[yaml]'"
        ) from exc

    class _UniqueKeySafeLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(
        loader: _UniqueKeySafeLoader,
        node: yaml.MappingNode,
        deep: bool = False,
    ) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)  # type: ignore[no-untyped-call]
            if not isinstance(key, str):
                raise DriftConfigError(
                    f"{path}: YAML mapping keys must be strings, got {type(key).__name__}"
                )
            if key in mapping:
                raise DriftConfigError(f"{path}: Duplicate YAML mapping key: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=deep)  # type: ignore[no-untyped-call]
        return mapping

    _UniqueKeySafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _construct_mapping,
    )

    try:
        raw = path.read_text(encoding="utf-8")
        return yaml.load(raw, Loader=_UniqueKeySafeLoader)
    except DriftConfigError:
        raise
    except (OSError, yaml.YAMLError) as exc:
        raise DriftConfigError(f"Failed to parse YAML claims file {path}: {exc}") from exc


def _load_claims_document(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return load_json_strict(path)
    if suffix in {".yaml", ".yml"}:
        return _load_yaml_strict(path)
    raise DriftConfigError(
        f"Unsupported claims file extension {suffix!r}; expected .json, .yaml, or .yml"
    )


def _extract_metric(data: Any, metric_path: str) -> float:
    if not isinstance(metric_path, str) or not _PATH_FULL_RE.match(metric_path):
        raise DriftConfigError(f"Invalid metric_path syntax: {metric_path!r}")
    current: Any = data
    for match in _PATH_TOKEN_RE.finditer(metric_path):
        key = match.group(1)
        idx_str = match.group(2)
        if key is not None:
            if not isinstance(current, Mapping) or key not in current:
                raise KeyError(f"Key {key!r} not found while resolving metric_path {metric_path!r}")
            current = current[key]
        else:
            idx = int(idx_str)
            if not isinstance(current, list) or idx >= len(current):
                raise IndexError(
                    f"Index [{idx}] out of range while resolving metric_path {metric_path!r}"
                )
            current = current[idx]
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        raise ValueError(
            f"metric_path {metric_path!r} resolved to non-numeric "
            f"{type(current).__name__}: {current!r}"
        )
    fval = float(current)
    if not math.isfinite(fval):
        raise ValueError(f"metric_path {metric_path!r} resolved to non-finite value: {current!r}")
    return fval


def _require_nonneg_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DriftConfigError(f"{name} must be a non-negative real number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise DriftConfigError(f"{name} must be finite and >= 0, got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class ClaimBinding:
    """Declarative binding linking a README numeric claim to a JSON receipt field."""

    claim_id: str
    receipt: str
    metric_path: str
    pattern: str
    capture_group: int = 1
    abs_tol: float = 0.0
    rel_tol: float = 0.0
    unit_conversion: UnitConversion = "none"
    expected_occurrences: int = 1
    description: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.claim_id, str) or not self.claim_id.strip():
            raise DriftConfigError("claim.id must be a non-empty string")
        if not isinstance(self.receipt, str) or not self.receipt.strip():
            raise DriftConfigError(f"claim {self.claim_id!r}: receipt must be a non-empty string")
        if not isinstance(self.metric_path, str) or not self.metric_path.strip():
            raise DriftConfigError(
                f"claim {self.claim_id!r}: metric_path must be a non-empty string"
            )
        try:
            compiled = re.compile(self.pattern)
        except re.error as exc:
            raise DriftConfigError(
                f"claim {self.claim_id!r}: invalid regex {self.pattern!r}: {exc}"
            ) from exc
        if isinstance(self.capture_group, bool) or not (0 <= self.capture_group <= compiled.groups):
            raise DriftConfigError(
                f"claim {self.claim_id!r}: capture_group={self.capture_group} out of range "
                f"[0, {compiled.groups}]"
            )
        _require_nonneg_real(self.abs_tol, f"claim {self.claim_id!r}.abs_tol")
        _require_nonneg_real(self.rel_tol, f"claim {self.claim_id!r}.rel_tol")
        if self.unit_conversion not in _CONVERTERS:
            allowed = ", ".join(sorted(_CONVERTERS))
            raise DriftConfigError(
                f"claim {self.claim_id!r}: unsupported unit_conversion {self.unit_conversion!r}; "
                f"expected one of: {allowed}"
            )
        if isinstance(self.expected_occurrences, bool) or self.expected_occurrences < 1:
            raise DriftConfigError(f"claim {self.claim_id!r}: expected_occurrences must be >= 1")

    @classmethod
    def from_dict(cls, data: Any) -> ClaimBinding:
        if not isinstance(data, Mapping):
            raise DriftConfigError("Each claim entry must be a mapping")
        required = frozenset({"id", "receipt", "metric_path", "pattern"})
        optional = frozenset(
            {
                "capture_group",
                "abs_tol",
                "rel_tol",
                "unit_conversion",
                "expected_occurrences",
                "description",
            }
        )
        keys = set(data.keys())
        missing = sorted(required - keys)
        if missing:
            raise DriftConfigError(f"Claim entry missing required fields: {', '.join(missing)}")
        unknown = sorted(keys - required - optional)
        if unknown:
            raise DriftConfigError(f"Claim entry contains unknown fields: {', '.join(unknown)}")
        return cls(
            claim_id=data["id"],
            receipt=data["receipt"],
            metric_path=data["metric_path"],
            pattern=data["pattern"],
            capture_group=data.get("capture_group", 1),
            abs_tol=data.get("abs_tol", 0.0),
            rel_tol=data.get("rel_tol", 0.0),
            unit_conversion=data.get("unit_conversion", "none"),
            expected_occurrences=data.get("expected_occurrences", 1),
            description=data.get("description"),
        )


@dataclass(frozen=True, slots=True)
class ClaimResult:
    """Verification outcome for a single README-vs-Receipt claim."""

    claim_id: str
    status: Literal["ok", "drift", "missing", "ambiguous", "error"]
    expected: float | None
    claimed: float | None
    abs_error: float | None
    rel_error: float | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "status": self.status,
            "expected": self.expected,
            "claimed": self.claimed,
            "abs_error": self.abs_error,
            "rel_error": self.rel_error,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class DriftReport:
    """Aggregate report produced by check_drift."""

    passed: bool
    readme_path: str
    claims_path: str
    results: tuple[ClaimResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "readme_path": self.readme_path,
            "claims_path": self.claims_path,
            "total": len(self.results),
            "ok": sum(1 for r in self.results if r.status == "ok"),
            "failed": sum(1 for r in self.results if r.status != "ok"),
            "results": [r.to_dict() for r in self.results],
        }


@dataclass(frozen=True, slots=True)
class DriftSelfTestResult:
    """Outcome of built-in mutation self-test proving drifted numbers fail."""

    passed: bool
    baseline_passed: bool
    numeric_drift_caught: bool
    decimal_slip_caught: bool
    missing_claim_caught: bool
    duplicate_json_rejected: bool
    duplicate_yaml_rejected: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "baseline_passed": self.baseline_passed,
            "numeric_drift_caught": self.numeric_drift_caught,
            "decimal_slip_caught": self.decimal_slip_caught,
            "missing_claim_caught": self.missing_claim_caught,
            "duplicate_json_rejected": self.duplicate_json_rejected,
            "duplicate_yaml_rejected": self.duplicate_yaml_rejected,
        }


def _parse_claims_manifest(path: Path) -> tuple[str, list[ClaimBinding]]:
    doc = _load_claims_document(path)
    if not isinstance(doc, Mapping):
        raise DriftConfigError(f"{path}: Claims document must be a mapping")
    required = frozenset({"schema_version", "readme", "claims"})
    keys = set(doc.keys())
    missing = sorted(required - keys)
    if missing:
        raise DriftConfigError(f"{path}: Missing required top-level fields: {', '.join(missing)}")
    unknown = sorted(keys - required)
    if unknown:
        raise DriftConfigError(f"{path}: Unknown top-level fields: {', '.join(unknown)}")
    if doc["schema_version"] != CLAIMS_SCHEMA_VERSION:
        raise DriftConfigError(
            f"{path}: Unsupported schema_version {doc['schema_version']!r}; "
            f"expected {CLAIMS_SCHEMA_VERSION!r}"
        )
    readme_rel = doc["readme"]
    if not isinstance(readme_rel, str) or not readme_rel.strip():
        raise DriftConfigError(f"{path}: readme must be a non-empty string")
    raw_claims = doc["claims"]
    if not isinstance(raw_claims, list) or not raw_claims:
        raise DriftConfigError(f"{path}: claims must be a non-empty list")
    bindings = [ClaimBinding.from_dict(item) for item in raw_claims]
    seen: set[str] = set()
    for binding in bindings:
        if binding.claim_id in seen:
            raise DriftConfigError(f"{path}: Duplicate claim id {binding.claim_id!r}")
        seen.add(binding.claim_id)
    return readme_rel, bindings


def check_drift(
    claims_path: Path | str, *, readme_override: Path | str | None = None
) -> DriftReport:
    """Validate declarative README claims against raw strict-JSON receipt files."""
    manifest_file = Path(claims_path)
    readme_rel, bindings = _parse_claims_manifest(manifest_file)
    base_dir = manifest_file.resolve().parent
    readme_file = Path(readme_override) if readme_override is not None else (base_dir / readme_rel)
    readme_text = readme_file.read_text(encoding="utf-8")

    receipt_cache: dict[Path, Any] = {}
    results: list[ClaimResult] = []
    for binding in bindings:
        receipt_file = Path(binding.receipt)
        if not receipt_file.is_absolute():
            receipt_file = base_dir / receipt_file
        receipt_file = receipt_file.resolve()

        try:
            if receipt_file not in receipt_cache:
                receipt_cache[receipt_file] = load_json_strict(receipt_file)
            raw_expected = _extract_metric(receipt_cache[receipt_file], binding.metric_path)
            expected = _CONVERTERS[binding.unit_conversion](raw_expected)
        except (OSError, ValueError, KeyError, IndexError, ReceiptValidationError) as exc:
            results.append(
                ClaimResult(
                    claim_id=binding.claim_id,
                    status="error",
                    expected=None,
                    claimed=None,
                    abs_error=None,
                    rel_error=None,
                    message=f"Failed reading receipt metric {binding.metric_path!r}: {exc}",
                )
            )
            continue

        matches = list(re.finditer(binding.pattern, readme_text, flags=re.MULTILINE))
        if not matches:
            results.append(
                ClaimResult(
                    claim_id=binding.claim_id,
                    status="missing",
                    expected=expected,
                    claimed=None,
                    abs_error=None,
                    rel_error=None,
                    message=f"Pattern did not match README: {binding.pattern!r}",
                )
            )
            continue
        if len(matches) != binding.expected_occurrences:
            results.append(
                ClaimResult(
                    claim_id=binding.claim_id,
                    status="ambiguous",
                    expected=expected,
                    claimed=None,
                    abs_error=None,
                    rel_error=None,
                    message=(
                        f"Expected {binding.expected_occurrences} match(es), found {len(matches)} "
                        f"for pattern {binding.pattern!r}"
                    ),
                )
            )
            continue

        bad_result: ClaimResult | None = None
        last_claimed = 0.0
        last_abs_err = 0.0
        last_rel_err: float | None = 0.0
        for occ_idx, match in enumerate(matches):
            raw_token = match.group(binding.capture_group).replace(",", "").strip()
            try:
                claimed = float(raw_token)
            except ValueError:
                bad_result = ClaimResult(
                    claim_id=binding.claim_id,
                    status="error",
                    expected=expected,
                    claimed=None,
                    abs_error=None,
                    rel_error=None,
                    message=f"Matched text {raw_token!r} is not a valid number",
                )
                break
            if not math.isfinite(claimed):
                bad_result = ClaimResult(
                    claim_id=binding.claim_id,
                    status="error",
                    expected=expected,
                    claimed=None,
                    abs_error=None,
                    rel_error=None,
                    message=f"Matched text {raw_token!r} is not finite",
                )
                break

            abs_err = abs(claimed - expected)
            rel_err = None if expected == 0.0 else abs_err / abs(expected)
            tol = max(binding.abs_tol, binding.rel_tol * abs(expected))
            last_claimed = claimed
            last_abs_err = abs_err
            last_rel_err = rel_err
            if abs_err > tol:
                bad_result = ClaimResult(
                    claim_id=binding.claim_id,
                    status="drift",
                    expected=expected,
                    claimed=claimed,
                    abs_error=abs_err,
                    rel_error=rel_err,
                    message=(
                        f"Drift at occurrence {occ_idx + 1}: README claims {claimed}, "
                        f"receipt expects {expected:.6g} (abs_err={abs_err:.6g} > tol={tol:.6g})"
                    ),
                )
                break

        if bad_result is not None:
            results.append(bad_result)
        else:
            results.append(
                ClaimResult(
                    claim_id=binding.claim_id,
                    status="ok",
                    expected=expected,
                    claimed=last_claimed,
                    abs_error=last_abs_err,
                    rel_error=last_rel_err,
                    message=f"Matched receipt ({last_claimed} vs expected {expected:.6g})",
                )
            )

    passed = all(r.status == "ok" for r in results)
    return DriftReport(
        passed=passed,
        readme_path=str(readme_file),
        claims_path=str(manifest_file),
        results=tuple(results),
    )


def run_drift_self_test() -> DriftSelfTestResult:
    """Run mutation self-test proving drifted numbers, decimal slips, and missing claims fail."""
    with tempfile.TemporaryDirectory(prefix="boylenet-drift-selftest-") as tmp:
        root = Path(tmp)
        receipt = {
            "hardware": {"vram_total_mib": 24576.0},
            "summary_metrics": {"speedup_median": 1.42, "energy_j": 84.5},
        }
        receipt_path = root / "receipt.json"
        dump_json_strict(receipt, receipt_path)

        readme_clean = "\n".join(
            (
                "# Synthetic Benchmark",
                "Median speedup: **1.42x**",
                "VRAM: **24.0 GiB**",
                "Energy: **84.5 J**",
            )
        )
        readme_path = root / "README.md"
        readme_path.write_text(readme_clean, encoding="utf-8")

        claims = {
            "schema_version": CLAIMS_SCHEMA_VERSION,
            "readme": "README.md",
            "claims": [
                {
                    "id": "speedup_median",
                    "receipt": "receipt.json",
                    "metric_path": "summary_metrics.speedup_median",
                    "pattern": r"Median speedup:\s*\*\*([0-9]+(?:\.[0-9]+)?)x\*\*",
                    "abs_tol": 0.005,
                },
                {
                    "id": "vram_gib",
                    "receipt": "receipt.json",
                    "metric_path": "hardware.vram_total_mib",
                    "pattern": r"VRAM:\s*\*\*([0-9]+(?:\.[0-9]+)?) GiB\*\*",
                    "unit_conversion": "mib_to_gib",
                    "abs_tol": 0.01,
                },
                {
                    "id": "energy_j",
                    "receipt": "receipt.json",
                    "metric_path": "summary_metrics.energy_j",
                    "pattern": r"Energy:\s*\*\*([0-9]+(?:\.[0-9]+)?) J\*\*",
                    "abs_tol": 0.1,
                },
            ],
        }
        claims_path = root / "claims.json"
        dump_json_strict(claims, claims_path)

        baseline_report = check_drift(claims_path)
        baseline_passed = baseline_report.passed

        readme_path.write_text(readme_clean.replace("1.42x", "1.65x"), encoding="utf-8")
        numeric_report = check_drift(claims_path)
        numeric_drift_caught = (not numeric_report.passed) and any(
            r.claim_id == "speedup_median" and r.status == "drift" for r in numeric_report.results
        )

        readme_path.write_text(readme_clean.replace("24.0 GiB", "24.576 GiB"), encoding="utf-8")
        decimal_report = check_drift(claims_path)
        decimal_slip_caught = (not decimal_report.passed) and any(
            r.claim_id == "vram_gib" and r.status == "drift" for r in decimal_report.results
        )

        readme_path.write_text(
            "\n".join(line for line in readme_clean.splitlines() if "Energy:" not in line),
            encoding="utf-8",
        )
        missing_report = check_drift(claims_path)
        missing_claim_caught = (not missing_report.passed) and any(
            r.claim_id == "energy_j" and r.status == "missing" for r in missing_report.results
        )

        dup_json = root / "dup.json"
        dup_json.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
        duplicate_json_rejected = False
        try:
            load_json_strict(dup_json)
        except ValueError:
            duplicate_json_rejected = True

        duplicate_yaml_rejected: bool | None = None
        try:
            import yaml as _yaml  # noqa: F401
        except ImportError:
            duplicate_yaml_rejected = None
        else:
            dup_yaml = root / "dup.yaml"
            dup_yaml.write_text("a: 1\na: 2\n", encoding="utf-8")
            duplicate_yaml_rejected = False
            try:
                _load_yaml_strict(dup_yaml)
            except DriftConfigError:
                duplicate_yaml_rejected = True

        yaml_ok = duplicate_yaml_rejected is not False
        passed = (
            baseline_passed
            and numeric_drift_caught
            and decimal_slip_caught
            and missing_claim_caught
            and duplicate_json_rejected
            and yaml_ok
        )
        return DriftSelfTestResult(
            passed=passed,
            baseline_passed=baseline_passed,
            numeric_drift_caught=numeric_drift_caught,
            decimal_slip_caught=decimal_slip_caught,
            missing_claim_caught=missing_claim_caught,
            duplicate_json_rejected=duplicate_json_rejected,
            duplicate_yaml_rejected=duplicate_yaml_rejected,
        )
