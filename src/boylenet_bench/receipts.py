"""Strict RFC 8259 JSON I/O, benchmark receipt schemas, and exact binary unit checks."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal, NoReturn

SCHEMA_VERSION: Final[str] = "boylenet-bench/v1"
MIB_PER_GIB: Final[float] = 1024.0
BYTES_PER_MIB: Final[int] = 1024 * 1024
BYTES_PER_GIB: Final[int] = 1024 * 1024 * 1024

_ISO_UTC_SUFFIXES: Final[tuple[str, ...]] = ("Z", "+00:00", "-00:00")
_WALL_DOMAIN_TOKENS: Final[frozenset[str]] = frozenset(
    {"wall", "ac", "outlet", "psu", "mains", "killawatt", "pdu"}
)


class StrictJsonError(ValueError):
    """Raised when JSON violates RFC 8259 (duplicate keys, NaN/Infinity, bad syntax)."""


class ReceiptValidationError(ValueError):
    """Raised when a receipt envelope violates schema or physical invariants."""


class SkippedReason(StrEnum):
    """Canonical reasons a benchmark trial was skipped, rejected, or blocked."""

    SKIPPED_VRAM_SPILL = "SKIPPED_VRAM_SPILL"
    SKIPPED_THERMAL = "SKIPPED_THERMAL"
    REJECTED_THERMAL_THROTTLE = "REJECTED_THERMAL_THROTTLE"
    BLOCKED_TOPOLOGY_AND_STUB = "BLOCKED_TOPOLOGY_AND_STUB"
    FAILED_BENCHMARK = "FAILED_BENCHMARK"


class TrialStatus(StrEnum):
    """Execution outcome of a benchmark trial."""

    OK = "ok"
    SKIPPED = "skipped"
    REJECTED = "rejected"
    BLOCKED = "blocked"
    FAILED = "failed"


class PowerMeterSource(StrEnum):
    """Explicit provenance of a power or energy measurement."""

    RAPL_PKG = "rapl_pkg"
    RAPL_PSYS = "rapl_psys"
    EXTERNAL_WALL_METER = "external_wall_meter"
    UNAVAILABLE = "unavailable"


_REASON_ALLOWED_STATUS: Final[dict[SkippedReason, frozenset[TrialStatus]]] = {
    SkippedReason.SKIPPED_VRAM_SPILL: frozenset({TrialStatus.SKIPPED}),
    SkippedReason.SKIPPED_THERMAL: frozenset({TrialStatus.SKIPPED}),
    SkippedReason.REJECTED_THERMAL_THROTTLE: frozenset({TrialStatus.REJECTED}),
    SkippedReason.BLOCKED_TOPOLOGY_AND_STUB: frozenset({TrialStatus.BLOCKED, TrialStatus.SKIPPED}),
    SkippedReason.FAILED_BENCHMARK: frozenset({TrialStatus.FAILED}),
}


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StrictJsonError(f"Duplicate JSON object key: {key!r}")
        obj[key] = value
    return obj


def _reject_nonstandard_constant(token: str) -> NoReturn:
    raise StrictJsonError(f"Non-RFC-8259 numeric constant forbidden: {token!r}")


def _assert_string_keys_and_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StrictJsonError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, list | tuple):
        for idx, item in enumerate(value):
            _assert_string_keys_and_finite(item, f"{path}[{idx}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise StrictJsonError(
                    f"JSON object key at {path} must be str, got {type(key).__name__}"
                )
            _assert_string_keys_and_finite(item, f"{path}.{key}")
        return
    raise StrictJsonError(f"Unsupported JSON value type at {path}: {type(value).__name__}")


def loads_json_strict(raw: str | bytes) -> Any:
    """Parse JSON strictly per RFC 8259 (rejects duplicate keys and NaN/Infinity)."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StrictJsonError(f"JSON payload is not valid UTF-8: {exc}") from exc
    else:
        text = raw
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except StrictJsonError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJsonError(
            f"Invalid JSON at line {exc.lineno} col {exc.colno}: {exc.msg}"
        ) from exc


def load_json_strict(path: Path | str) -> Any:
    """Read and parse a UTF-8 JSON file strictly per RFC 8259."""
    file_path = Path(path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise StrictJsonError(f"Failed to read JSON file {file_path}: {exc}") from exc
    try:
        return loads_json_strict(data)
    except StrictJsonError as exc:
        raise StrictJsonError(f"{file_path}: {exc}") from exc


def dumps_json_strict(obj: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    """Serialize JSON strictly per RFC 8259 (allow_nan=False, string keys only)."""
    _assert_string_keys_and_finite(obj)
    try:
        return json.dumps(
            obj, allow_nan=False, indent=indent, sort_keys=sort_keys, ensure_ascii=False
        )
    except (TypeError, ValueError) as exc:
        raise StrictJsonError(f"Failed to serialize strict JSON: {exc}") from exc


def dump_json_strict(
    obj: Any,
    path: Path | str,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
) -> Path:
    """Atomically write strict RFC 8259 JSON with trailing newline."""
    target = Path(path)
    payload = dumps_json_strict(obj, indent=indent, sort_keys=sort_keys) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def _require_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiptValidationError(
            f"{name} must be a finite real number, got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ReceiptValidationError(f"{name} must be finite, got {value!r}")
    return result


def _require_opt_real(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _require_real(value, name)


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReceiptValidationError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _require_opt_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _require_int(value, name)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ReceiptValidationError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReceiptValidationError(f"{name} must be a non-empty string")
    return value


def _require_opt_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ReceiptValidationError(f"{name} must be a string or null, got {type(value).__name__}")
    return value


def _require_str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise ReceiptValidationError(f"{name} must be a list of strings")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ReceiptValidationError(f"{name}[{idx}] must be a non-empty string")
        out.append(item)
    return tuple(out)


def _require_iso8601(value: Any, name: str) -> str:
    text = _require_nonempty_str(value, name)
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ReceiptValidationError(
            f"{name} must be valid ISO-8601 timestamp, got {text!r}"
        ) from exc
    if parsed.tzinfo is None and not text.endswith(_ISO_UTC_SUFFIXES):
        raise ReceiptValidationError(f"{name} must include timezone offset (e.g. 'Z' or '+00:00')")
    return text


def _check_mapping_keys(
    data: Any,
    *,
    required: frozenset[str],
    optional: frozenset[str],
    context: str,
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ReceiptValidationError(f"{context} must be a JSON object")
    keys = set(data.keys())
    missing = sorted(required - keys)
    if missing:
        raise ReceiptValidationError(f"{context} missing required fields: {', '.join(missing)}")
    unknown = sorted(keys - required - optional)
    if unknown:
        raise ReceiptValidationError(f"{context} contains unknown fields: {', '.join(unknown)}")
    return data


def mib_to_gib(mib: float) -> float:
    """Convert MiB to GiB using exact binary factor (1 GiB = 1024 MiB)."""
    return _require_real(mib, "mib") / MIB_PER_GIB


def gib_to_mib(gib: float) -> float:
    """Convert GiB to MiB using exact binary factor (1 GiB = 1024 MiB)."""
    return _require_real(gib, "gib") * MIB_PER_GIB


def bytes_to_mib(nbytes: float) -> float:
    """Convert bytes to MiB using exact binary factor (1024^2)."""
    return _require_real(nbytes, "nbytes") / float(BYTES_PER_MIB)


def bytes_to_gib(nbytes: float) -> float:
    """Convert bytes to GiB using exact binary factor (1024^3)."""
    return _require_real(nbytes, "nbytes") / float(BYTES_PER_GIB)


@dataclass(frozen=True, slots=True)
class UnitCheckResult:
    """Diagnostic result comparing reported MiB and GiB values."""

    ok: bool
    reported_mib: float
    reported_gib: float
    expected_gib: float
    abs_error_gib: float
    rel_error: float
    suspected_slip: Literal["none", "mib_div_1000", "mib_to_decimal_gb_1e9", "unknown_mismatch"]
    message: str


def check_binary_vs_decimal_slip(
    reported_mib: float,
    reported_gib: float,
    *,
    rel_tol: float = 0.005,
    abs_tol: float = 1e-6,
) -> UnitCheckResult:
    """Detect decimal-vs-binary slips between reported MiB and GiB values."""
    mib = _require_real(reported_mib, "reported_mib")
    gib = _require_real(reported_gib, "reported_gib")
    if mib < 0 or gib < 0:
        raise ReceiptValidationError("MiB and GiB values must be non-negative")
    tol_rel = _require_real(rel_tol, "rel_tol")
    tol_abs = _require_real(abs_tol, "abs_tol")
    if tol_rel < 0 or tol_abs < 0:
        raise ReceiptValidationError("Tolerances must be non-negative")

    expected_gib = mib_to_gib(mib)
    abs_err = abs(gib - expected_gib)
    if expected_gib == 0.0:
        rel_err = 0.0 if abs_err <= tol_abs else math.inf
        ok = abs_err <= tol_abs
    else:
        rel_err = abs_err / expected_gib
        ok = abs_err <= max(tol_abs, tol_rel * expected_gib)

    if ok:
        return UnitCheckResult(
            ok=True,
            reported_mib=mib,
            reported_gib=gib,
            expected_gib=expected_gib,
            abs_error_gib=abs_err,
            rel_error=rel_err,
            suspected_slip="none",
            message=f"Exact binary match: {mib} MiB = {expected_gib:.6g} GiB (reported {gib})",
        )

    mib_div_1000 = mib / 1000.0
    decimal_gb_1e9 = (mib * float(BYTES_PER_MIB)) / 1_000_000_000.0
    if mib > 0 and abs(gib - mib_div_1000) / mib_div_1000 <= max(tol_rel, 0.005):
        slip: Literal["none", "mib_div_1000", "mib_to_decimal_gb_1e9", "unknown_mismatch"] = (
            "mib_div_1000"
        )
        msg = (
            f"Decimal slip detected (MiB / 1000): {mib} MiB reported as {gib} GiB; "
            f"binary GiB is {expected_gib:.6f} (MiB / 1024)"
        )
    elif mib > 0 and abs(gib - decimal_gb_1e9) / decimal_gb_1e9 <= max(tol_rel, 0.005):
        slip = "mib_to_decimal_gb_1e9"
        msg = (
            f"Decimal GB slip detected (bytes / 1e9): {mib} MiB reported as {gib} GiB; "
            f"binary GiB is {expected_gib:.6f} (bytes / 1024^3)"
        )
    else:
        slip = "unknown_mismatch"
        msg = (
            f"Unit mismatch: {mib} MiB reported as {gib} GiB; "
            f"expected binary {expected_gib:.6f} GiB (rel_err={rel_err:.4%})"
        )

    return UnitCheckResult(
        ok=False,
        reported_mib=mib,
        reported_gib=gib,
        expected_gib=expected_gib,
        abs_error_gib=abs_err,
        rel_error=rel_err,
        suspected_slip=slip,
        message=msg,
    )


@dataclass(frozen=True, slots=True)
class HardwareMetadata:
    """Normalized hardware and runtime environment descriptor."""

    device_model: str
    device_vendor: str
    device_count: int
    vram_total_mib: float | None = None
    driver_version: str | None = None
    cuda_or_rocm_version: str | None = None
    cpu_model: str | None = None
    system_ram_mib: float | None = None
    os_kernel: str | None = None
    power_limit_watts: float | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.device_model, "hardware.device_model")
        _require_nonempty_str(self.device_vendor, "hardware.device_vendor")
        count = _require_int(self.device_count, "hardware.device_count")
        if count < 1:
            raise ReceiptValidationError("hardware.device_count must be >= 1")
        if (
            self.vram_total_mib is not None
            and _require_real(self.vram_total_mib, "hardware.vram_total_mib") <= 0
        ):
            raise ReceiptValidationError("hardware.vram_total_mib must be > 0")
        if (
            self.system_ram_mib is not None
            and _require_real(self.system_ram_mib, "hardware.system_ram_mib") <= 0
        ):
            raise ReceiptValidationError("hardware.system_ram_mib must be > 0")
        if (
            self.power_limit_watts is not None
            and _require_real(self.power_limit_watts, "hardware.power_limit_watts") <= 0
        ):
            raise ReceiptValidationError("hardware.power_limit_watts must be > 0")

    @property
    def vram_total_gib(self) -> float | None:
        return None if self.vram_total_mib is None else mib_to_gib(self.vram_total_mib)

    @property
    def system_ram_gib(self) -> float | None:
        return None if self.system_ram_mib is None else mib_to_gib(self.system_ram_mib)

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_model": self.device_model,
            "device_vendor": self.device_vendor,
            "device_count": self.device_count,
            "vram_total_mib": self.vram_total_mib,
            "driver_version": self.driver_version,
            "cuda_or_rocm_version": self.cuda_or_rocm_version,
            "cpu_model": self.cpu_model,
            "system_ram_mib": self.system_ram_mib,
            "os_kernel": self.os_kernel,
            "power_limit_watts": self.power_limit_watts,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Any) -> HardwareMetadata:
        obj = _check_mapping_keys(
            data,
            required=frozenset({"device_model", "device_vendor", "device_count"}),
            optional=frozenset(
                {
                    "vram_total_mib",
                    "driver_version",
                    "cuda_or_rocm_version",
                    "cpu_model",
                    "system_ram_mib",
                    "os_kernel",
                    "power_limit_watts",
                    "notes",
                }
            ),
            context="hardware",
        )
        return cls(
            device_model=_require_nonempty_str(obj["device_model"], "hardware.device_model"),
            device_vendor=_require_nonempty_str(obj["device_vendor"], "hardware.device_vendor"),
            device_count=_require_int(obj["device_count"], "hardware.device_count"),
            vram_total_mib=_require_opt_real(obj.get("vram_total_mib"), "hardware.vram_total_mib"),
            driver_version=_require_opt_str(obj.get("driver_version"), "hardware.driver_version"),
            cuda_or_rocm_version=_require_opt_str(
                obj.get("cuda_or_rocm_version"), "hardware.cuda_or_rocm_version"
            ),
            cpu_model=_require_opt_str(obj.get("cpu_model"), "hardware.cpu_model"),
            system_ram_mib=_require_opt_real(obj.get("system_ram_mib"), "hardware.system_ram_mib"),
            os_kernel=_require_opt_str(obj.get("os_kernel"), "hardware.os_kernel"),
            power_limit_watts=_require_opt_real(
                obj.get("power_limit_watts"), "hardware.power_limit_watts"
            ),
            notes=_require_opt_str(obj.get("notes"), "hardware.notes"),
        )


@dataclass(frozen=True, slots=True)
class NvmlThermalSummary:
    """GPU thermal and throttling telemetry summary from NVML polling."""

    start_temp_c: float
    end_temp_c: float
    peak_temp_c: float
    mean_temp_c: float | None = None
    throttle_events: int = 0
    throttle_reasons: tuple[str, ...] = ()
    sampling_interval_ms: float | None = None
    sample_count: int | None = None
    power_draw_mean_w: float | None = None
    power_draw_peak_w: float | None = None
    energy_j: float | None = None

    def __post_init__(self) -> None:
        start = _require_real(self.start_temp_c, "nvml_thermal.start_temp_c")
        end = _require_real(self.end_temp_c, "nvml_thermal.end_temp_c")
        peak = _require_real(self.peak_temp_c, "nvml_thermal.peak_temp_c")
        for label, temp in (("start_temp_c", start), ("end_temp_c", end), ("peak_temp_c", peak)):
            if not (0.0 <= temp <= 130.0):
                raise ReceiptValidationError(
                    f"nvml_thermal.{label} out of plausible range [0, 130] C: {temp}"
                )
        if peak < max(start, end):
            raise ReceiptValidationError(
                f"nvml_thermal.peak_temp_c ({peak}) must be >= max(start={start}, end={end})"
            )
        if self.mean_temp_c is not None:
            mean = _require_real(self.mean_temp_c, "nvml_thermal.mean_temp_c")
            if not (0.0 <= mean <= peak):
                raise ReceiptValidationError(
                    f"nvml_thermal.mean_temp_c ({mean}) must be within [0, peak_temp_c={peak}]"
                )
        events = _require_int(self.throttle_events, "nvml_thermal.throttle_events")
        if events < 0:
            raise ReceiptValidationError("nvml_thermal.throttle_events must be >= 0")
        if self.sampling_interval_ms is not None and (
            _require_real(self.sampling_interval_ms, "nvml_thermal.sampling_interval_ms") <= 0.0
        ):
            raise ReceiptValidationError("nvml_thermal.sampling_interval_ms must be > 0")
        if (
            self.sample_count is not None
            and _require_int(self.sample_count, "nvml_thermal.sample_count") < 0
        ):
            raise ReceiptValidationError("nvml_thermal.sample_count must be >= 0")
        if self.power_draw_mean_w is not None and (
            _require_real(self.power_draw_mean_w, "nvml_thermal.power_draw_mean_w") < 0.0
        ):
            raise ReceiptValidationError("nvml_thermal.power_draw_mean_w must be >= 0")
        if self.power_draw_peak_w is not None and (
            _require_real(self.power_draw_peak_w, "nvml_thermal.power_draw_peak_w") < 0.0
        ):
            raise ReceiptValidationError("nvml_thermal.power_draw_peak_w must be >= 0")
        if (
            self.power_draw_mean_w is not None
            and self.power_draw_peak_w is not None
            and self.power_draw_peak_w < self.power_draw_mean_w
        ):
            raise ReceiptValidationError(
                "nvml_thermal.power_draw_peak_w must be >= power_draw_mean_w"
            )
        if (
            self.energy_j is not None
            and _require_real(self.energy_j, "nvml_thermal.energy_j") < 0.0
        ):
            raise ReceiptValidationError("nvml_thermal.energy_j must be >= 0")

    @property
    def throttled(self) -> bool:
        return self.throttle_events > 0 or len(self.throttle_reasons) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_temp_c": self.start_temp_c,
            "end_temp_c": self.end_temp_c,
            "peak_temp_c": self.peak_temp_c,
            "mean_temp_c": self.mean_temp_c,
            "throttle_events": self.throttle_events,
            "throttle_reasons": list(self.throttle_reasons),
            "sampling_interval_ms": self.sampling_interval_ms,
            "sample_count": self.sample_count,
            "power_draw_mean_w": self.power_draw_mean_w,
            "power_draw_peak_w": self.power_draw_peak_w,
            "energy_j": self.energy_j,
        }

    @classmethod
    def from_dict(cls, data: Any) -> NvmlThermalSummary:
        obj = _check_mapping_keys(
            data,
            required=frozenset({"start_temp_c", "end_temp_c", "peak_temp_c"}),
            optional=frozenset(
                {
                    "mean_temp_c",
                    "throttle_events",
                    "throttle_reasons",
                    "sampling_interval_ms",
                    "sample_count",
                    "power_draw_mean_w",
                    "power_draw_peak_w",
                    "energy_j",
                }
            ),
            context="nvml_thermal",
        )
        return cls(
            start_temp_c=_require_real(obj["start_temp_c"], "nvml_thermal.start_temp_c"),
            end_temp_c=_require_real(obj["end_temp_c"], "nvml_thermal.end_temp_c"),
            peak_temp_c=_require_real(obj["peak_temp_c"], "nvml_thermal.peak_temp_c"),
            mean_temp_c=_require_opt_real(obj.get("mean_temp_c"), "nvml_thermal.mean_temp_c"),
            throttle_events=_require_int(
                obj.get("throttle_events", 0), "nvml_thermal.throttle_events"
            ),
            throttle_reasons=_require_str_tuple(
                obj.get("throttle_reasons", []), "nvml_thermal.throttle_reasons"
            ),
            sampling_interval_ms=_require_opt_real(
                obj.get("sampling_interval_ms"), "nvml_thermal.sampling_interval_ms"
            ),
            sample_count=_require_opt_int(obj.get("sample_count"), "nvml_thermal.sample_count"),
            power_draw_mean_w=_require_opt_real(
                obj.get("power_draw_mean_w"), "nvml_thermal.power_draw_mean_w"
            ),
            power_draw_peak_w=_require_opt_real(
                obj.get("power_draw_peak_w"), "nvml_thermal.power_draw_peak_w"
            ),
            energy_j=_require_opt_real(obj.get("energy_j"), "nvml_thermal.energy_j"),
        )


@dataclass(frozen=True, slots=True)
class RaplPowerSummary:
    """Power/energy summary explicitly distinguishing RAPL pkg/psys from wall meters."""

    meter_source: PowerMeterSource
    includes_wall_overhead: bool
    energy_j: float | None = None
    mean_power_w: float | None = None
    peak_power_w: float | None = None
    duration_s: float | None = None
    wraparound_count: int = 0
    domains_measured: tuple[str, ...] = ()
    notes: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.meter_source, PowerMeterSource):
            raise ReceiptValidationError(f"Invalid rapl_power.meter_source: {self.meter_source!r}")
        includes_wall = _require_bool(
            self.includes_wall_overhead, "rapl_power.includes_wall_overhead"
        )

        if self.meter_source in {PowerMeterSource.RAPL_PKG, PowerMeterSource.RAPL_PSYS}:
            if includes_wall:
                raise ReceiptValidationError(
                    f"rapl_power.meter_source={self.meter_source.value!r} measures internal "
                    "silicon domains only and MUST set includes_wall_overhead=False "
                    "(cannot be conflated with external wall meters)"
                )
            for domain in self.domains_measured:
                tokens = set(domain.lower().replace("-", " ").replace("_", " ").split())
                if tokens & _WALL_DOMAIN_TOKENS:
                    raise ReceiptValidationError(
                        f"RAPL source {self.meter_source.value!r} cannot list "
                        f"wall-meter domain {domain!r}"
                    )
        elif self.meter_source is PowerMeterSource.EXTERNAL_WALL_METER:
            if not includes_wall:
                raise ReceiptValidationError(
                    "rapl_power.meter_source='external_wall_meter' "
                    "MUST set includes_wall_overhead=True"
                )
        elif includes_wall:
            raise ReceiptValidationError(
                "rapl_power.meter_source='unavailable' MUST set includes_wall_overhead=False"
            )

        if self.energy_j is not None and _require_real(self.energy_j, "rapl_power.energy_j") < 0.0:
            raise ReceiptValidationError("rapl_power.energy_j must be >= 0")
        if (
            self.mean_power_w is not None
            and _require_real(self.mean_power_w, "rapl_power.mean_power_w") < 0.0
        ):
            raise ReceiptValidationError("rapl_power.mean_power_w must be >= 0")
        if (
            self.peak_power_w is not None
            and _require_real(self.peak_power_w, "rapl_power.peak_power_w") < 0.0
        ):
            raise ReceiptValidationError("rapl_power.peak_power_w must be >= 0")
        if (
            self.mean_power_w is not None
            and self.peak_power_w is not None
            and self.peak_power_w < self.mean_power_w
        ):
            raise ReceiptValidationError("rapl_power.peak_power_w must be >= mean_power_w")
        if (
            self.duration_s is not None
            and _require_real(self.duration_s, "rapl_power.duration_s") <= 0.0
        ):
            raise ReceiptValidationError("rapl_power.duration_s must be > 0")
        if _require_int(self.wraparound_count, "rapl_power.wraparound_count") < 0:
            raise ReceiptValidationError("rapl_power.wraparound_count must be >= 0")
        if (
            self.meter_source is not PowerMeterSource.UNAVAILABLE
            and self.energy_j is None
            and self.mean_power_w is None
        ):
            raise ReceiptValidationError(
                f"rapl_power with meter_source={self.meter_source.value!r} "
                "requires energy_j or mean_power_w"
            )

    @property
    def is_rapl(self) -> bool:
        return self.meter_source in {PowerMeterSource.RAPL_PKG, PowerMeterSource.RAPL_PSYS}

    @property
    def is_wall_meter(self) -> bool:
        return self.meter_source is PowerMeterSource.EXTERNAL_WALL_METER

    def to_dict(self) -> dict[str, Any]:
        return {
            "meter_source": self.meter_source.value,
            "includes_wall_overhead": self.includes_wall_overhead,
            "energy_j": self.energy_j,
            "mean_power_w": self.mean_power_w,
            "peak_power_w": self.peak_power_w,
            "duration_s": self.duration_s,
            "wraparound_count": self.wraparound_count,
            "domains_measured": list(self.domains_measured),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Any) -> RaplPowerSummary:
        obj = _check_mapping_keys(
            data,
            required=frozenset({"meter_source", "includes_wall_overhead"}),
            optional=frozenset(
                {
                    "energy_j",
                    "mean_power_w",
                    "peak_power_w",
                    "duration_s",
                    "wraparound_count",
                    "domains_measured",
                    "notes",
                }
            ),
            context="rapl_power",
        )
        raw_source = _require_nonempty_str(obj["meter_source"], "rapl_power.meter_source")
        try:
            source = PowerMeterSource(raw_source)
        except ValueError as exc:
            allowed = ", ".join(m.value for m in PowerMeterSource)
            raise ReceiptValidationError(
                f"Invalid rapl_power.meter_source {raw_source!r}; expected one of: {allowed}"
            ) from exc
        return cls(
            meter_source=source,
            includes_wall_overhead=_require_bool(
                obj["includes_wall_overhead"], "rapl_power.includes_wall_overhead"
            ),
            energy_j=_require_opt_real(obj.get("energy_j"), "rapl_power.energy_j"),
            mean_power_w=_require_opt_real(obj.get("mean_power_w"), "rapl_power.mean_power_w"),
            peak_power_w=_require_opt_real(obj.get("peak_power_w"), "rapl_power.peak_power_w"),
            duration_s=_require_opt_real(obj.get("duration_s"), "rapl_power.duration_s"),
            wraparound_count=_require_int(
                obj.get("wraparound_count", 0), "rapl_power.wraparound_count"
            ),
            domains_measured=_require_str_tuple(
                obj.get("domains_measured", []), "rapl_power.domains_measured"
            ),
            notes=_require_opt_str(obj.get("notes"), "rapl_power.notes"),
        )


def _validate_metrics_map(raw: Any, context: str) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ReceiptValidationError(
            f"{context} must be a JSON object mapping metric names to numbers"
        )
    out: dict[str, float] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ReceiptValidationError(f"{context} keys must be non-empty strings")
        out[key] = _require_real(val, f"{context}.{key}")
    return out


@dataclass(frozen=True, slots=True)
class BenchmarkTrial:
    """Single reproducible trial record inside a receipt envelope."""

    trial_id: str
    variant: str
    workload: str
    status: TrialStatus
    seed: int | None = None
    skipped_reason: SkippedReason | None = None
    duration_s: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    nvml_thermal: NvmlThermalSummary | None = None
    rapl_power: RaplPowerSummary | None = None
    peak_vram_mib: float | None = None
    timestamp_utc: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.trial_id, "trial.trial_id")
        _require_nonempty_str(self.variant, "trial.variant")
        _require_nonempty_str(self.workload, "trial.workload")
        if not isinstance(self.status, TrialStatus):
            raise ReceiptValidationError(f"Invalid trial.status: {self.status!r}")
        if self.seed is not None:
            _require_int(self.seed, "trial.seed")
        if self.duration_s is not None and _require_real(self.duration_s, "trial.duration_s") < 0.0:
            raise ReceiptValidationError("trial.duration_s must be >= 0")
        if (
            self.peak_vram_mib is not None
            and _require_real(self.peak_vram_mib, "trial.peak_vram_mib") < 0.0
        ):
            raise ReceiptValidationError("trial.peak_vram_mib must be >= 0")
        if self.timestamp_utc is not None:
            _require_iso8601(self.timestamp_utc, "trial.timestamp_utc")
        for key, value in self.metrics.items():
            _require_nonempty_str(key, "trial.metrics key")
            _require_real(value, f"trial.metrics.{key}")

        if self.status is TrialStatus.OK:
            if self.skipped_reason is not None:
                raise ReceiptValidationError("trial with status='ok' cannot have skipped_reason")
            if not self.metrics:
                raise ReceiptValidationError(
                    "trial with status='ok' must record at least one metric"
                )
        else:
            if self.skipped_reason is None:
                raise ReceiptValidationError(
                    f"trial with status={self.status.value!r} must specify skipped_reason"
                )
            allowed = _REASON_ALLOWED_STATUS[self.skipped_reason]
            if self.status not in allowed:
                expected = ", ".join(s.value for s in sorted(allowed, key=lambda x: x.value))
                raise ReceiptValidationError(
                    f"skipped_reason={self.skipped_reason.value!r} requires status in "
                    f"[{expected}], got {self.status.value!r}"
                )

    @property
    def peak_vram_gib(self) -> float | None:
        return None if self.peak_vram_mib is None else mib_to_gib(self.peak_vram_mib)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "variant": self.variant,
            "workload": self.workload,
            "status": self.status.value,
            "seed": self.seed,
            "skipped_reason": None if self.skipped_reason is None else self.skipped_reason.value,
            "duration_s": self.duration_s,
            "metrics": dict(self.metrics),
            "nvml_thermal": None if self.nvml_thermal is None else self.nvml_thermal.to_dict(),
            "rapl_power": None if self.rapl_power is None else self.rapl_power.to_dict(),
            "peak_vram_mib": self.peak_vram_mib,
            "timestamp_utc": self.timestamp_utc,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Any, *, index: int | None = None) -> BenchmarkTrial:
        ctx = f"trials[{index}]" if index is not None else "trial"
        obj = _check_mapping_keys(
            data,
            required=frozenset({"trial_id", "variant", "workload", "status"}),
            optional=frozenset(
                {
                    "seed",
                    "skipped_reason",
                    "duration_s",
                    "metrics",
                    "nvml_thermal",
                    "rapl_power",
                    "peak_vram_mib",
                    "timestamp_utc",
                    "notes",
                }
            ),
            context=ctx,
        )
        raw_status = _require_nonempty_str(obj["status"], f"{ctx}.status")
        try:
            status = TrialStatus(raw_status)
        except ValueError as exc:
            allowed = ", ".join(s.value for s in TrialStatus)
            raise ReceiptValidationError(
                f"Invalid {ctx}.status {raw_status!r}; expected one of: {allowed}"
            ) from exc

        skipped_reason: SkippedReason | None = None
        if obj.get("skipped_reason") is not None:
            raw_reason = _require_nonempty_str(obj["skipped_reason"], f"{ctx}.skipped_reason")
            try:
                skipped_reason = SkippedReason(raw_reason)
            except ValueError as exc:
                allowed = ", ".join(r.value for r in SkippedReason)
                raise ReceiptValidationError(
                    f"Invalid {ctx}.skipped_reason {raw_reason!r}; expected one of: {allowed}"
                ) from exc

        thermal = (
            None
            if obj.get("nvml_thermal") is None
            else NvmlThermalSummary.from_dict(obj["nvml_thermal"])
        )
        power = (
            None if obj.get("rapl_power") is None else RaplPowerSummary.from_dict(obj["rapl_power"])
        )

        return cls(
            trial_id=_require_nonempty_str(obj["trial_id"], f"{ctx}.trial_id"),
            variant=_require_nonempty_str(obj["variant"], f"{ctx}.variant"),
            workload=_require_nonempty_str(obj["workload"], f"{ctx}.workload"),
            status=status,
            seed=_require_opt_int(obj.get("seed"), f"{ctx}.seed"),
            skipped_reason=skipped_reason,
            duration_s=_require_opt_real(obj.get("duration_s"), f"{ctx}.duration_s"),
            metrics=_validate_metrics_map(obj.get("metrics", {}), f"{ctx}.metrics"),
            nvml_thermal=thermal,
            rapl_power=power,
            peak_vram_mib=_require_opt_real(obj.get("peak_vram_mib"), f"{ctx}.peak_vram_mib"),
            timestamp_utc=_require_opt_str(obj.get("timestamp_utc"), f"{ctx}.timestamp_utc"),
            notes=_require_opt_str(obj.get("notes"), f"{ctx}.notes"),
        )


@dataclass(frozen=True, slots=True)
class ReceiptEnvelope:
    """Top-level standardized benchmark receipt envelope."""

    run_id: str
    created_utc: str
    hardware: HardwareMetadata
    trials: tuple[BenchmarkTrial, ...]
    schema_version: str = SCHEMA_VERSION
    repo: str | None = None
    git_sha: str | None = None
    summary_metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ReceiptValidationError(
                f"Unsupported schema_version {self.schema_version!r}; expected {SCHEMA_VERSION!r}"
            )
        _require_nonempty_str(self.run_id, "run_id")
        _require_iso8601(self.created_utc, "created_utc")
        if not self.trials:
            raise ReceiptValidationError("trials must contain at least one BenchmarkTrial")
        seen_ids: set[str] = set()
        for trial in self.trials:
            if trial.trial_id in seen_ids:
                raise ReceiptValidationError(f"Duplicate trial_id in receipt: {trial.trial_id!r}")
            seen_ids.add(trial.trial_id)
        for key, value in self.summary_metrics.items():
            _require_nonempty_str(key, "summary_metrics key")
            _require_real(value, f"summary_metrics.{key}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_utc": self.created_utc,
            "repo": self.repo,
            "git_sha": self.git_sha,
            "hardware": self.hardware.to_dict(),
            "trials": [trial.to_dict() for trial in self.trials],
            "summary_metrics": dict(self.summary_metrics),
            "metadata": dict(self.metadata),
        }

    def save(self, path: Path | str) -> Path:
        """Write receipt envelope atomically as strict RFC 8259 JSON."""
        return dump_json_strict(self.to_dict(), path)

    @classmethod
    def from_dict(cls, data: Any, *, allow_throttled_ok: bool = False) -> ReceiptEnvelope:
        obj = _check_mapping_keys(
            data,
            required=frozenset({"schema_version", "run_id", "created_utc", "hardware", "trials"}),
            optional=frozenset({"repo", "git_sha", "summary_metrics", "metadata"}),
            context="receipt",
        )
        raw_trials = obj["trials"]
        if not isinstance(raw_trials, list):
            raise ReceiptValidationError("trials must be a JSON array")
        trials = tuple(
            BenchmarkTrial.from_dict(item, index=idx) for idx, item in enumerate(raw_trials)
        )

        if not allow_throttled_ok:
            for trial in trials:
                if (
                    trial.status is TrialStatus.OK
                    and trial.nvml_thermal
                    and trial.nvml_thermal.throttled
                ):
                    raise ReceiptValidationError(
                        f"Trial {trial.trial_id!r} has status='ok' despite NVML thermal "
                        "throttling; mark status='rejected' with "
                        "skipped_reason='REJECTED_THERMAL_THROTTLE'"
                    )

        raw_metadata = obj.get("metadata", {})
        if not isinstance(raw_metadata, Mapping):
            raise ReceiptValidationError("metadata must be a JSON object")

        return cls(
            schema_version=_require_nonempty_str(obj["schema_version"], "schema_version"),
            run_id=_require_nonempty_str(obj["run_id"], "run_id"),
            created_utc=_require_iso8601(obj["created_utc"], "created_utc"),
            hardware=HardwareMetadata.from_dict(obj["hardware"]),
            trials=trials,
            repo=_require_opt_str(obj.get("repo"), "repo"),
            git_sha=_require_opt_str(obj.get("git_sha"), "git_sha"),
            summary_metrics=_validate_metrics_map(
                obj.get("summary_metrics", {}), "summary_metrics"
            ),
            metadata=dict(raw_metadata),
        )


def validate_receipt_file(path: Path | str, *, allow_throttled_ok: bool = False) -> ReceiptEnvelope:
    """Load and validate a receipt JSON file strictly."""
    data = load_json_strict(path)
    return ReceiptEnvelope.from_dict(data, allow_throttled_ok=allow_throttled_ok)
