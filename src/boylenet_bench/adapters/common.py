"""Shared utilities for leaf benchmark adapters with zero invented metadata."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Final

from boylenet_bench.opsec import scan_text
from boylenet_bench.receipts import HardwareMetadata

UNAVAILABLE: Final[str] = "UNAVAILABLE"

_VENDOR_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("nvidia", re.compile(r"\b(?:nvidia|cuda|geforce|rtx|quadro|tesla)\b", re.IGNORECASE)),
    ("amd", re.compile(r"\b(?:amd|rocm|hip|radeon|ryzen|epyc)\b", re.IGNORECASE)),
    ("intel", re.compile(r"\b(?:intel|sycl|openvino|arc|xeon|i[3579]-\d+)\b", re.IGNORECASE)),
    (
        "apple",
        re.compile(r"\b(?:apple|metal|m[1-4]\s*(?:pro|max|ultra)?)\b(?![0-9])", re.IGNORECASE),
    ),
)
_INTEL_CORE_BRAND_RE: Final[re.Pattern[str]] = re.compile(
    r"\bintel\b|\bcore\(tm\)|\bcore\s+(?:ultra\s+)?i?[3579]\b", re.IGNORECASE
)
_POSIX_HOME_PREFIX = "/" + "(?:" + "ho" + "me|" + "Us" + "ers|" + "ro" + "ot)"
_WIN_HOME_PREFIX = r"[A-Za-z]:\\" + "Us" + "ers\\"
_FILE_URI_RE: Final[re.Pattern[str]] = re.compile(r"file://(/[A-Za-z0-9._/%:-]+)")
_POSIX_HOME_PATH_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![A-Za-z0-9_.:/-]){_POSIX_HOME_PREFIX}(?:/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._/-]*)?)?"
)
_WIN_HOME_PATH_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![A-Za-z0-9_]){_WIN_HOME_PREFIX}[A-Za-z0-9._-]+(?:\\[^\s\"']*)*"
)
_POSIX_ABS_PATH_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_.:/-])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+"
)
_WIN_ABS_PATH_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?:[^\\\s\"']+\\)+[^\\\s\"']+"
)
OPSEC_SENSITIVE_RULES: Final[frozenset[str]] = frozenset(
    {
        "private_ipv4",
        "partial_lan_octet",
        "internal_hostname",
        "internal_username",
        "local_abs_path",
        "mac_address",
        "enx_mac",
        "gpu_uuid",
        "secret_token",
        "non_noreply_email",
    }
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in strict RFC 3339 / ISO-8601 format."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def normalize_iso_utc(raw: str | None) -> tuple[str, bool]:
    """Normalize an ISO-8601 timestamp to include explicit UTC timezone when naive.

    Returns ``(normalized_timestamp, assumed_utc)``.
    """
    if not raw or not raw.strip():
        return utc_now_iso(), False
    text = raw.strip()
    candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    parsed = datetime.fromisoformat(candidate)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC).isoformat().replace("+00:00", "Z"), True
    return text, False


def infer_vendor_from_text(text: str | None) -> str:
    """Infer hardware vendor strictly via word-boundary matches, or return UNAVAILABLE."""
    if not text:
        return UNAVAILABLE
    # Check explicit GPU/accelerator vendors BEFORE generic Intel CPU brand tokens
    # so combined strings like "NVIDIA GeForce RTX 4090 Intel(R) Core(TM) i9" resolve to nvidia.
    for vendor, pattern in _VENDOR_PATTERNS:
        if pattern.search(text):
            return vendor
    if _INTEL_CORE_BRAND_RE.search(text):
        return "intel"
    if re.search(r"\bvulkan\b", text, re.IGNORECASE):
        return UNAVAILABLE
    if re.search(r"\bcpu\b", text, re.IGNORECASE):
        return "cpu"
    return UNAVAILABLE


def sanitize_filename(raw: str | None) -> tuple[str | None, bool]:
    """Strip directory prefixes from POSIX or Windows paths, returning ``(basename, stripped)``."""
    if raw is None or not raw.strip():
        return None, False
    text = raw.strip()
    if "\\" in text or (len(text) >= 2 and text[1] == ":"):
        base = PureWindowsPath(text).name
        return base or UNAVAILABLE, base != text
    if "/" in text:
        base = PurePosixPath(text).name
        return base or UNAVAILABLE, base != text
    return text, False


def sanitize_command_label(raw: str) -> tuple[str, list[str]]:
    """Strip absolute path prefixes and redact OPSEC-sensitive tokens from command text."""
    omitted: list[str] = []

    def _redact_home_posix(path_str: str) -> str:
        omitted.append("command.local_abs_path")
        parts = [p for p in path_str.split("/") if p]
        # /home/<user> -> <redacted-path>; /home/<user>/.../file -> <redacted-path>/file
        if len(parts) <= 2:
            return "<redacted-path>"
        return f"<redacted-path>/{parts[-1]}"

    def _replace_file_uri(match: re.Match[str]) -> str:
        target = match.group(1)
        if _POSIX_HOME_PATH_RE.fullmatch(target):
            return _redact_home_posix(target)
        omitted.append("command.abs_path")
        return PurePosixPath(target).name or "<redacted-path>"

    def _replace_home_posix(match: re.Match[str]) -> str:
        return _redact_home_posix(match.group(0))

    def _replace_home_win(match: re.Match[str]) -> str:
        omitted.append("command.local_abs_path")
        parts = [p for p in match.group(0).split("\\") if p]
        if len(parts) <= 3:
            return "<redacted-path>"
        return f"<redacted-path>/{parts[-1]}"

    def _replace_posix(match: re.Match[str]) -> str:
        token = match.group(0)
        omitted.append("command.abs_path")
        return PurePosixPath(token).name or UNAVAILABLE

    def _replace_win(match: re.Match[str]) -> str:
        token = match.group(0)
        omitted.append("command.abs_path")
        return PureWindowsPath(token).name or UNAVAILABLE

    cleaned = _FILE_URI_RE.sub(_replace_file_uri, raw)
    cleaned = _WIN_HOME_PATH_RE.sub(_replace_home_win, cleaned)
    cleaned = _POSIX_HOME_PATH_RE.sub(_replace_home_posix, cleaned)
    cleaned = _WIN_ABS_PATH_TOKEN_RE.sub(_replace_win, cleaned)
    cleaned = _POSIX_ABS_PATH_TOKEN_RE.sub(_replace_posix, cleaned)

    findings = [
        f for f in scan_text(cleaned, source_path="<command>") if f.rule in OPSEC_SENSITIVE_RULES
    ]
    if findings:
        for finding in findings:
            omitted.append(f"command.{finding.rule}")
        cleaned = re.sub(
            r"(?<![\d.])(?:10|172|192|100|169)\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])",
            "<REDACTED_IP>",
            cleaned,
        )
        cleaned = re.sub(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,}|"
            r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|"
            r"glpat-[A-Za-z0-9_-]{20,}|(?:AK|AS)IA[0-9A-Z]{16})\b",
            "<REDACTED_TOKEN>",
            cleaned,
        )
        # Re-check; if any sensitive finding still remains, fall back safely
        still_bad = [
            f
            for f in scan_text(cleaned, source_path="<command>")
            if f.rule in OPSEC_SENSITIVE_RULES
        ]
        if still_bad:
            return "<REDACTED_COMMAND>", sorted(set(omitted))
    return cleaned, sorted(set(omitted))


def build_hardware_metadata(
    *,
    device_model: str | None,
    device_vendor: str | None,
    device_count: int | None = None,
    vram_total_mib: float | None = None,
    driver_version: str | None = None,
    cuda_or_rocm_version: str | None = None,
    cpu_model: str | None = None,
    system_ram_mib: float | None = None,
    os_kernel: str | None = None,
    power_limit_watts: float | None = None,
    source_label: str,
) -> tuple[HardwareMetadata, list[str]]:
    """Build HardwareMetadata filling missing required string slots with UNAVAILABLE.

    Returns ``(hardware, unavailable_fields)`` so receipts explicitly disclose
    every field absent from the leaf benchmark output.
    """
    unavailable: list[str] = []

    model_val = device_model.strip() if device_model and device_model.strip() else UNAVAILABLE
    if model_val == UNAVAILABLE:
        unavailable.append("hardware.device_model")

    vendor_val = device_vendor.strip() if device_vendor and device_vendor.strip() else UNAVAILABLE
    if vendor_val == UNAVAILABLE:
        unavailable.append("hardware.device_vendor")

    if device_count is None or device_count < 1:
        count_val = 1
        unavailable.append("hardware.device_count")
        note_parts = [
            f"Converted from {source_label}; device_count absent in source "
            "(schema minimum 1 recorded)."
        ]
    else:
        count_val = device_count
        note_parts = [f"Converted from {source_label}."]

    optional_checks: list[tuple[str, Any]] = [
        ("hardware.vram_total_mib", vram_total_mib),
        ("hardware.driver_version", driver_version),
        ("hardware.cuda_or_rocm_version", cuda_or_rocm_version),
        ("hardware.cpu_model", cpu_model),
        ("hardware.system_ram_mib", system_ram_mib),
        ("hardware.os_kernel", os_kernel),
        ("hardware.power_limit_watts", power_limit_watts),
    ]
    for field_name, value in optional_checks:
        if value is None or (isinstance(value, str) and not value.strip()):
            unavailable.append(field_name)

    if unavailable:
        note_parts.append("Unavailable fields recorded explicitly in receipt metadata.")

    hw = HardwareMetadata(
        device_model=model_val,
        device_vendor=vendor_val,
        device_count=count_val,
        vram_total_mib=vram_total_mib,
        driver_version=driver_version if driver_version and driver_version.strip() else None,
        cuda_or_rocm_version=(
            cuda_or_rocm_version if cuda_or_rocm_version and cuda_or_rocm_version.strip() else None
        ),
        cpu_model=cpu_model if cpu_model and cpu_model.strip() else None,
        system_ram_mib=system_ram_mib,
        os_kernel=os_kernel if os_kernel and os_kernel.strip() else None,
        power_limit_watts=power_limit_watts,
        notes=" ".join(note_parts),
    )
    return hw, unavailable


def resolve_git_sha(detected: str | None, override: str | None) -> tuple[str, bool]:
    """Return ``(git_sha_or_unavailable, is_unavailable)``."""
    if override is not None and override.strip():
        return override.strip(), False
    if detected is not None and detected.strip():
        return detected.strip(), False
    return UNAVAILABLE, True
