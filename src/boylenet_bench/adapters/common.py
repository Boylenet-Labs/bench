"""Shared utilities for leaf benchmark adapters with zero invented metadata."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Final

from boylenet_bench.receipts import HardwareMetadata

UNAVAILABLE: Final[str] = "UNAVAILABLE"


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
    """Infer hardware vendor strictly from observed text, or return UNAVAILABLE."""
    if not text:
        return UNAVAILABLE
    lower = text.lower()
    if any(tok in lower for tok in ("nvidia", "cuda", "geforce", "rtx", "quadro", "tesla")):
        return "nvidia"
    if any(tok in lower for tok in ("amd", "rocm", "hip", "radeon", "ryzen", "epyc")):
        return "amd"
    if any(tok in lower for tok in ("intel", "sycl", "openvino", "arc ", "xeon", "core ")):
        return "intel"
    if any(tok in lower for tok in ("apple", "metal", "m1", "m2", "m3", "m4")):
        return "apple"
    if "vulkan" in lower:
        return UNAVAILABLE
    if "cpu" in lower:
        return "cpu"
    return UNAVAILABLE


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
