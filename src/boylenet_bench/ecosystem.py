"""Optional ``boylenet.ecosystem.v1`` capability declaration for ``boylenet-bench``.

Pure Python standard library implementation with zero runtime dependency on
``boylenet-ecosystem`` or any sibling repository. Calling ``get_capability()``
performs zero I/O, zero subprocess execution, and zero host/network inspection.
"""

from __future__ import annotations

from typing import Any, Final

from boylenet_bench import __version__
from boylenet_bench.drift import CLAIMS_SCHEMA_VERSION
from boylenet_bench.receipts import SCHEMA_VERSION

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
ENTRY_POINT_GROUP: Final[str] = "boylenet.ecosystem.v1"
PROJECT_ID: Final[str] = "boylenet-bench"
ROLE: Final[str] = "benchmark_verifier"
EXECUTION_MODE: Final[str] = "offline_analysis"
SOURCE_SCHEMA: Final[str] = SCHEMA_VERSION
CONSUMES_SCHEMAS: Final[tuple[str, ...]] = (
    SCHEMA_VERSION,
    CLAIMS_SCHEMA_VERSION,
)
PRODUCES_SCHEMAS: Final[tuple[str, ...]] = (SCHEMA_VERSION,)
POWER_METER_SOURCES: Final[tuple[str, ...]] = (
    "rapl_pkg",
    "rapl_psys",
    "nvml_board",
    "external_wall_meter",
)
LEGACY_ADAPTED: Final[bool] = False
NOTES: Final[str] = (
    "Strict RFC 8259 benchmark receipt verifier, paired stats, OPSEC, drift, "
    "and BMF export toolkit (boylenet-bench/v1). "
    "validate-receipts, stats-compare, opsec-check, drift-check, and replay "
    "adapt/compare/check-thermal/export-bmf run purely offline with zero "
    "subprocesses, network egress, or hardware mutation. "
    "Optional replay bisect-plan/run_bisect (replay.py) invokes local "
    "subprocess.run (shell=False) for git ancestry/worktree ops and user "
    "bench commands when enabled."
)


def get_capability() -> dict[str, Any]:
    """Return a fresh ``boylenet.ecosystem.capability.v1`` manifest dict.

    Allocates fresh container instances on every call so callers cannot mutate
    module-level constants.
    """
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "version": __version__,
        "role": ROLE,
        "execution_mode": EXECUTION_MODE,
        "side_effects": {
            "network_egress": False,
            "live_hardware_mutation": False,
            "subprocess_execution": True,
        },
        "consumes_schemas": list(CONSUMES_SCHEMAS),
        "produces_schemas": list(PRODUCES_SCHEMAS),
        "power_meter_sources": list(POWER_METER_SOURCES),
        "legacy_adapted": LEGACY_ADAPTED,
        "source_schema": SOURCE_SCHEMA,
        "notes": NOTES,
    }


__all__ = [
    "CAPABILITY_SCHEMA_VERSION",
    "CONSUMES_SCHEMAS",
    "ENTRY_POINT_GROUP",
    "EXECUTION_MODE",
    "LEGACY_ADAPTED",
    "NOTES",
    "POWER_METER_SOURCES",
    "PRODUCES_SCHEMAS",
    "PROJECT_ID",
    "ROLE",
    "SOURCE_SCHEMA",
    "get_capability",
]
