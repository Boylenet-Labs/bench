"""Contract tests for optional ``boylenet.ecosystem.v1`` capability discovery."""

from __future__ import annotations

import ast
import copy
import importlib
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from boylenet_bench import __version__
from boylenet_bench.drift import CLAIMS_SCHEMA_VERSION
from boylenet_bench.ecosystem import get_capability
from boylenet_bench.opsec import scan_paths, scan_text
from boylenet_bench.receipts import SCHEMA_VERSION, dumps_json_strict, loads_json_strict

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
ECOSYSTEM_MODULE = SRC_ROOT / "boylenet_bench" / "ecosystem.py"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

# Standalone Draft 2020-12 snapshot of boylenet.ecosystem.capability.v1
# (inlined so tests require zero sibling repositories or external files).
CAPABILITY_V1_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://boylenet-labs.github.io/schemas/boylenet.ecosystem.capability.v1.schema.json",
    "title": "Boylenet Ecosystem Capability Manifest v1",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "project_id",
        "version",
        "role",
        "execution_mode",
        "side_effects",
        "consumes_schemas",
        "produces_schemas",
        "power_meter_sources",
        "legacy_adapted",
        "source_schema",
        "notes",
    ],
    "properties": {
        "schema_version": {"const": "boylenet.ecosystem.capability.v1"},
        "project_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]{1,63}$"},
        "version": {
            "type": "string",
            "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$",
        },
        "role": {
            "type": "string",
            "enum": [
                "topology",
                "power_admission",
                "workload_runtime",
                "benchmark_verifier",
                "public_observatory",
                "adapter",
            ],
        },
        "execution_mode": {
            "type": "string",
            "enum": ["simulation_only", "offline_analysis", "live_optional"],
        },
        "side_effects": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "network_egress",
                "live_hardware_mutation",
                "subprocess_execution",
            ],
            "properties": {
                "network_egress": {"type": "boolean"},
                "live_hardware_mutation": {"type": "boolean"},
                "subprocess_execution": {"type": "boolean"},
            },
        },
        "consumes_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "produces_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "power_meter_sources": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "rapl_pkg",
                    "rapl_psys",
                    "nvml_board",
                    "wall_ups",
                    "pdu_outlet",
                    "redfish_psu",
                    "external_wall_meter",
                ],
            },
            "uniqueItems": True,
        },
        "legacy_adapted": {"type": "boolean"},
        "source_schema": {"type": ["string", "null"], "maxLength": 128},
        "notes": {"type": "string", "maxLength": 512},
    },
    "allOf": [
        {
            "if": {"properties": {"execution_mode": {"const": "simulation_only"}}},
            "then": {
                "properties": {
                    "side_effects": {
                        "properties": {
                            "network_egress": {"const": False},
                            "live_hardware_mutation": {"const": False},
                            "subprocess_execution": {"const": False},
                        }
                    }
                }
            },
        },
        {
            "if": {"properties": {"project_id": {"const": "boylenet-grid"}}},
            "then": {"properties": {"execution_mode": {"const": "simulation_only"}}},
        },
    ],
}

_REQUIRED_TOP_KEYS = frozenset(CAPABILITY_V1_SCHEMA["required"])
_SIDE_EFFECT_KEYS = frozenset(CAPABILITY_V1_SCHEMA["properties"]["side_effects"]["required"])
_ALLOWED_ROLES = frozenset(CAPABILITY_V1_SCHEMA["properties"]["role"]["enum"])
_ALLOWED_EXECUTION_MODES = frozenset(CAPABILITY_V1_SCHEMA["properties"]["execution_mode"]["enum"])
_ALLOWED_POWER_METERS = frozenset(
    CAPABILITY_V1_SCHEMA["properties"]["power_meter_sources"]["items"]["enum"]
)
_PROJECT_ID_RE = re.compile(CAPABILITY_V1_SCHEMA["properties"]["project_id"]["pattern"])
_SEMVER_RE = re.compile(CAPABILITY_V1_SCHEMA["properties"]["version"]["pattern"])

_FORBIDDEN_IMPORTS = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "os",
        "ctypes",
        "signal",
        "shutil",
        "paramiko",
        "boylenet_ecosystem",
        "jsonschema",
        "yaml",
    }
)

_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "access_token",
        "private_key",
        "password",
        "secret",
        "ssh_key",
        "mac_address",
        "bmc_ip",
        "mgmt_ip",
        "host_ip",
        "internal_ip",
    }
)


def _validate_capability_v1_stdlib(payload: Any) -> list[str]:
    """Pure-stdlib fail-closed validator matching ``capability.v1.schema.json``."""
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return ["root must be a JSON object"]

    keys = set(payload.keys())
    missing = sorted(_REQUIRED_TOP_KEYS - keys)
    extra = sorted(keys - _REQUIRED_TOP_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected additionalProperties: {extra}")
    if missing or extra:
        return errors

    if payload["schema_version"] != "boylenet.ecosystem.capability.v1":
        errors.append(f"invalid schema_version: {payload['schema_version']!r}")

    project_id = payload["project_id"]
    if not isinstance(project_id, str) or not _PROJECT_ID_RE.fullmatch(project_id):
        errors.append(f"invalid project_id: {project_id!r}")

    version = payload["version"]
    if not isinstance(version, str) or not _SEMVER_RE.fullmatch(version):
        errors.append(f"invalid semver version: {version!r}")

    role = payload["role"]
    if not isinstance(role, str) or role not in _ALLOWED_ROLES:
        errors.append(f"invalid role: {role!r}")

    execution_mode = payload["execution_mode"]
    if not isinstance(execution_mode, str) or execution_mode not in _ALLOWED_EXECUTION_MODES:
        errors.append(f"invalid execution_mode: {execution_mode!r}")

    side_effects = payload["side_effects"]
    if not isinstance(side_effects, Mapping):
        errors.append("side_effects must be an object")
    else:
        se_keys = set(side_effects.keys())
        if se_keys != _SIDE_EFFECT_KEYS:
            errors.append(f"side_effects keys mismatch: {sorted(se_keys)}")
        else:
            for flag in sorted(_SIDE_EFFECT_KEYS):
                if type(side_effects[flag]) is not bool:
                    errors.append(f"side_effects.{flag} must be a boolean")
            if execution_mode == "simulation_only" and any(
                side_effects[flag] is True for flag in _SIDE_EFFECT_KEYS
            ):
                errors.append("simulation_only forbids any enabled side_effects flag")

    if project_id == "boylenet-grid" and execution_mode != "simulation_only":
        errors.append("boylenet-grid requires execution_mode == 'simulation_only'")

    for field_name in ("consumes_schemas", "produces_schemas"):
        arr = payload[field_name]
        if not isinstance(arr, list):
            errors.append(f"{field_name} must be a list")
        else:
            seen: set[str] = set()
            for item in arr:
                if not isinstance(item, str) or not (1 <= len(item) <= 128):
                    errors.append(f"{field_name} item must be 1..128 char string: {item!r}")
                elif item in seen:
                    errors.append(f"{field_name} contains duplicate entry: {item!r}")
                else:
                    seen.add(item)

    meters = payload["power_meter_sources"]
    if not isinstance(meters, list):
        errors.append("power_meter_sources must be a list")
    else:
        seen_meters: set[str] = set()
        for item in meters:
            if not isinstance(item, str) or item not in _ALLOWED_POWER_METERS:
                errors.append(f"invalid power_meter_sources item: {item!r}")
            elif item in seen_meters:
                errors.append(f"duplicate power_meter_sources item: {item!r}")
            else:
                seen_meters.add(item)

    if type(payload["legacy_adapted"]) is not bool:
        errors.append("legacy_adapted must be a boolean")

    source_schema = payload["source_schema"]
    if source_schema is not None and (
        not isinstance(source_schema, str) or len(source_schema) > 128
    ):
        errors.append("source_schema must be null or string <= 128 chars")

    notes = payload["notes"]
    if not isinstance(notes, str) or len(notes) > 512:
        errors.append("notes must be a string <= 512 chars")

    return errors


def test_capability_schema_conformance_and_strict_json() -> None:
    cap = get_capability()
    assert _validate_capability_v1_stdlib(cap) == []

    if importlib.util.find_spec("jsonschema") is not None:
        jsonschema = importlib.import_module("jsonschema")
        jsonschema.Draft202012Validator.check_schema(CAPABILITY_V1_SCHEMA)
        validator = jsonschema.Draft202012Validator(CAPABILITY_V1_SCHEMA)
        schema_errors = [err.message for err in validator.iter_errors(cap)]
        assert schema_errors == []

    assert cap["schema_version"] == "boylenet.ecosystem.capability.v1"
    assert cap["project_id"] == "boylenet-bench"
    assert cap["version"] == __version__
    assert cap["role"] == "benchmark_verifier"
    assert cap["execution_mode"] == "offline_analysis"
    assert cap["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": True,
    }
    assert cap["consumes_schemas"] == [SCHEMA_VERSION, CLAIMS_SCHEMA_VERSION]
    assert cap["produces_schemas"] == [SCHEMA_VERSION]
    assert cap["power_meter_sources"] == [
        "rapl_pkg",
        "rapl_psys",
        "nvml_board",
        "external_wall_meter",
    ]
    assert cap["legacy_adapted"] is False
    assert cap["source_schema"] == SCHEMA_VERSION
    assert 0 < len(cap["notes"]) <= 512
    # Notes must accurately document offline commands vs optional bisect subprocess.
    notes_lower = cap["notes"].lower()
    for token in (
        "validate-receipts",
        "stats-compare",
        "opsec-check",
        "drift-check",
        "export-bmf",
        "bisect",
        "subprocess.run",
    ):
        assert token in notes_lower, f"missing expected capability detail in notes: {token}"

    roundtripped = loads_json_strict(dumps_json_strict(cap))
    assert roundtripped == cap


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.__setitem__("schema_version", "boylenet.ecosystem.capability.v0"),
        lambda c: c.__setitem__("project_id", "Invalid Project!"),
        lambda c: c.__setitem__("version", "v0.1"),
        lambda c: c.__setitem__("role", "unknown_role"),
        lambda c: c.__setitem__("execution_mode", "simulation_only"),
        lambda c: c.__setitem__("execution_mode", "unrestricted"),
        lambda c: c["side_effects"].__setitem__("subprocess_execution", 1),
        lambda c: c["side_effects"].__setitem__("extra_flag", False),
        lambda c: c.__setitem__("extra_field", True),
        lambda c: c["power_meter_sources"].append("rapl_pkg"),
        lambda c: c["power_meter_sources"].append("unknown_meter"),
        lambda c: c["consumes_schemas"].append(SCHEMA_VERSION),
        lambda c: c.__setitem__("legacy_adapted", "false"),
        lambda c: c.__setitem__("notes", "x" * 513),
        lambda c: c.pop("notes"),
    ],
)
def test_schema_rejects_invalid_and_unsafe_mutations(
    mutator: Callable[[dict[str, Any]], Any],
) -> None:
    mutated = copy.deepcopy(get_capability())
    mutator(mutated)
    assert _validate_capability_v1_stdlib(mutated), "expected stdlib validator to fail"

    if importlib.util.find_spec("jsonschema") is not None:
        jsonschema = importlib.import_module("jsonschema")
        validator = jsonschema.Draft202012Validator(CAPABILITY_V1_SCHEMA)
        assert list(validator.iter_errors(mutated)), "expected jsonschema validator to fail"


def test_capability_returns_fresh_unaliased_containers() -> None:
    first = get_capability()
    first["execution_mode"] = "live_optional"
    first["side_effects"]["network_egress"] = True
    first["side_effects"]["live_hardware_mutation"] = True
    first["side_effects"]["subprocess_execution"] = False
    first["consumes_schemas"].append("mutated/v99")
    first["produces_schemas"].clear()
    first["power_meter_sources"].clear()
    first["extra"] = "tampered"

    second = get_capability()
    assert second is not first
    assert second["side_effects"] is not first["side_effects"]
    assert second["consumes_schemas"] is not first["consumes_schemas"]
    assert second["produces_schemas"] is not first["produces_schemas"]
    assert second["power_meter_sources"] is not first["power_meter_sources"]
    assert second["execution_mode"] == "offline_analysis"
    assert second["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": True,
    }
    assert second["consumes_schemas"] == [SCHEMA_VERSION, CLAIMS_SCHEMA_VERSION]
    assert second["produces_schemas"] == [SCHEMA_VERSION]
    assert second["power_meter_sources"] == [
        "rapl_pkg",
        "rapl_psys",
        "nvml_board",
        "external_wall_meter",
    ]
    assert "extra" not in second


def test_entry_point_registration_and_zero_ecosystem_dependency() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["version"] == __version__
    assert project["dependencies"] == []

    entry_points = project["entry-points"]
    target = entry_points["boylenet.ecosystem.v1"]["boylenet-bench"]
    assert target == "boylenet_bench.ecosystem:get_capability"

    mod_name, attr_name = target.split(":", 1)
    resolved = getattr(importlib.import_module(mod_name), attr_name)
    assert resolved is get_capability
    assert resolved() == get_capability()

    all_deps = list(project.get("dependencies", ()))
    for opt_deps in project.get("optional-dependencies", {}).values():
        all_deps.extend(opt_deps)
    for dep in all_deps:
        assert "boylenet-ecosystem" not in dep.lower()
        assert "boylenet_ecosystem" not in dep.lower()


def test_ecosystem_module_ast_pure_stdlib_and_no_forbidden_imports() -> None:
    tree = ast.parse(ECOSYSTEM_MODULE.read_text(encoding="utf-8"), filename=str(ECOSYSTEM_MODULE))
    allowed_roots = sys.stdlib_module_names | {"__future__", "boylenet_bench"}
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORTS or root not in allowed_roots:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in _FORBIDDEN_IMPORTS or root not in allowed_roots:
                violations.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "__import__":
                violations.append("dynamic __import__()")
            elif isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                violations.append("dynamic import_module()")
    assert violations == [], f"disallowed imports in ecosystem.py: {violations}"


def test_standalone_isolated_execution_without_boylenet_ecosystem() -> None:
    script = (
        "import importlib.abc, json, socket, subprocess, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "BLOCKED = {\n"
        "    'boylenet_ecosystem', 'atlas', 'grid', 'fabric', 'triad',\n"
        "    'boylenet_observatory_pub', 'yaml', 'jsonschema',\n"
        "}\n"
        "class _BlockSiblings(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in BLOCKED:\n"
        "            raise AssertionError('unexpected external import: ' + fullname)\n"
        "        return None\n"
        "def _forbid(*args, **kwargs):\n"
        "    raise AssertionError('unexpected runtime side effect during get_capability()')\n"
        "sys.meta_path.insert(0, _BlockSiblings())\n"
        "subprocess.run = _forbid\n"
        "subprocess.Popen = _forbid\n"
        "socket.socket = _forbid\n"
        "from boylenet_bench.ecosystem import get_capability\n"
        "cap = get_capability()\n"
        "assert not any(\n"
        "    m == 'boylenet_ecosystem' or m.startswith('boylenet_ecosystem.')\n"
        "    for m in sys.modules\n"
        ")\n"
        "print(json.dumps(cap, allow_nan=False, sort_keys=True))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-I", "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = loads_json_strict(proc.stdout)
    assert loaded == get_capability()


def test_capability_opsec_cleanliness_with_positive_controls() -> None:
    # Dynamic positive controls proving scan_text catches synthetic leaks without literal leaks.
    bad_ip = ".".join(("192", "168", "0", "10"))
    bad_path = "/" + "ho" + "me/alice/workspace"
    bad_host = "worker." + "lo" + "cal"
    assert any(f.rule == "private_ipv4" for f in scan_text(bad_ip))
    assert any(f.rule == "local_abs_path" for f in scan_text(bad_path))
    assert any(f.rule == "internal_hostname" for f in scan_text(bad_host))

    cap = get_capability()
    serialized = dumps_json_strict(cap)
    assert scan_text(serialized, source_path="<capability>") == []
    assert scan_paths([ECOSYSTEM_MODULE]) == []

    # Also verify canonical JSON serialization has no NaN/Infinity tokens or forbidden keys.
    assert json.loads(serialized) == cap

    def _check_keys(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                assert str(key).lower() not in _FORBIDDEN_KEYS
                _check_keys(val)
        elif isinstance(obj, list):
            for item in obj:
                _check_keys(item)

    _check_keys(cap)
