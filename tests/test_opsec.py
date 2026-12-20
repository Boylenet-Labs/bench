"""Tests for 12-class OPSEC hygiene scanner."""

from __future__ import annotations

import os
from pathlib import Path

from boylenet_bench.opsec import (
    RULE_NAMES,
    OpsecConfig,
    build_synthetic_positive_samples,
    run_self_test,
    scan_paths,
    scan_text,
)


def test_builtin_self_test_fires_all_12_rules() -> None:
    result = run_self_test()
    assert len(RULE_NAMES) == 12
    assert result.passed, f"OPSEC self-test failed: {result.to_dict()}"
    assert all(result.fired_rules[name] for name in RULE_NAMES)
    assert not result.negative_control_findings


def test_secret_token_is_redacted_in_excerpt() -> None:
    secret_value = "gh" + "p_" + ("Z9y8" * 6)
    findings = scan_text(f"token={secret_value}")
    assert len(findings) == 1
    assert findings[0].rule == "secret_token"
    assert secret_value not in findings[0].excerpt
    assert "<REDACTED_SECRET" in findings[0].excerpt


def test_positive_samples_map_to_expected_rules() -> None:
    samples = build_synthetic_positive_samples()
    for rule_name, sample in samples.items():
        hits = scan_text(sample)
        assert any(h.rule == rule_name for h in hits), f"{rule_name} did not fire on {sample!r}"


def test_clean_stats_and_code_avoid_false_positives() -> None:
    clean_lines = "\n".join(
        (
            "Author: Matthew Boyle <132790785+mcboyle@users.noreply.github.com>",
            "Tested on Python 3.12.7 and 3.14.4 with p < .05 and r = .88.",
            "Format specifier: f'{x:.2f}' and delta = 0.012.",
            "Shebang: #!/usr/bin/env python3",
            "Thread local: state = threading.local()",
            "Null device redirect: > /dev/null 2>&1",
        )
    )
    assert scan_text(clean_lines) == []


def test_custom_config_deny_lists_and_email_allowlist() -> None:
    cfg = OpsecConfig(
        deny_usernames=("custom_acct_xyz",),
        deny_hostnames=("rig-alpha.example",),
        deny_octets=("177",),
        allowed_email_domains=("allowed.example",),
    )
    text = "\n".join(
        (
            "operator custom_acct_xyz logged into rig-alpha.example",
            "ping .177 failed",
            "team" + "@" + "allowed.example",
        )
    )
    hits = scan_text(text, config=cfg)
    rules = {h.rule for h in hits}
    assert {"internal_username", "internal_hostname", "partial_lan_octet"} == rules


def test_symlink_checks_catch_abs_dangling_and_escaping(tmp_path: Path) -> None:
    scan_root = tmp_path / "repo"
    scan_root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    inside = scan_root / "inside.txt"
    inside.write_text("inside", encoding="utf-8")

    os.symlink("inside.txt", scan_root / "ok_rel.txt")
    os.symlink(str(inside), scan_root / "bad_abs.txt")
    os.symlink("missing_target.txt", scan_root / "bad_dangling.txt")
    os.symlink("../outside.txt", scan_root / "bad_escape.txt")

    findings = scan_paths([scan_root])
    flagged_paths = {f.path for f in findings if f.rule == "symlink_check"}
    assert "ok_rel.txt" not in flagged_paths
    assert flagged_paths == {"bad_abs.txt", "bad_dangling.txt", "bad_escape.txt"}


def test_repo_itself_passes_opsec_scan() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    findings = scan_paths([repo_root])
    assert findings == [], f"Unexpected OPSEC findings in repo: {findings}"
