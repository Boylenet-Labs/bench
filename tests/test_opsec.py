"""Tests for 13-class OPSEC hygiene scanner."""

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


def test_builtin_self_test_fires_all_13_rules() -> None:
    result = run_self_test()
    assert len(RULE_NAMES) == 13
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


def test_enx_mac_flags_globally_unique_and_exempts_laa() -> None:
    prefix = "en" + "x"
    global_zero = prefix + "".join(("00", "11", "22", "33", "44", "55"))
    global_four = prefix + "".join(("a4", "bb", "cc", "dd", "ee", "ff"))
    global_mcast_u = prefix + "".join(("01", "11", "22", "33", "44", "55"))
    global_mcast_l = prefix + "".join(("03", "11", "22", "33", "44", "55"))

    for sample in (global_zero, global_four, global_mcast_u, global_mcast_l):
        hits = scan_text(f"iface={sample}")
        assert [h.rule for h in hits] == ["enx_mac"], f"expected enx_mac for {sample!r}, got {hits}"

    # Must not stop after an exempt LAA interface on the same line.
    mixed_hits = scan_text(f"lo_laa=enx02005e005301 real={global_zero}")
    assert any(h.rule == "enx_mac" for h in mixed_hits)

    # Word boundaries must be respected.
    assert scan_text(f"notaboundary{global_zero} {global_zero}0") == []

    # IEEE locally-administered unicast MACs (2nd hex digit in [26aeAE]) are exempt.
    laa_samples = (
        "enx02005e005301",
        "enx061122334455",
        "enx0a1122334455",
        "enx0e1122334455",
        "enx0A1122334455",
        "enx0E1122334455",
    )
    for laa in laa_samples:
        assert scan_text(f"iface={laa}") == [], f"unexpected finding for exempt LAA {laa!r}"


def test_url_basic_auth_exempts_rfc2606_example_and_invalid() -> None:
    scheme = "ht" + "tps://"
    # RFC 2606 .example and .invalid fixtures must not trigger secret_token or email FPs.
    exempt_urls = (
        "https://user:pass@host.example/",
        "http://svc:token123@api.sub.example:8443/v1",
        "https://user:pass@host.invalid/",
        "https://USER:PASS@HOST.INVALID./path",
    )
    for url in exempt_urls:
        assert scan_text(url) == [], f"unexpected finding for RFC 2606 URL {url!r}"

    # Non-RFC-2606 URL credentials must be caught and redacted.
    secret_pw = "s3cr" + "et99"
    at_pw = "p" + "@" + "host.example"
    non_exempt_cases = (
        (f"{scheme}{'svcacct'}:{secret_pw}@{'api.vendor'}.{'org'}/", secret_pw),
        (f"{scheme}{'u'}:{secret_pw}@{'host.example'}.{'evil.org'}/", secret_pw),
        (f"{scheme}{'u'}:{secret_pw}@{'evil'}.{'org'}/foo.example", secret_pw),
        (f"{scheme}{'u'}:{at_pw}@{'evil'}.{'org'}/", at_pw),
        (
            f"https://user:pass@host.example/ {scheme}{'real'}:{secret_pw}@{'prod'}.{'org'}/",
            secret_pw,
        ),
    )
    for sample, redacted_needle in non_exempt_cases:
        hits = scan_text(sample)
        secret_hits = [h for h in hits if h.rule == "secret_token"]
        assert secret_hits, f"expected secret_token for {sample!r}, got {hits}"
        assert redacted_needle not in secret_hits[0].excerpt
        assert "<REDACTED_SECRET" in secret_hits[0].excerpt

    # Exempt URL span must not hide a real non-noreply email later on the same line.
    trailing_email = scan_text(f"https://user:pass@host.example/ contact={'dev'}@{'example.org'}")
    assert {h.rule for h in trailing_email} == {"non_noreply_email"}

    # Real secret token embedded inside an .example URL must still be caught.
    embedded_tok = "gh" + "p_" + ("K3m4" * 6)
    embedded_hits = scan_text(f"{scheme}user:{embedded_tok}@host.example/")
    assert any(h.rule == "secret_token" for h in embedded_hits)
    assert all(embedded_tok not in h.excerpt for h in embedded_hits)


def test_repo_itself_passes_opsec_scan() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    findings = scan_paths([repo_root])
    assert findings == [], f"Unexpected OPSEC findings in repo: {findings}"
