"""Thirteen-class OPSEC and publication-hygiene scanner with built-in positive controls."""

from __future__ import annotations

import fnmatch
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

RULE_NAMES: Final[tuple[str, ...]] = (
    "private_ipv4",
    "partial_lan_octet",
    "internal_hostname",
    "internal_username",
    "local_abs_path",
    "mac_address",
    "enx_mac",
    "gpu_uuid",
    "secret_token",
    "banned_hype",
    "pending_marker",
    "non_noreply_email",
    "symlink_check",
)

_DEFAULT_IGNORE_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)

_DEFAULT_ALLOWED_EMAIL_DOMAINS: Final[frozenset[str]] = frozenset(
    {"users.noreply.github.com", "users.noreply.gitlab.com"}
)

_PRIVATE_IPV4_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\d.])(?:"
    r"10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|172\.(?:1[6-9]|2\d|3[01])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|192\.168\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"|169\.254\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r")(?![\d.])"
)

_PARTIAL_LAN_MASKED_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.])(?:"
    r"(?:10|172|192)\.(?:(?:\d{1,3}|[xX*])\.){2}(?:\d{1,3}|[xX*])"
    r"|(?:[xX*]{1,3}\.){2,3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r")(?![\w.])"
)
_PARTIAL_LAN_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:host|node|box|server|vm|machine|endpoint|worker|rack|cluster|lan|subnet|"
    r"gateway|router|nas|switch|on|at|to|from|via|ssh)\s+`?\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b(?![\w.])"
)
_PARTIAL_LAN_TICK_RE: Final[re.Pattern[str]] = re.compile(
    r"`\.(?:25[0-4]|2[0-4]\d|1\d\d|[1-9]\d?)`"
)

_INTERNAL_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_@/-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:lan|home\.arpa|internal|corp|localdomain|intranet|ts\.net)\b"
    r"|(?<![A-Za-z0-9_@/-])(?!(?:threading|self|cls)\.)"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+local\b(?!\s*\()",
    re.IGNORECASE,
)

_INTERNAL_USER_SSH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:ssh|scp|rsync|sftp)\s+(?:-[A-Za-z]\s+\S+\s+)*[a-z_][a-z0-9_-]*@[A-Za-z0-9._-]+"
)
_INTERNAL_USER_KNOWN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:root|ubuntu|ec2-user|debian|centos|admin|vagrant|pi|labuser)@[A-Za-z0-9._-]+"
)
_INTERNAL_USER_SVC_RE: Final[re.Pattern[str]] = re.compile(r"\bsvc_[a-z0-9_]{2,}\b")
_INTERNAL_USER_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:username|ssh_user|host_user)\s*[:=]\s*[\"']"
    r"(?!(?:example|your_user|user|none)[\"'])"
    r"[a-z_][a-z0-9_.-]{2,}[\"']"
)

_POSIX_HOME_PREFIX = "/" + "(?:" + "ho" + "me|" + "Us" + "ers|" + "ro" + "ot)"
_WIN_USERS_PREFIX = r"[A-Za-z]:\\" + "Us" + "ers\\"
_MNT_USERS_PREFIX = r"/mnt/[A-Za-z]/" + "Us" + "ers/"
_LOCAL_ABS_PATH_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![A-Za-z0-9_./]){_POSIX_HOME_PREFIX}/[A-Za-z0-9._-]+(?:/|\b)"
    rf"|(?<![A-Za-z0-9_]){_WIN_USERS_PREFIX}[A-Za-z0-9._-]+"
    rf"|(?<![A-Za-z0-9_./]){_MNT_USERS_PREFIX}[A-Za-z0-9._-]+"
)

_MAC_ADDR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![0-9A-Fa-f:-])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:-])"
    r"|(?<![0-9A-Fa-f:-])(?:[0-9A-Fa-f]{2}-){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:-])"
)

# Rule 116: systemd predictable USB-NIC MAC interface names (enx<12-hex>).
_ENX_MAC_RE: Final[re.Pattern[str]] = re.compile(r"\benx([0-9a-fA-F]{12})\b")
_LAA_SECOND_HEX_NIBBLES: Final[frozenset[str]] = frozenset("26aeAE")

_URL_BASIC_AUTH_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z][A-Za-z0-9+.-]*://"
    r"(?P<creds>[^/\s:@?#\"'<>]+:[^/\s?#\"'<>]+)@"
    r"(?P<host>\[[^\]]+\]|[^/\s:?#@\"'<>),;]+)"
)

_GPU_UUID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:GP" + r"U|MI" + r"G)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


def _join_alts(parts: Sequence[tuple[str, ...]]) -> str:
    return "|".join("".join(seg) for seg in parts)


_SECRET_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    "|".join(
        (
            r"\bgh" + r"[pousr]_[A-Za-z0-9]{20,}",
            r"\bgithub_" + r"pat_[A-Za-z0-9_]{22,}",
            r"\bs" + r"k-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}",
            r"\b(?:" + r"AK" + r"IA|" + r"AS" + r"IA)[0-9A-Z]{16}\b",
            r"\bxo" + r"x[baprs]-[A-Za-z0-9-]{10,}",
            r"\bAI" + r"za[0-9A-Za-z_-]{30,}",
            r"\bh" + r"f_[A-Za-z0-9]{20,}",
            r"\bgl" + r"pat-[A-Za-z0-9_-]{20,}",
            r"-----BEG" + r"IN (?:[A-Z0-9 ]+ )?PRIV" + r"ATE KE" + r"Y-----",
        )
    )
)

_HYPE_TERM_PARTS: Final[tuple[tuple[str, ...], ...]] = (
    ("ground", "breaking"),
    ("revolu", "tionary"),
    ("game", r"[\s-]", "changing"),
    ("unpre", "cedented"),
    ("world", r"[\s-]", "class"),
    ("best", r"[\s-]", "in", r"[\s-]", "class"),
    ("silver", r"\s+", "bullet"),
    ("blazing(?:ly)?", r"\s+", "fast"),
    ("sota", r"[\s-]", "crushing"),
    ("mind", r"[\s-]", "blowing"),
    ("miracu", "lous"),
    ("flaw", "less"),
    ("bullet", "proof"),
    ("unbeat", "able"),
    ("next", r"[\s-]", "gen"),
    ("paradigm", r"\s+", "shift"),
    ("syner", "gy"),
    ("disrup", "tive"),
    ("100%", r"\s+", "bug", r"[\s-]", "free"),
    ("zero", r"\s+", "bugs"),
    ("guaranteed", r"\s+", "speedup"),
    ("10x", r"\s+", "faster"),
)
_BANNED_HYPE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?i)(?<![A-Za-z0-9_])(?:{_join_alts(_HYPE_TERM_PARTS)})(?![A-Za-z0-9_])"
)

_PENDING_TERM_PARTS: Final[tuple[tuple[str, ...], ...]] = (
    ("T", "BD"),
    ("TO", "DO"),
    ("FIX", "ME"),
    ("X", "XX"),
    ("PLACE", "HOLDER"),
    ("W", "IP"),
    ("TO ", "BE ", "DETERMINED"),
    ("INSERT", "_[A-Z0-9_]+"),
    ("FILL_IN", "_[A-Z0-9_]+"),
)
_PENDING_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    rf"\b(?:{_join_alts(_PENDING_TERM_PARTS)})\b|<(?:"
    + "T"
    + "BD)>|\\[(?:"
    + "T"
    + "BD|INSERT[^\\]]*)\\]"
)

_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})(?![A-Za-z0-9.-])"
)
_WIN_ABS_TARGET_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")


@dataclass(frozen=True, slots=True)
class OpsecConfig:
    """Optional project-specific OPSEC policy extensions."""

    deny_usernames: tuple[str, ...] = ()
    deny_hostnames: tuple[str, ...] = ()
    deny_octets: tuple[str, ...] = ()
    allowed_email_domains: tuple[str, ...] = ()
    ignore_globs: tuple[str, ...] = ()
    ignore_dirs: frozenset[str] = field(default_factory=lambda: _DEFAULT_IGNORE_DIRS)

    @classmethod
    def from_env(cls) -> OpsecConfig:
        """Load optional deny lists from BOYLENET_OPSEC_* environment variables."""

        def _split_env(name: str) -> tuple[str, ...]:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return ()
            return tuple(item.strip() for item in raw.split(",") if item.strip())

        return cls(
            deny_usernames=_split_env("BOYLENET_OPSEC_DENY_USERNAMES"),
            deny_hostnames=_split_env("BOYLENET_OPSEC_DENY_HOSTNAMES"),
            deny_octets=_split_env("BOYLENET_OPSEC_DENY_OCTETS"),
            allowed_email_domains=_split_env("BOYLENET_OPSEC_ALLOW_EMAIL_DOMAINS"),
        )


@dataclass(frozen=True, slots=True)
class OpsecFinding:
    """Single finding emitted by the OPSEC hygiene scanner."""

    rule: str
    path: str
    line: int
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "path": self.path,
            "line": self.line,
            "excerpt": self.excerpt,
        }


@dataclass(frozen=True, slots=True)
class SelfTestResult:
    """Outcome of built-in positive and negative controls for all 13 rules."""

    passed: bool
    fired_rules: dict[str, bool]
    negative_control_findings: tuple[OpsecFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "fired_rules": dict(self.fired_rules),
            "rules_passed": sum(1 for ok in self.fired_rules.values() if ok),
            "rules_total": len(self.fired_rules),
            "negative_control_findings": [f.to_dict() for f in self.negative_control_findings],
        }


def _truncate_excerpt(line: str, limit: int = 120) -> str:
    stripped = line.strip()
    if len(stripped) <= limit:
        return stripped
    return stripped[: limit - 3] + "..."


def _redact_match(text: str, start: int, end: int) -> str:
    token_len = end - start
    return _truncate_excerpt(f"{text[:start]}<REDACTED_SECRET len={token_len}>{text[end:]}")


def _is_binary_bytes(sample: bytes) -> bool:
    return b"\x00" in sample


def _is_ignored_rel(rel_posix: str, ignore_globs: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(rel_posix, pat) for pat in ignore_globs)


def _is_laa_mac_hex(mac_hex: str) -> bool:
    """Return True for IEEE locally-administered unicast MACs (2nd hex char in [26aeAE])."""
    return len(mac_hex) >= 2 and mac_hex[1] in _LAA_SECOND_HEX_NIBBLES


def _is_rfc2606_exempt_host(raw_host: str) -> bool:
    """Return True for hosts strictly under RFC 2606 .example or .invalid TLDs."""
    host = raw_host.strip("[]").lower().rstrip(".")
    return (
        bool(host)
        and not host.startswith(".")
        and ".." not in host
        and host.endswith((".example", ".invalid"))
    )


def _match_partial_lan(line: str, deny_octets: Sequence[str]) -> str | None:
    for pattern in (_PARTIAL_LAN_MASKED_RE, _PARTIAL_LAN_CUE_RE, _PARTIAL_LAN_TICK_RE):
        hit = pattern.search(line)
        if hit:
            # Ignore masked patterns without wildcards (pure IPs handled by private_ipv4).
            if pattern is _PARTIAL_LAN_MASKED_RE and not any(ch in hit.group(0) for ch in "xX*"):
                continue
            return _truncate_excerpt(line)
    for octet in deny_octets:
        cleaned = octet.lstrip(".")
        if cleaned and re.search(rf"(?<![\dA-Za-z_])\.{re.escape(cleaned)}\b(?![\d.])", line):
            return _truncate_excerpt(line)
    return None


def scan_text(
    text: str,
    *,
    source_path: str = "<memory>",
    config: OpsecConfig | None = None,
) -> list[OpsecFinding]:
    """Scan UTF-8 text content against all 12 content-based OPSEC rules."""
    cfg = OpsecConfig() if config is None else config
    allowed_domains = _DEFAULT_ALLOWED_EMAIL_DOMAINS | {
        d.lower() for d in cfg.allowed_email_domains
    }

    deny_user_res = [
        re.compile(rf"(?i)(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
        for name in cfg.deny_usernames
        if name.strip()
    ]
    deny_host_res = [
        re.compile(rf"(?i)(?<![A-Za-z0-9_.-]){re.escape(host)}(?![A-Za-z0-9_.-])")
        for host in cfg.deny_hostnames
        if host.strip()
    ]

    findings: list[OpsecFinding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if _PRIVATE_IPV4_RE.search(line):
            findings.append(
                OpsecFinding("private_ipv4", source_path, line_no, _truncate_excerpt(line))
            )

        partial_excerpt = _match_partial_lan(line, cfg.deny_octets)
        if partial_excerpt is not None:
            findings.append(
                OpsecFinding("partial_lan_octet", source_path, line_no, partial_excerpt)
            )

        if _INTERNAL_HOST_RE.search(line) or any(rx.search(line) for rx in deny_host_res):
            findings.append(
                OpsecFinding("internal_hostname", source_path, line_no, _truncate_excerpt(line))
            )

        if (
            _INTERNAL_USER_SSH_RE.search(line)
            or _INTERNAL_USER_KNOWN_RE.search(line)
            or _INTERNAL_USER_SVC_RE.search(line)
            or _INTERNAL_USER_ASSIGN_RE.search(line)
            or any(rx.search(line) for rx in deny_user_res)
        ):
            findings.append(
                OpsecFinding("internal_username", source_path, line_no, _truncate_excerpt(line))
            )

        if _LOCAL_ABS_PATH_RE.search(line):
            findings.append(
                OpsecFinding("local_abs_path", source_path, line_no, _truncate_excerpt(line))
            )

        if _MAC_ADDR_RE.search(line):
            findings.append(
                OpsecFinding("mac_address", source_path, line_no, _truncate_excerpt(line))
            )

        for enx_hit in _ENX_MAC_RE.finditer(line):
            if not _is_laa_mac_hex(enx_hit.group(1)):
                findings.append(
                    OpsecFinding("enx_mac", source_path, line_no, _truncate_excerpt(line))
                )
                break

        if _GPU_UUID_RE.search(line):
            findings.append(OpsecFinding("gpu_uuid", source_path, line_no, _truncate_excerpt(line)))

        exempt_url_spans: list[tuple[int, int]] = []
        url_auth_hit: re.Match[str] | None = None
        for auth_hit in _URL_BASIC_AUTH_RE.finditer(line):
            if _is_rfc2606_exempt_host(auth_hit.group("host")):
                exempt_url_spans.append((auth_hit.start(), auth_hit.end()))
            elif url_auth_hit is None:
                url_auth_hit = auth_hit

        secret_hit = _SECRET_TOKEN_RE.search(line)
        if secret_hit:
            findings.append(
                OpsecFinding(
                    "secret_token",
                    source_path,
                    line_no,
                    _redact_match(line, secret_hit.start(), secret_hit.end()),
                )
            )
        elif url_auth_hit is not None:
            findings.append(
                OpsecFinding(
                    "secret_token",
                    source_path,
                    line_no,
                    _redact_match(line, url_auth_hit.start("creds"), url_auth_hit.end("creds")),
                )
            )

        if _BANNED_HYPE_RE.search(line):
            findings.append(
                OpsecFinding("banned_hype", source_path, line_no, _truncate_excerpt(line))
            )

        if _PENDING_MARKER_RE.search(line):
            findings.append(
                OpsecFinding("pending_marker", source_path, line_no, _truncate_excerpt(line))
            )

        for email_hit in _EMAIL_RE.finditer(line):
            if any(
                start <= email_hit.start() and email_hit.end() <= end
                for start, end in exempt_url_spans
            ):
                continue
            domain = email_hit.group(1).lower()
            if domain not in allowed_domains:
                findings.append(
                    OpsecFinding("non_noreply_email", source_path, line_no, _truncate_excerpt(line))
                )
                break

    return findings


def _check_symlink(link_path: Path, root_resolved: Path, display_path: str) -> OpsecFinding | None:
    try:
        raw_target = os.readlink(link_path)
    except OSError as exc:
        return OpsecFinding("symlink_check", display_path, 0, f"unreadable symlink: {exc}")

    if os.path.isabs(raw_target) or _WIN_ABS_TARGET_RE.match(raw_target):
        return OpsecFinding(
            "symlink_check", display_path, 0, f"absolute symlink target: {raw_target}"
        )

    try:
        resolved = link_path.resolve(strict=False)
    except OSError as exc:
        return OpsecFinding("symlink_check", display_path, 0, f"unresolvable symlink: {exc}")

    if not link_path.exists():
        return OpsecFinding(
            "symlink_check", display_path, 0, f"dangling symlink target: {raw_target}"
        )

    if not resolved.is_relative_to(root_resolved):
        return OpsecFinding(
            "symlink_check", display_path, 0, f"symlink escapes scan root: {raw_target}"
        )
    return None


def _scan_file(file_path: Path, display_path: str, config: OpsecConfig) -> list[OpsecFinding]:
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        return [OpsecFinding("symlink_check", display_path, 0, f"unreadable file: {exc}")]
    if _is_binary_bytes(raw[:8192]):
        return []
    text = raw.decode("utf-8", errors="replace")
    return scan_text(text, source_path=display_path, config=config)


def scan_paths(
    paths: Iterable[Path | str], *, config: OpsecConfig | None = None
) -> list[OpsecFinding]:
    """Scan files and directories recursively against all 13 OPSEC rules."""
    cfg = OpsecConfig() if config is None else config
    findings: list[OpsecFinding] = []

    for raw_path in paths:
        target = Path(raw_path)
        if target.is_symlink():
            root_ref = target.parent.resolve(strict=False)
            link_finding = _check_symlink(target, root_ref, str(target))
            if link_finding is not None:
                findings.append(link_finding)
            continue
        if not target.exists():
            raise FileNotFoundError(f"OPSEC scan target does not exist: {target}")
        if target.is_file():
            findings.extend(_scan_file(target, str(target), cfg))
            continue

        root_resolved = target.resolve(strict=True)
        for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
            current_dir = Path(dirpath)
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                child = current_dir / dname
                rel_posix = child.relative_to(root_resolved).as_posix()
                if dname in cfg.ignore_dirs or dname.endswith(".egg-info"):
                    continue
                if _is_ignored_rel(rel_posix, cfg.ignore_globs):
                    continue
                if child.is_symlink():
                    link_finding = _check_symlink(child, root_resolved, rel_posix)
                    if link_finding is not None:
                        findings.append(link_finding)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                child = current_dir / fname
                rel_posix = child.relative_to(root_resolved).as_posix()
                if _is_ignored_rel(rel_posix, cfg.ignore_globs):
                    continue
                if child.is_symlink():
                    link_finding = _check_symlink(child, root_resolved, rel_posix)
                    if link_finding is not None:
                        findings.append(link_finding)
                    continue
                findings.extend(_scan_file(child, rel_posix, cfg))

    findings.sort(key=lambda item: (item.path, item.line, item.rule, item.excerpt))
    return findings


def build_synthetic_positive_samples() -> dict[str, str]:
    """Assemble synthetic positive controls dynamically without literal leaks in source."""
    return {
        "private_ipv4": "addr=" + ".".join(("192", "168", "50", "17")),
        "partial_lan_octet": "node "
        + "."
        + "42 responded; mask="
        + ".".join(("10", "0", "x", "9")),
        "internal_hostname": "target=" + "buildbox" + "." + "home.arpa",
        "internal_username": "run=" + "s" + "sh " + "lab" + "user" + "@" + "target.example",
        "local_abs_path": "path=" + "/" + "ho" + "me/" + "sampleacct/workspace",
        "mac_address": "mac=" + ":".join(("aa", "bb", "cc", "dd", "ee", "ff")),
        "enx_mac": "iface=" + "en" + "x" + "".join(("00", "11", "22", "33", "44", "55")),
        "gpu_uuid": "id=" + "GP" + "U-" + "12345678-1234-1234-1234-123456789abc",
        "secret_token": "tok=" + "gh" + "p_" + ("A1b2" * 6),
        "banned_hype": "This is a " + "ground" + "breaking" + " change.",
        "pending_marker": "status: " + "TO" + "DO" + " fill metrics",
        "non_noreply_email": "contact=" + "dev" + "@" + "example.org",
    }


def run_self_test() -> SelfTestResult:
    """Verify all 13 OPSEC detectors fire on synthetic leaks and stay quiet on clean text."""
    samples = build_synthetic_positive_samples()
    fired: dict[str, bool] = {}

    for rule_name, sample in samples.items():
        hits = scan_text(sample, source_path=f"<self-test:{rule_name}>")
        fired[rule_name] = any(h.rule == rule_name for h in hits)

    negative_control_findings: list[OpsecFinding] = []
    with tempfile.TemporaryDirectory(prefix="boylenet-opsec-selftest-") as tmp:
        tmp_root = Path(tmp)
        safe_file = tmp_root / "clean.txt"
        safe_content = "\n".join(
            (
                "Author: Matthew Boyle <132790785+mcboyle@users.noreply.github.com>",
                "Python >= 3.12, tested on 3.14.4 with p < .05 and delta = 0.042.",
                "Resolution: 1920x1080, memory: 24576 MiB = 24.0 GiB.",
                "Shebang: #!/usr/bin/env python3",
                "Local thread state: threading.local()",
                "Locally administered USB NIC: enx02005e005301",
                "Synthetic RFC 2606 fixture: https://user:pass@host.example/",
                "Synthetic RFC 2606 fixture: https://user:pass@host.invalid/",
            )
        )
        safe_file.write_text(safe_content, encoding="utf-8")
        safe_link = tmp_root / "safe_rel_link.txt"
        os.symlink("clean.txt", safe_link)
        negative_control_findings.extend(scan_paths([tmp_root]))

        bad_link = tmp_root / "bad_abs_link.txt"
        os.symlink(os.path.join(tmp, "clean.txt"), bad_link)
        link_hits = scan_paths([tmp_root])
        fired["symlink_check"] = any(
            h.rule == "symlink_check" and "bad_abs_link.txt" in h.path for h in link_hits
        )

    all_rules_present = set(fired.keys()) == set(RULE_NAMES)
    passed = all_rules_present and all(fired.values()) and not negative_control_findings
    return SelfTestResult(
        passed=passed,
        fired_rules={name: fired.get(name, False) for name in RULE_NAMES},
        negative_control_findings=tuple(negative_control_findings),
    )
