"""Tests for pure-stdlib LLM evaluation and byte-iso regression gate."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

import boylenet_bench
from boylenet_bench import llm_eval, stats
from boylenet_bench.cli import main
from boylenet_bench.llm_eval import (
    ArmEvaluation,
    evaluate_byte_iso_arms,
    mcnemar_exact,
    paired_bootstrap_ci,
    wilson_ci,
)
from boylenet_bench.receipts import dump_json_strict, dumps_json_strict, loads_json_strict

REPO_ROOT = Path(__file__).resolve().parent.parent
LLM_EVAL_SRC = REPO_ROOT / "src" / "boylenet_bench" / "llm_eval.py"


def _exact_two_sided_binom_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def test_public_exports_preserve_stats_paired_bootstrap_ci() -> None:
    assert boylenet_bench.paired_bootstrap_ci is stats.paired_bootstrap_ci
    assert boylenet_bench.llm_paired_bootstrap_ci is llm_eval.paired_bootstrap_ci
    assert boylenet_bench.wilson_ci is llm_eval.wilson_ci
    assert boylenet_bench.mcnemar_exact is llm_eval.mcnemar_exact
    assert boylenet_bench.evaluate_byte_iso_arms is llm_eval.evaluate_byte_iso_arms


def test_llm_eval_ast_zero_asserts_and_pure_stdlib() -> None:
    tree = ast.parse(LLM_EVAL_SRC.read_text(encoding="utf-8"), filename=str(LLM_EVAL_SRC))
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], "llm_eval.py must contain zero bare assert statements (-O safety)"

    allowed_roots = sys.stdlib_module_names | {"__future__", "boylenet_bench"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] in allowed_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] in allowed_roots


def test_wilson_ci_analytical_edges_and_symmetry() -> None:
    z95 = 1.959963984540054
    z2 = z95 * z95

    zero = wilson_ci(0, 10, confidence=0.95)
    assert zero.proportion == 0.0
    assert zero.ci_low == 0.0
    assert math.isclose(zero.ci_high, z2 / (10.0 + z2), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(zero.z_score, z95, rel_tol=1e-12)

    full = wilson_ci(10, 10, confidence=0.95)
    assert full.proportion == 1.0
    assert full.ci_high == 1.0
    assert math.isclose(full.ci_low, 10.0 / (10.0 + z2), rel_tol=1e-12, abs_tol=1e-12)

    half = wilson_ci(5, 10, confidence=0.95)
    assert half.proportion == 0.5
    expected_half_hw = (z95 / (1.0 + z2 / 10.0)) * math.sqrt((0.25 + z2 / 40.0) / 10.0)
    assert math.isclose(half.ci_low, 0.5 - expected_half_hw, rel_tol=1e-12)
    assert math.isclose(half.ci_high, 0.5 + expected_half_hw, rel_tol=1e-12)

    # Exact single-trial boundary cases.
    one_zero = wilson_ci(0, 1)
    one_one = wilson_ci(1, 1)
    assert one_zero.ci_low == 0.0
    assert one_one.ci_high == 1.0
    assert math.isclose(one_zero.ci_high, 1.0 - one_one.ci_low, rel_tol=1e-12)

    # Complement symmetry across confidence levels.
    for conf in (0.80, 0.90, 0.95, 0.99):
        low_res = wilson_ci(3, 17, confidence=conf)
        high_res = wilson_ci(14, 17, confidence=conf)
        assert 0.0 <= low_res.ci_low <= low_res.proportion <= low_res.ci_high <= 1.0
        assert math.isclose(low_res.ci_low, 1.0 - high_res.ci_high, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(low_res.ci_high, 1.0 - high_res.ci_low, rel_tol=1e-12, abs_tol=1e-12)

    assert loads_json_strict(dumps_json_strict(half.to_dict())) == half.to_dict()


@pytest.mark.parametrize(
    ("k", "n", "conf"),
    [
        (True, 10, 0.95),
        (1, True, 0.95),
        (1, 2, True),
        (1, 0, 0.95),
        (0, -5, 0.95),
        (-1, 5, 0.95),
        (6, 5, 0.95),
        (1.0, 5, 0.95),
        (1, 5.0, 0.95),
        (1, 5, 0.0),
        (1, 5, 1.0),
        (1, 5, -0.5),
        (1, 5, 1.2),
        (1, 5, float("nan")),
        (1, 5, float("inf")),
        (1, 5, float("-inf")),
        (1, 5, 1.0 - 1e-17),
    ],
)
def test_wilson_ci_rejects_invalid_inputs(k: Any, n: Any, conf: Any) -> None:
    with pytest.raises(ValueError):
        wilson_ci(k, n, confidence=conf)


@pytest.mark.parametrize(
    ("b", "c", "expected_dir"),
    [
        (0, 0, "TIE"),
        (1, 0, "TIE"),
        (10, 0, "A_BETTER"),
        (0, 10, "B_BETTER"),
        (6, 4, "TIE"),
        (5, 5, "TIE"),
        (12, 3, "A_BETTER"),
        (3, 12, "B_BETTER"),
    ],
)
def test_mcnemar_exact_matches_closed_form_binomial(b: int, c: int, expected_dir: str) -> None:
    res = mcnemar_exact(b, c)
    expected_p = _exact_two_sided_binom_p(b, c)
    assert res.b == b
    assert res.c == c
    assert res.n_discordant == b + c
    assert math.isclose(res.p_value, expected_p, rel_tol=1e-12, abs_tol=1e-12)
    assert res.direction == expected_dir
    if c == 0:
        assert res.odds_ratio is None
        assert res.odds_ratio_finite is False
    else:
        assert res.odds_ratio is not None
        assert res.odds_ratio_finite is True
        assert math.isclose(res.odds_ratio, b / c, rel_tol=1e-12)
    assert loads_json_strict(dumps_json_strict(res.to_dict())) == res.to_dict()


def test_mcnemar_exact_large_counts_no_overflow() -> None:
    res_5k = mcnemar_exact(2600, 2400)
    assert res_5k.n_discordant == 5000
    assert 0.0 < res_5k.p_value < 0.01
    # Normal approx: z = (2600 - 2400) / sqrt(5000) = 2.8284, p ~= 0.00468
    z_approx = (2600 - 2400) / math.sqrt(5000)
    p_approx = math.erfc(z_approx / math.sqrt(2.0))
    assert math.isclose(res_5k.p_value, p_approx, rel_tol=0.05)
    assert res_5k.direction == "A_BETTER"
    assert res_5k.odds_ratio_finite is True
    assert loads_json_strict(dumps_json_strict(res_5k.to_dict())) == res_5k.to_dict()

    res_tie_10k = mcnemar_exact(5000, 5000)
    assert res_tie_10k.p_value == 1.0
    assert res_tie_10k.direction == "TIE"

    res_12k_zero = mcnemar_exact(12_000, 0)
    assert res_12k_zero.n_discordant == 12_000
    assert res_12k_zero.p_value == 0.0
    assert res_12k_zero.odds_ratio is None
    assert res_12k_zero.odds_ratio_finite is False
    assert res_12k_zero.direction == "A_BETTER"
    assert loads_json_strict(dumps_json_strict(res_12k_zero.to_dict())) == res_12k_zero.to_dict()


@pytest.mark.parametrize(
    ("b", "c", "alpha"),
    [
        (True, 1, 0.05),
        (1, False, 0.05),
        (-1, 2, 0.05),
        (2, -1, 0.05),
        (1.5, 2, 0.05),
        (1, 2.5, 0.05),
        (1, 2, 0.0),
        (1, 2, 1.0),
        (1, 2, float("nan")),
        (1, 2, True),
    ],
)
def test_mcnemar_exact_rejects_invalid_inputs(b: Any, c: Any, alpha: Any) -> None:
    with pytest.raises(ValueError):
        mcnemar_exact(b, c, alpha=alpha)


def test_paired_bootstrap_ci_determinism_and_verdicts() -> None:
    a_loss = [1.80, 1.85, 1.78, 1.90, 1.76, 1.84, 1.82, 1.88]
    b_loss = [1.92, 1.97, 1.90, 2.02, 1.88, 1.96, 1.94, 2.00]

    r1 = paired_bootstrap_ci(a_loss, b_loss, n_resamples=1000, seed=42, lower_is_better=True)
    r2 = paired_bootstrap_ci(a_loss, b_loss, n_resamples=1000, seed=42, lower_is_better=True)
    assert r1 == r2
    assert r1.verdict == "A_BETTER"
    assert r1.mean_delta < -0.1
    assert r1.ci_high < 0.0
    assert r1.wins_a == 8
    assert r1.wins_b == 0
    assert r1.ties == 0
    assert 0.0 < r1.p_value < 0.01

    rev = paired_bootstrap_ci(b_loss, a_loss, n_resamples=1000, seed=42, lower_is_better=True)
    assert rev.verdict == "B_BETTER"
    assert rev.ci_low > 0.0
    assert rev.wins_b == 8

    # Higher-is-better flips direction interpretation.
    hib = paired_bootstrap_ci(b_loss, a_loss, n_resamples=1000, seed=42, lower_is_better=False)
    assert hib.verdict == "A_BETTER"
    assert hib.wins_a == 8

    # Identical sequences -> TIE with exact zero delta and p=1.0.
    tie = paired_bootstrap_ci(a_loss, a_loss, n_resamples=500, seed=0)
    assert tie.verdict == "TIE"
    assert tie.mean_delta == 0.0
    assert tie.ci_low == 0.0
    assert tie.ci_high == 0.0
    assert tie.p_value == 1.0
    assert tie.ties == len(a_loss)

    # Noisy crossing-zero deltas -> TIE.
    noisy_a = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    noisy_b = [1.5, 1.5, 1.5, 1.5, 1.5, 1.5]
    noisy = paired_bootstrap_ci(noisy_a, noisy_b, n_resamples=1000, seed=7)
    assert noisy.verdict == "TIE"
    assert noisy.wins_a == 3
    assert noisy.wins_b == 3

    # Single-pair input is supported.
    single = paired_bootstrap_ci([1.0], [2.0], n_resamples=100, seed=0, lower_is_better=True)
    assert single.n_pairs == 1
    assert single.verdict == "A_BETTER"
    assert loads_json_strict(dumps_json_strict(r1.to_dict())) == r1.to_dict()


@pytest.mark.parametrize(
    ("va", "vb", "kwargs"),
    [
        ([], [], {}),
        ([1.0, 2.0], [1.0], {}),
        ([float("nan"), 1.0], [1.0, 1.0], {}),
        ([1.0, float("inf")], [1.0, 1.0], {}),
        ([1.0, float("-inf")], [1.0, 1.0], {}),
        ([True, 1.0], [1.0, 1.0], {}),
        ([1.0, 1.0], [1.0, False], {}),
        ([1.0, 1.0], [1.0, 1.0], {"n_resamples": 99}),
        ([1.0, 1.0], [1.0, 1.0], {"n_resamples": True}),
        ([1.0, 1.0], [1.0, 1.0], {"confidence": 0.0}),
        ([1.0, 1.0], [1.0, 1.0], {"confidence": 1.0}),
        ([1.0, 1.0], [1.0, 1.0], {"confidence": float("nan")}),
        ([1.0, 1.0], [1.0, 1.0], {"seed": True}),
        ([1.0, 1.0], [1.0, 1.0], {"lower_is_better": 1}),
        ([1e308], [-1e308], {}),
    ],
)
def test_paired_bootstrap_ci_rejects_invalid_inputs(
    va: Any, vb: Any, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci(va, vb, **kwargs)


def test_paired_bootstrap_ci_rejects_strings() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci("12", "34")  # type: ignore[arg-type]


def test_evaluate_byte_iso_arms_all_verdicts_and_invariants() -> None:
    losses_low = [1.8, 1.82, 1.79, 1.81, 1.83, 1.78, 1.84, 1.80, 1.82, 1.79]
    losses_high = [1.95, 1.97, 1.94, 1.96, 1.98, 1.93, 1.99, 1.95, 1.97, 1.94]
    pass_mostly = [True] * 12
    fail_mostly = [False] * 12

    arm_win = ArmEvaluation("K3V2", 84.0, losses_low, pass_mostly)
    arm_lose = ArmEvaluation("K2V3", 84.0, losses_high, fail_mostly)
    assert isinstance(arm_win.losses, tuple)
    assert isinstance(arm_win.retrieval_passes, tuple)

    # Note: retrieval length (12) differs cleanly from loss length (10).
    rep_win = evaluate_byte_iso_arms(arm_win, arm_lose, n_resamples=1000, seed=0)
    assert rep_win.byte_iso_verified is True
    assert rep_win.byte_delta == 0.0
    assert rep_win.verdict == "A_BETTER"
    assert rep_win.retrieval_comparison is not None
    assert rep_win.retrieval_comparison.only_a_pass == 12
    assert rep_win.retrieval_comparison.only_b_pass == 0
    assert rep_win.retrieval_comparison.mcnemar.odds_ratio is None
    assert rep_win.retrieval_comparison.mcnemar.odds_ratio_finite is False
    assert loads_json_strict(dumps_json_strict(rep_win.to_dict())) == rep_win.to_dict()

    rep_lose = evaluate_byte_iso_arms(arm_lose, arm_win, n_resamples=1000, seed=0)
    assert rep_lose.verdict == "B_BETTER"

    # Mixed tradeoff: A wins loss, B wins retrieval.
    arm_mixed_a = ArmEvaluation("K3V2", 84.0, losses_low, fail_mostly)
    arm_mixed_b = ArmEvaluation("K2V3", 84.0, losses_high, pass_mostly)
    rep_mixed = evaluate_byte_iso_arms(arm_mixed_a, arm_mixed_b, n_resamples=1000, seed=0)
    assert rep_mixed.byte_iso_verified is True
    assert rep_mixed.verdict == "MIXED_TRADEOFF"

    # Loss-only tie.
    arm_loss_only = ArmEvaluation("K3V2", 84.0, losses_low)
    rep_tie = evaluate_byte_iso_arms(arm_loss_only, arm_loss_only, n_resamples=500, seed=0)
    assert rep_tie.retrieval_comparison is None
    assert rep_tie.verdict == "TIE"

    # Non-byte-iso fails closed.
    arm_heavier = ArmEvaluation("K4V2", 85.0, losses_low, pass_mostly)
    rep_non_iso = evaluate_byte_iso_arms(
        arm_heavier, arm_lose, byte_tolerance=0.0, n_resamples=500, seed=0
    )
    assert rep_non_iso.byte_iso_verified is False
    assert rep_non_iso.byte_delta == 1.0
    assert rep_non_iso.verdict == "NOT_BYTE_ISO"

    # Within tolerance verifies byte-iso.
    rep_tol_ok = evaluate_byte_iso_arms(
        arm_heavier, arm_lose, byte_tolerance=1.0, n_resamples=500, seed=0
    )
    assert rep_tol_ok.byte_iso_verified is True
    assert rep_tol_ok.verdict == "A_BETTER"


def test_evaluate_byte_iso_arms_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ArmEvaluation("   ", 84.0, [1.0])
    with pytest.raises(ValueError):
        ArmEvaluation("A", 0.0, [1.0])
    with pytest.raises(ValueError):
        ArmEvaluation("A", True, [1.0])
    with pytest.raises(ValueError):
        ArmEvaluation("A", float("nan"), [1.0])
    with pytest.raises(ValueError, match="bool"):
        ArmEvaluation("A", 84.0, [1.0], [1, 0])  # type: ignore[list-item]

    a_with_ret = ArmEvaluation("A", 84.0, [1.0, 1.1], [True, False])
    b_no_ret = ArmEvaluation("B", 84.0, [1.2, 1.3], None)
    with pytest.raises(ValueError, match="Both arms"):
        evaluate_byte_iso_arms(a_with_ret, b_no_ret, n_resamples=100)

    b_short_ret = ArmEvaluation("B", 84.0, [1.2, 1.3], [True])
    with pytest.raises(ValueError, match="retrieval length mismatch"):
        evaluate_byte_iso_arms(a_with_ret, b_short_ret, n_resamples=100)

    with pytest.raises(ValueError, match="byte_tolerance"):
        evaluate_byte_iso_arms(a_with_ret, a_with_ret, byte_tolerance=-0.1, n_resamples=100)


def test_cli_llm_eval_end_to_end_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = REPO_ROOT / "examples" / "sample_llm_eval.json"

    rc_json = main(["llm-eval", str(sample), "--n-resamples", "1000", "--json"])
    assert rc_json == 0
    raw_out = capsys.readouterr().out
    payload = loads_json_strict(raw_out)
    assert payload["byte_iso_verified"] is True
    assert payload["arm_a_name"] == "K3V2"
    assert payload["arm_b_name"] == "K2V3"
    assert payload["verdict"] == "A_BETTER"
    assert payload["retrieval_comparison"] is not None

    rc_txt = main(["llm-eval", str(sample), "--n-resamples", "1000"])
    assert rc_txt == 0
    text_out = capsys.readouterr().out
    assert "byte_iso=VERIFIED" in text_out
    assert "retrieval" in text_out

    # Non-byte-iso input exits 2 with fail-closed verdict.
    non_iso = tmp_path / "non_iso.json"
    dump_json_strict(
        {
            "arm_a": {"name": "K3V2", "bytes_per_entry": 84.0, "losses": [1.8, 1.9, 1.7]},
            "arm_b": {"name": "K4V2", "bytes_per_entry": 96.0, "losses": [1.7, 1.8, 1.6]},
            "n_resamples": 500,
        },
        non_iso,
    )
    rc_non_iso = main(["llm-eval", str(non_iso), "--json"])
    assert rc_non_iso == 2
    non_iso_payload = json.loads(capsys.readouterr().out)
    assert non_iso_payload["byte_iso_verified"] is False
    assert non_iso_payload["verdict"] == "NOT_BYTE_ISO"
    assert non_iso_payload["retrieval_comparison"] is None

    # CLI --byte-tolerance override enables byte-iso pass.
    rc_override = main(["llm-eval", str(non_iso), "--byte-tolerance", "12.0", "--json"])
    assert rc_override == 0
    override_payload = json.loads(capsys.readouterr().out)
    assert override_payload["byte_iso_verified"] is True
    assert override_payload["verdict"] == "B_BETTER"

    # CLI --higher-is-better override flips loss direction verdict.
    rc_hib = main(
        ["llm-eval", str(non_iso), "--byte-tolerance", "12.0", "--higher-is-better", "--json"]
    )
    assert rc_hib == 0
    hib_payload = json.loads(capsys.readouterr().out)
    assert hib_payload["verdict"] == "A_BETTER"

    # Invalid JSON specs exit 2 (NaN, duplicate key, unknown key, bool loss, missing file).
    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text(
        '{"arm_a":{"name":"A","bytes_per_entry":84,"losses":[NaN]},'
        '"arm_b":{"name":"B","bytes_per_entry":84,"losses":[1.0]}}',
        encoding="utf-8",
    )
    assert main(["llm-eval", str(bad_nan)]) == 2

    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text('{"arm_a":{},"arm_a":{},"arm_b":{}}', encoding="utf-8")
    assert main(["llm-eval", str(bad_dup)]) == 2

    bad_unknown = tmp_path / "unknown.json"
    dump_json_strict(
        {
            "arm_a": {"name": "A", "bytes_per_entry": 84.0, "losses": [1.0]},
            "arm_b": {"name": "B", "bytes_per_entry": 84.0, "losses": [1.0]},
            "byte_tollerance": 0.0,
        },
        bad_unknown,
    )
    assert main(["llm-eval", str(bad_unknown)]) == 2

    bad_bool = tmp_path / "bool_loss.json"
    dump_json_strict(
        {
            "arm_a": {"name": "A", "bytes_per_entry": 84.0, "losses": [True]},
            "arm_b": {"name": "B", "bytes_per_entry": 84.0, "losses": [1.0]},
        },
        bad_bool,
    )
    assert main(["llm-eval", str(bad_bool)]) == 2

    assert main(["llm-eval", str(tmp_path / "missing.json")]) == 2
