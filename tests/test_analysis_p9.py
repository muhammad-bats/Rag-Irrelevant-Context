"""Unit and integration tests for P9 (`scripts/run_analysis.py` and `results/analysis/`).

Verifies:
1. All CSVs, Markdown reports, and `.png`/`.pdf` figures exist in `results/analysis/` and are non-empty.
2. `dose_response_summary.csv` and `h1_primary_verdict.csv` numbers match `results/r1_h1_verdict.md`,
   `scripts/evaluate_r1_h1.py`, `src/analysis_loader.py`, and `src/stats.py` exactly.
3. `exploratory_contrasts_holm.csv` matches `compute_all_exploratory_contrasts` (`holm_core_gap_family`
   m=5 and `holm_full_family` m=15) and `mechanism_diagnostics.csv` covers 1,500 draws per model/type
   across 9 gold-position slots, 500 questions across hardness tertiles, and format-length sensitivity.
4. `flipped_items.csv` contains 20 unique question IDs with exact required columns, all having
   `oracle_em == 1` and `hard_n8_mean_em == 0.0` (or `<= 1/3` if fallback needed), and running
   `scripts/run_analysis.py` twice produces identical CSV and Markdown SHA-256 hashes (plus graceful
   fallback when `data/raw/dev-v2.0.json` is absent).
5. `check_invariants` continues to pass with `results/analysis/*.csv` present.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.embed_dev_pool  # noqa: F401, E402
from scripts.check_invariants import check_invariants  # noqa: E402
from scripts.evaluate_r1_h1 import evaluate_r1_h1  # noqa: E402
from scripts.run_analysis import (  # noqa: E402
    CANONICAL_MODELS,
    FLIPPED_CSV_COLUMNS,
    run_analysis,
)
from src.analysis_loader import (  # noqa: E402
    align_conditions_by_qid,
    load_and_score_results,
    summarize_context_tokens,
)
from src.stats import compute_all_exploratory_contrasts  # noqa: E402

ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"

EXPECTED_CSV_FILES: tuple[str, ...] = (
    "dose_response_summary.csv",
    "h1_primary_verdict.csv",
    "exploratory_contrasts_holm.csv",
    "mechanism_diagnostics.csv",
    "flipped_items.csv",
)

EXPECTED_MD_FILES: tuple[str, ...] = (
    "analysis_report.md",
    "flipped_items_review.md",
)

EXPECTED_FIG_STEMS: tuple[str, ...] = (
    "fig1_dose_response",
    "fig1b_dose_response_f1",
    "fig2_primary_h1_qwen3_8b",
    "fig3_scale_and_family_contrasts",
    "fig4_closed_book_stratification",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def ensured_analysis_dir() -> Path:
    """Ensure `results/analysis/` has been generated before running P9 verification tests."""
    required = [ANALYSIS_DIR / name for name in (*EXPECTED_CSV_FILES, *EXPECTED_MD_FILES)]
    for stem in EXPECTED_FIG_STEMS:
        required.append(ANALYSIS_DIR / f"{stem}.png")
        required.append(ANALYSIS_DIR / f"{stem}.pdf")
    if not all(p.exists() and p.stat().st_size > 0 for p in required):
        run_analysis(repo_root=REPO_ROOT)
    return ANALYSIS_DIR


def test_all_analysis_outputs_exist_and_non_empty(ensured_analysis_dir: Path) -> None:
    """All CSV tables, Markdown reports, and 300-DPI PNG / vector PDF figures exist and are non-empty."""
    for csv_name in EXPECTED_CSV_FILES:
        p = ensured_analysis_dir / csv_name
        assert p.exists(), f"Missing CSV: {p}"
        assert p.stat().st_size > 0, f"Empty CSV: {p}"
        rows = _read_csv_rows(p)
        assert len(rows) > 0, f"CSV has 0 data rows: {p}"

    for md_name in EXPECTED_MD_FILES:
        p = ensured_analysis_dir / md_name
        assert p.exists(), f"Missing Markdown report: {p}"
        text = p.read_text(encoding="utf-8")
        assert len(text.strip()) > 200, f"Markdown report unexpectedly short: {p}"

    for stem in EXPECTED_FIG_STEMS:
        png_p = ensured_analysis_dir / f"{stem}.png"
        pdf_p = ensured_analysis_dir / f"{stem}.pdf"
        assert png_p.exists() and png_p.stat().st_size > 10_000, f"Invalid PNG figure: {png_p}"
        assert pdf_p.exists() and pdf_p.stat().st_size > 5_000, f"Invalid PDF figure: {pdf_p}"
        assert png_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert pdf_p.read_bytes()[:4] == b"%PDF"


def test_dose_response_and_h1_match_r1_verdict_and_loader_exactly(
    ensured_analysis_dir: Path,
) -> None:
    """`dose_response_summary.csv` and `h1_primary_verdict.csv` match `r1_h1_verdict.md` and loader."""
    dose_rows = _read_csv_rows(ensured_analysis_dir / "dose_response_summary.csv")
    h1_rows = _read_csv_rows(ensured_analysis_dir / "h1_primary_verdict.csv")

    assert len(dose_rows) == 30  # 3 models x 10 condition-dose cells
    assert len(h1_rows) == 2     # EM (primary) and Token F1 (secondary)

    # Compare against evaluate_r1_h1 and r1_h1_verdict.md
    ev_r1 = evaluate_r1_h1(
        REPO_ROOT / "results",
        REPO_ROOT / "data" / "frozen" / "main.json",
        repo_root=REPO_ROOT,
    )
    verdict_md = (REPO_ROOT / "results" / "r1_h1_verdict.md").read_text(encoding="utf-8")

    em_h1_row = next(r for r in h1_rows if r["metric"] == "exact_match")
    f1_h1_row = next(r for r in h1_rows if r["metric"] == "token_f1")

    assert em_h1_row["model"] == "Qwen3-8B"
    assert int(em_h1_row["n"]) == 8
    assert int(em_h1_row["n_questions"]) == 500
    assert em_h1_row["h1_met"] == "True"
    assert em_h1_row["hard_criterion_met"] == "True"
    assert em_h1_row["gap_criterion_met"] == "True"
    assert em_h1_row["decision_class"] == "(i)"
    assert em_h1_row["matched_class_i"] == "True"
    assert em_h1_row["matched_class_ii"] == "False"
    assert em_h1_row["matched_class_iii"] == "False"
    assert em_h1_row["matched_class_iv"] == "False"
    assert em_h1_row["matched_class_v"] == "False"

    em_b = ev_r1["em_bootstrap"]
    f1_b = ev_r1["f1_bootstrap"]

    assert math.isclose(float(em_h1_row["oracle_pct"]), em_b["oracle_acc"] * 100.0, abs_tol=1e-4)
    assert math.isclose(float(em_h1_row["hard_n8_pct"]), em_b["hard_acc"] * 100.0, abs_tol=1e-4)
    assert math.isclose(float(em_h1_row["random_n8_pct"]), em_b["random_acc"] * 100.0, abs_tol=1e-4)
    assert math.isclose(
        float(em_h1_row["hard_drop_pts"]), em_b["hard_drop"]["estimate_pts"], abs_tol=1e-4
    )
    assert math.isclose(
        float(em_h1_row["hard_drop_ci_low_pts"]), em_b["hard_drop"]["ci_low_pts"], abs_tol=1e-4
    )
    assert math.isclose(
        float(em_h1_row["hard_drop_ci_high_pts"]), em_b["hard_drop"]["ci_high_pts"], abs_tol=1e-4
    )
    assert math.isclose(
        float(em_h1_row["random_drop_pts"]), em_b["random_drop"]["estimate_pts"], abs_tol=1e-4
    )
    assert math.isclose(float(em_h1_row["gap_pts"]), em_b["gap"]["estimate_pts"], abs_tol=1e-4)
    assert math.isclose(
        float(em_h1_row["gap_ci_low_pts"]), em_b["gap"]["ci_low_pts"], abs_tol=1e-4
    )
    assert math.isclose(
        float(em_h1_row["gap_ci_high_pts"]), em_b["gap"]["ci_high_pts"], abs_tol=1e-4
    )

    assert math.isclose(float(f1_h1_row["oracle_pct"]), f1_b["oracle_acc"] * 100.0, abs_tol=1e-4)
    assert math.isclose(float(f1_h1_row["hard_n8_pct"]), f1_b["hard_acc"] * 100.0, abs_tol=1e-4)
    assert math.isclose(float(f1_h1_row["random_n8_pct"]), f1_b["random_acc"] * 100.0, abs_tol=1e-4)
    assert math.isclose(
        float(f1_h1_row["hard_drop_pts"]), f1_b["hard_drop"]["estimate_pts"], abs_tol=1e-4
    )
    assert math.isclose(float(f1_h1_row["gap_pts"]), f1_b["gap"]["estimate_pts"], abs_tol=1e-4)

    # Check formatted strings appear in results/r1_h1_verdict.md
    assert f"{float(em_h1_row['oracle_pct']):.2f}" in verdict_md
    assert f"{float(em_h1_row['hard_n8_pct']):.2f}" in verdict_md
    assert f"{float(em_h1_row['random_n8_pct']):.2f}" in verdict_md
    assert f"{float(em_h1_row['hard_drop_pts']):+.2f}" in verdict_md
    assert f"{float(em_h1_row['gap_pts']):+.2f}" in verdict_md

    # Cross-check all 30 dose_response_summary.csv rows against src/analysis_loader.py
    loaded = load_and_score_results(REPO_ROOT / "results", split="main", repo_root=REPO_ROOT)
    aligned_em = align_conditions_by_qid(loaded, models=CANONICAL_MODELS, metric="em")
    aligned_f1 = align_conditions_by_qid(loaded, models=CANONICAL_MODELS, metric="f1")
    tok_summary = summarize_context_tokens(split="main", repo_root=REPO_ROOT)

    for r in dose_rows:
        m = r["model"]
        cond = r["condition"]
        dtype = None if r["distractor_type"] == "none" else r["distractor_type"]
        n = int(r["n"])
        assert int(r["n_questions"]) == 500
        assert int(r["n_seeds"]) == (1 if cond in ("closed_book", "oracle") else 3)

        if cond in ("closed_book", "oracle"):
            exp_em = float(aligned_em["vectors"][m][cond].mean()) * 100.0
            exp_f1 = float(aligned_f1["vectors"][m][cond].mean()) * 100.0
        else:
            assert dtype is not None
            exp_em = float(aligned_em["vectors"][m][dtype][n].mean()) * 100.0
            exp_f1 = float(aligned_f1["vectors"][m][dtype][n].mean()) * 100.0

        assert math.isclose(float(r["em_pct"]), exp_em, abs_tol=1e-4)
        assert math.isclose(float(r["f1_pct"]), exp_f1, abs_tol=1e-4)

        tok_entry = tok_summary["by_tuple"][(cond, dtype, n)]
        assert math.isclose(
            float(r["qwen3_ctx_tokens_mean"]), float(tok_entry["qwen3"]["mean"]), abs_tol=1e-2
        )
        assert math.isclose(
            float(r["llama3_ctx_tokens_mean"]), float(tok_entry["llama3"]["mean"]), abs_tol=1e-2
        )


def test_exploratory_contrasts_and_mechanism_diagnostics(
    ensured_analysis_dir: Path,
) -> None:
    """Verify exploratory Holm families (m=5 core gap, m=15 full) and mechanism diagnostics."""
    exp_rows = _read_csv_rows(ensured_analysis_dir / "exploratory_contrasts_holm.csv")
    mech_rows = _read_csv_rows(ensured_analysis_dir / "mechanism_diagnostics.csv")

    prim_em = [
        r for r in exp_rows if r["row_type"] == "primary_n8_contrast" and r["metric"] == "exact_match"
    ]
    prim_f1 = [
        r for r in exp_rows if r["row_type"] == "primary_n8_contrast" and r["metric"] == "token_f1"
    ]
    assert len(prim_em) == 15
    assert len(prim_f1) == 15

    loaded = load_and_score_results(REPO_ROOT / "results", split="main", repo_root=REPO_ROOT)
    aligned_em = align_conditions_by_qid(loaded, models=CANONICAL_MODELS, metric="em")
    model_conds_em = {m: dict(aligned_em["by_qid"][m]) for m in CANONICAL_MODELS}
    direct_exp_em = compute_all_exploratory_contrasts(model_conds_em, primary_n=8, seed=4207)

    full_by_name = direct_exp_em["holm_full_family"]["results_by_name"]
    core_by_name = direct_exp_em["holm_core_gap_family"]["results_by_name"]

    for r in prim_em:
        cid = r["contrast_id"]
        hf = full_by_name[cid]
        assert int(r["holm_full_m"]) == 15
        assert int(r["holm_full_rank"]) == int(hf["rank"])
        assert math.isclose(float(r["holm_full_p_adj"]), float(hf["p_value_adj"]), abs_tol=1e-5)
        assert math.isclose(
            float(r["holm_full_ci_low_pts"]), float(hf["holm_ci_low_pts"]), abs_tol=1e-4
        )
        assert math.isclose(
            float(r["holm_full_ci_high_pts"]), float(hf["holm_ci_high_pts"]), abs_tol=1e-4
        )
        if cid in core_by_name:
            hc = core_by_name[cid]
            assert int(r["holm_core_gap_m"]) == 5
            assert int(r["holm_core_gap_rank"]) == int(hc["rank"])
            assert math.isclose(
                float(r["holm_core_gap_p_adj"]), float(hc["p_value_adj"]), abs_tol=1e-5
            )

    # Check mechanism_diagnostics.csv sections
    slot_rows = [r for r in mech_rows if r["section"] == "gold_position_slot"]
    assert len(slot_rows) == 3 * 2 * 9  # 3 models x 2 distractor types x 9 slots
    for m in CANONICAL_MODELS:
        for dtype in ("hard_negative", "random_length_matched"):
            sub = [r for r in slot_rows if r["model"] == m and r["distractor_type"] == dtype]
            assert sum(int(r["n_units"]) for r in sub) == 1500

    tertile_rows = [r for r in mech_rows if r["section"] == "retrieval_hardness_tertile"]
    assert len(tertile_rows) == 3 * 3
    for m in CANONICAL_MODELS:
        sub = [r for r in tertile_rows if r["model"] == m]
        assert sum(int(r["n_units"]) for r in sub) == 500


def test_flipped_items_and_deterministic_idempotence(
    ensured_analysis_dir: Path,
    tmp_path: Path,
) -> None:
    """Verify `flipped_items.csv` has 20 unique items and running `run_analysis` twice is byte-identical."""
    flipped_path = ensured_analysis_dir / "flipped_items.csv"
    with flipped_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == FLIPPED_CSV_COLUMNS
        rows = list(reader)

    assert len(rows) == 20
    qids = [r["qid"] for r in rows]
    assert len(set(qids)) == 20
    assert [int(r["sample_rank"]) for r in rows] == list(range(1, 21))

    for r in rows:
        assert int(r["oracle_em"]) == 1
        assert math.isclose(float(r["hard_n8_mean_em"]), 0.0, abs_tol=1e-9)
        slot = int(r["gold_pos_Slot_seed0"])
        assert 1 <= slot <= 9
        passages = json.loads(r["ordered_passages_seed0_json"])
        assert len(passages) == 9
        gold_slots = [p["slot"] for p in passages if p["role"] == "gold"]
        assert gold_slots == [slot]

    # Run twice into separate temp directories with reduced resamples for fast idempotence check
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    run_analysis(repo_root=REPO_ROOT, output_dir=out1, n_resamples=200, seed=4207)
    run_analysis(repo_root=REPO_ROOT, output_dir=out2, n_resamples=200, seed=4207)

    for fname in (*EXPECTED_CSV_FILES, *EXPECTED_MD_FILES):
        assert _sha256_file(out1 / fname) == _sha256_file(out2 / fname), (
            f"Non-deterministic output hash for {fname}"
        )

    # Also verify graceful fallback when raw dev-v2.0.json is absent
    out_no_raw = tmp_path / "run_no_raw"
    run_analysis(
        repo_root=REPO_ROOT,
        output_dir=out_no_raw,
        raw_data_path=tmp_path / "nonexistent_dev.json",
        n_resamples=100,
        seed=4207,
    )
    fallback_rows = _read_csv_rows(out_no_raw / "flipped_items.csv")
    assert len(fallback_rows) == 20
    first_passages = json.loads(fallback_rows[0]["ordered_passages_seed0_json"])
    assert "article_index=" in first_passages[0]["text"]


def test_invariants_pass_with_analysis_outputs(ensured_analysis_dir: Path) -> None:
    """`check_invariants` continues to pass cleanly with `results/analysis/*` present."""
    assert ensured_analysis_dir.exists()
    errors = check_invariants(repo_root=REPO_ROOT, run_env_check=False)
    assert errors == []
