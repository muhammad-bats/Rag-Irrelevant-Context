"""Unit and integration tests for Phase R1 ACL paper asset pipeline.

Verifies:
1. Deterministic byte-for-byte idempotence of `scripts/export_paper_assets.py`.
2. Exact numerical fidelity of `report/generated/macros.tex` and
   `report/generated/macros_manifest.json` against committed CSV/JSON sources,
   plus strict pure-letter macro syntax (`^[A-Za-z]+$`).
3. Presence and validity of `fig0_pipeline_architecture.pdf` + `fig1`--`fig4`
   (`%PDF-` headers) and all 6 generated `booktabs` LaTeX tables (including
   verbatim rows & special-character escaping in `tab5_failure_taxonomy.tex`).
4. Every failure mode of `scripts/audit_paper.py` on synthetic `tmp_path`
   fixtures (invalid macro syntax, undefined macro, hardcoded decimal/percent/
   p-value, missing bib key, dangling `\\ref`, unreferenced figure/table,
   strict-mode `TODO`, student ID leak, and institutional email leak), plus
   positive verification of structural constant whitelisting and real
   `report/` audit in `--allow-stubs` mode.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_paper import audit_paper, parse_bib_keys  # noqa: E402
from scripts.export_paper_assets import (  # noqa: E402
    ANALYSIS_FIGURE_PDFS,
    CURATED_FAILURE_SPECS,
    DOSE_WORDS,
    FLIP_TAX_BOUNDARY,
    FLIP_TAX_PARAPHRASE,
    FLIP_TAX_SUB,
    FLIP_TAX_VERBOSE,
    MODEL_TOKENS,
    classify_flipped_items_20,
    export_paper_assets,
    fmt_float,
    fmt_p,
    fmt_signed,
    format_p_display,
    format_p_expr,
    format_p_table_cell,
    latex_escape,
    verify_seed0_verbatim_in_context,
)
from scripts.make_pipeline_diagram import make_pipeline_diagram  # noqa: E402
from scripts.render_paper_figures import PAPER_FIGURE_PDFS, render_all as render_paper_figures  # noqa: E402

REPORT_DIR = REPO_ROOT / "report"
GENERATED_DIR = REPORT_DIR / "generated"
TABLES_DIR = GENERATED_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"

EXPECTED_TABLES = (
    "tab1_h1_primary.tex",
    "tab2_dose_response.tex",
    "tab3_exploratory_summary.tex",
    "tab3b_exploratory_full_appendix.tex",
    "tab4_mechanisms.tex",
    "tab5_failure_taxonomy.tex",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_macros_tex(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    pat = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$")
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pat.match(line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def _make_clean_synthetic_report(base_dir: Path) -> Path:
    """Create a minimal valid synthetic report tree that passes `--strict`."""
    rep = base_dir / "report"
    (rep / "generated" / "tables").mkdir(parents=True, exist_ok=True)
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    (rep / "sections").mkdir(parents=True, exist_ok=True)

    (rep / "generated" / "macros.tex").write_text(
        "\\newcommand{\\PrimaryEmHardDrop}{+7.80}\n"
        "\\newcommand{\\StudyMainN}{500}\n",
        encoding="utf-8",
    )
    (rep / "generated" / "macros_manifest.json").write_text(
        json.dumps(
            {
                "macro_count": 2,
                "macros": {
                    "PrimaryEmHardDrop": {"value": "+7.80", "numeric": 7.8},
                    "StudyMainN": {"value": "500", "numeric": 500},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (rep / "generated" / "tables" / "tab_demo.tex").write_text(
        "\\begin{table}[t]\\label{tab:demo}\\end{table}\n",
        encoding="utf-8",
    )
    (rep / "figures" / "fig_demo.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (rep / "custom.bib").write_text(
        "@inproceedings{demo2024,\n  title={Demo},\n  author={Doe, Jane},\n  year={2024}\n}\n",
        encoding="utf-8",
    )
    (rep / "main.tex").write_text(
        "\\documentclass[11pt]{article}\n"
        "\\input{generated/macros}\n"
        "\\begin{document}\n"
        "\\input{sections/01_intro}\n"
        "\\bibliography{custom}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (rep / "sections" / "01_intro.tex").write_text(
        "\\section{Introduction}\\label{sec:intro}\n"
        "On SQuAD 2.0 with Llama-3.1 and 4-bit decoding (max 32 new tokens), "
        "we evaluate \\StudyMainN{} questions~\\cite{demo2024}.\n"
        "The drop is \\PrimaryEmHardDrop{} points (Table~\\ref{tab:demo}; Section~\\ref{sec:intro}).\n"
        "\\input{generated/tables/tab_demo}\n"
        "\\includegraphics[width=0.95\\textwidth]{figures/fig_demo.pdf}\n",
        encoding="utf-8",
    )
    return rep


# ---------------------------------------------------------------------------
# 1. Deterministic Idempotence of export_paper_assets.py
# ---------------------------------------------------------------------------


def test_export_paper_assets_deterministic_idempotence(tmp_path: Path) -> None:
    """Running export_paper_assets twice yields byte-identical SHA-256 across all outputs."""
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    res1 = export_paper_assets(repo_root=REPO_ROOT, out_dir=out1, copy_figures=True)
    res2 = export_paper_assets(repo_root=REPO_ROOT, out_dir=out2, copy_figures=True)

    assert res1["macro_count"] == res2["macro_count"]
    assert res1["macro_count"] >= 250

    rel_files = [
        "generated/macros.tex",
        "generated/macros_manifest.json",
        *[f"generated/tables/{t}" for t in EXPECTED_TABLES],
        *[f"figures/{f}" for f in ANALYSIS_FIGURE_PDFS],
    ]
    for rel in rel_files:
        p1 = out1 / rel
        p2 = out2 / rel
        assert p1.exists() and p2.exists(), f"Missing exported file {rel}"
        assert _sha256(p1) == _sha256(p2), f"Non-deterministic output detected for {rel}"


# ---------------------------------------------------------------------------
# 2. Exact Fidelity of Exported Macros vs. Committed CSV / JSON Sources
# ---------------------------------------------------------------------------


def test_exported_macros_match_committed_sources() -> None:
    """All exported macros are pure-letter and match committed CSV/JSON values exactly."""
    macros_tex_path = GENERATED_DIR / "macros.tex"
    manifest_path = GENERATED_DIR / "macros_manifest.json"
    assert macros_tex_path.exists(), "Run scripts/export_paper_assets.py before tests"
    assert manifest_path.exists(), "Missing report/generated/macros_manifest.json"

    tex_macros = _parse_macros_tex(macros_tex_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_macros = manifest["macros"]

    assert set(tex_macros.keys()) == set(manifest_macros.keys())
    for name, val in tex_macros.items():
        assert re.fullmatch(r"[A-Za-z]+", name), f"Non-alpha macro name: {name}"
        assert manifest_macros[name]["value"] == val

    # Verify h1_primary_verdict.csv exact values
    with (REPO_ROOT / "results" / "analysis" / "h1_primary_verdict.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        h1_rows = {r["metric"]: r for r in csv.DictReader(f)}

    for metric_key, mtok in (("exact_match", "Em"), ("token_f1", "Fone")):
        r = h1_rows[metric_key]
        assert tex_macros[f"Primary{mtok}Oracle"] == fmt_float(float(r["oracle_pct"]), 2)
        assert tex_macros[f"Primary{mtok}HardEight"] == fmt_float(float(r["hard_n8_pct"]), 2)
        assert tex_macros[f"Primary{mtok}RandEight"] == fmt_float(float(r["random_n8_pct"]), 2)
        assert tex_macros[f"Primary{mtok}HardDrop"] == fmt_signed(float(r["hard_drop_pts"]), 2)
        assert tex_macros[f"Primary{mtok}RandDrop"] == fmt_signed(float(r["random_drop_pts"]), 2)
        assert tex_macros[f"Primary{mtok}Gap"] == fmt_signed(float(r["gap_pts"]), 2)
        assert tex_macros[f"Primary{mtok}HardDropP"] == fmt_p(float(r["hard_drop_p_value"]))
        assert tex_macros[f"Primary{mtok}RandDropP"] == fmt_p(float(r["random_drop_p_value"]))
        assert tex_macros[f"Primary{mtok}GapP"] == fmt_p(float(r["gap_p_value"]))

    # Verify every single row of dose_response_summary.csv
    with (REPO_ROOT / "results" / "analysis" / "dose_response_summary.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        for r in csv.DictReader(f):
            mtok = MODEL_TOKENS[r["model"]]
            cond = r["condition"]
            dtype = r["distractor_type"]
            n = int(r["n"])
            if cond == "closed_book":
                ctok = "Cb"
            elif cond == "oracle":
                ctok = "Oracle"
            elif dtype == "hard_negative":
                ctok = f"Hard{DOSE_WORDS[n]}"
            else:
                ctok = f"Rand{DOSE_WORDS[n]}"

            assert tex_macros[f"Dose{mtok}{ctok}Em"] == fmt_float(float(r["em_pct"]), 2)
            assert tex_macros[f"Dose{mtok}{ctok}Fone"] == fmt_float(float(r["f1_pct"]), 2)
            assert tex_macros[f"Dose{mtok}{ctok}ValidPct"] == fmt_float(
                float(r["strict_valid_pct"]), 2
            )
            assert tex_macros[f"Dose{mtok}{ctok}StructValidPct"] == fmt_float(
                float(r["struct_valid_pct"]), 2
            )
            assert tex_macros[f"Dose{mtok}{ctok}OverTenPct"] == fmt_float(
                float(r["over_10_words_only_pct"]), 2
            )
            if cond == "rag":
                assert tex_macros[f"Dose{mtok}{ctok}DropEm"] == fmt_signed(
                    float(r["drop_vs_oracle_em_pts"]), 2
                )
                if dtype == "hard_negative":
                    assert tex_macros[f"Dose{mtok}Gap{DOSE_WORDS[n]}Em"] == fmt_signed(
                        float(r["gap_em_pts"]), 2
                    )

    # Verify exploratory_contrasts_holm.csv key contrasts
    with (REPO_ROOT / "results" / "analysis" / "exploratory_contrasts_holm.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        exp_primary = {
            (r["metric"], r["contrast_id"]): r
            for r in csv.DictReader(f)
            if r["row_type"] == "primary_n8_contrast"
        }

    for metric_key, mtok in (("exact_match", "Em"), ("token_f1", "Fone")):
        for cid, ctok in (
            ("scale_gap", "ScaleGap"),
            ("scale_hard_drop", "ScaleHardDrop"),
            ("scale_random_drop", "ScaleRandDrop"),
            ("family_gap", "FamilyGap"),
            ("family_hard_drop", "FamilyHardDrop"),
            ("family_random_drop", "FamilyRandDrop"),
        ):
            r = exp_primary[(metric_key, cid)]
            assert tex_macros[f"Exp{mtok}{ctok}Est"] == fmt_signed(float(r["estimate_pts"]), 2)
            assert tex_macros[f"Exp{mtok}{ctok}RawP"] == fmt_p(float(r["p_value"]))
            assert tex_macros[f"Exp{mtok}{ctok}FullHolmP"] == fmt_p(float(r["holm_full_p_adj"]))
            if r["holm_core_gap_p_adj"]:
                assert tex_macros[f"Exp{mtok}{ctok}CoreHolmP"] == fmt_p(
                    float(r["holm_core_gap_p_adj"])
                )

    # Verify mechanism_diagnostics.csv paired valid subset & gold-position bins
    with (REPO_ROOT / "results" / "analysis" / "mechanism_diagnostics.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        mech_rows = list(csv.DictReader(f))
    valid_rows = {
        r["model"]: r
        for r in mech_rows
        if r["section"] == "format_length_sensitivity"
        and r["subgroup"] == "paired_strictly_valid_questions_all_seeds"
    }
    for model_name, mtok in MODEL_TOKENS.items():
        r = valid_rows[model_name]
        assert tex_macros[f"MechValid{mtok}N"] == str(int(r["n_units"]))
        assert tex_macros[f"MechValid{mtok}HardDropEm"] == fmt_signed(
            float(r["hard_drop_em_pts"]), 2
        )
        assert tex_macros[f"MechValid{mtok}GapEm"] == fmt_signed(float(r["gap_em_pts"]), 2)

    # Verify freeze, audit, pilot, runtime, and flip pool exact disk values
    frozen = json.loads((REPO_ROOT / "data" / "frozen" / "manifest.json").read_text(encoding="utf-8"))
    assert tex_macros["StudyMainN"] == str(frozen["counts"]["final_n"])
    assert tex_macros["FreezeReplacedN"] == str(frozen["counts"]["replaced"])
    assert tex_macros["FreezeSameArticleReplN"] == str(frozen["counts"]["same_article_replacements"])
    assert tex_macros["FreezeCrossArticleReplN"] == str(
        frozen["counts"]["cross_article_replacements"]
    )
    assert tex_macros["StudyPilotGenerations"] == "594"
    assert tex_macros["StudyMainGenerations"] == "39,000"
    assert tex_macros["StudyMainWallHours"] == "22.02"
    assert tex_macros["AuditSampleN"] == "100"
    assert tex_macros["AuditKappa"] == "1.0000"
    assert tex_macros["LenMatchPreFreezeFivePctRate"] == "99.47"
    assert tex_macros["FlipOracleCorrectN"] == "355"
    assert tex_macros["FlipAnySeedN"] == "93"
    assert tex_macros["FlipStrictThreeSeedN"] == "32"
    assert tex_macros["FlipSampledN"] == "20"


# ---------------------------------------------------------------------------
# 3. Vector PDF Figures & Generated LaTeX Tables
# ---------------------------------------------------------------------------


def test_figures_and_tables_exist_and_are_valid(tmp_path: Path) -> None:
    """Verify fig0--fig4 have valid %PDF- headers and all 6 generated tables are well-formed."""
    all_pdfs = ("fig0_pipeline_architecture.pdf", *ANALYSIS_FIGURE_PDFS)
    for pdf_name in all_pdfs:
        pdf_path = FIGURES_DIR / pdf_name
        assert pdf_path.exists(), f"Missing figure PDF: {pdf_path}"
        raw = pdf_path.read_bytes()
        assert len(raw) > 1024, f"Unexpectedly small PDF ({len(raw)} bytes): {pdf_path}"
        assert raw.startswith(b"%PDF-"), f"Invalid PDF magic header in {pdf_path}"

    # Verify make_pipeline_diagram also generates cleanly into isolated paths
    test_pdf, test_png = make_pipeline_diagram(
        repo_root=REPO_ROOT,
        pdf_out=tmp_path / "fig0.pdf",
        preview_png_out=tmp_path / "fig0.png",
    )
    assert test_pdf.read_bytes().startswith(b"%PDF-")
    assert test_png.read_bytes().startswith(b"\x89PNG")

    # Verify all 6 generated booktabs tables
    for tname in EXPECTED_TABLES:
        tpath = TABLES_DIR / tname
        assert tpath.exists(), f"Missing generated table: {tpath}"
        text = tpath.read_text(encoding="utf-8")
        assert "\\toprule" in text and "\\bottomrule" in text
        assert "\\label{tab:" in text
        assert "\\begin{table" in text and "\\end{table" in text

    # Verify Table 5 contains verbatim rows from flipped_items.csv with proper LaTeX escaping
    tab5 = (TABLES_DIR / "tab5_failure_taxonomy.tex").read_text(encoding="utf-8")
    with (REPO_ROOT / "results" / "analysis" / "flipped_items.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        by_rank = {int(r["sample_rank"]): r for r in csv.DictReader(f)}
    for rank, expected_qid, fail_class in CURATED_FAILURE_SPECS:
        row = by_rank[rank]
        assert row["qid"] == expected_qid
        assert verify_seed0_verbatim_in_context(row), (
            f"Table 5 rank={rank} ({expected_qid}) seed-0 output is not a verbatim substring of context"
        )
        assert latex_escape(row["oracle_answer"]) in tab5
        assert latex_escape(row["hard_n8_seed0_answer"]) in tab5
        expected_class_tex = latex_escape(fail_class).replace("(>10w)", "($>10$w)")
        assert expected_class_tex in tab5
    # Verify degree symbol escaping on Rank 19 (`At 20 °C`)
    assert "At 20 $^\\circ$C" in tab5
    assert "\u00b0" not in tab5
    # Verify Phase R5A Table 5 polish (multirow grouping, no raw repo path or \texttt{Qwen3-8B})
    assert "\\multirow{2}" in tab5
    assert "results/analysis/flipped" not in tab5
    assert "\\texttt{Qwen3-8B}" not in tab5
    assert "volume-triggered verbosity" in tab5


# ---------------------------------------------------------------------------
# 4. Automated Paper QA Auditor (`scripts/audit_paper.py`)
# ---------------------------------------------------------------------------


def test_audit_paper_passes_on_clean_synthetic_report(tmp_path: Path) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    res = audit_paper(rep, strict=True, run_invariants=False)
    assert res["ok"], f"Expected clean synthetic report to pass strict audit, got: {res['errors']}"


def test_audit_paper_catches_invalid_macro_name(tmp_path: Path) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    with (rep / "generated" / "macros.tex").open("a", encoding="utf-8") as f:
        f.write("\\newcommand{\\BadMacro8}{12.34}\n")
    res = audit_paper(rep, strict=False, run_invariants=False)
    assert not res["ok"]
    assert any("[MACROS]" in e and "BadMacro8" in e for e in res["errors"])


def test_audit_paper_catches_undefined_macro(tmp_path: Path) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    with (rep / "sections" / "01_intro.tex").open("a", encoding="utf-8") as f:
        f.write("Our score is \\NonExistentMacro{} points.\n")
    res = audit_paper(rep, strict=False, run_invariants=False)
    assert not res["ok"]
    assert any("[MACROS]" in e and "NonExistentMacro" in e for e in res["errors"])


@pytest.mark.parametrize(
    "bad_line",
    [
        "Accuracy dropped by 7.80 points under hard negatives.\n",
        "Strict validity reached 83\\% at full dose.\n",
        "The difference was significant (p = 0.0002).\n",
        "We collected 39,000 main-grid generations.\n",
    ],
)
def test_audit_paper_catches_hardcoded_numbers(tmp_path: Path, bad_line: str) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    with (rep / "sections" / "01_intro.tex").open("a", encoding="utf-8") as f:
        f.write(bad_line)
    res = audit_paper(rep, strict=False, run_invariants=False)
    assert not res["ok"]
    assert any("[NUMBERS]" in e for e in res["errors"])


def test_audit_paper_catches_missing_bib_key(tmp_path: Path) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    with (rep / "sections" / "01_intro.tex").open("a", encoding="utf-8") as f:
        f.write("See \\citet{invented2099ghost} for details.\n")
    res = audit_paper(rep, strict=False, run_invariants=False)
    assert not res["ok"]
    assert any("[CITATIONS]" in e and "invented2099ghost" in e for e in res["errors"])


def test_audit_paper_catches_dangling_ref(tmp_path: Path) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    with (rep / "sections" / "01_intro.tex").open("a", encoding="utf-8") as f:
        f.write("As shown in Figure~\\ref{fig:does_not_exist}.\n")
    res = audit_paper(rep, strict=False, run_invariants=False)
    assert not res["ok"]
    assert any("[REFS]" in e and "fig:does_not_exist" in e for e in res["errors"])


def test_audit_paper_strict_catches_unreferenced_assets_and_todo(tmp_path: Path) -> None:
    rep = _make_clean_synthetic_report(tmp_path)
    (rep / "figures" / "fig_unused.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (rep / "generated" / "tables" / "tab_unused.tex").write_text("\\begin{table}\\end{table}\n", encoding="utf-8")
    with (rep / "sections" / "01_intro.tex").open("a", encoding="utf-8") as f:
        f.write("% TODO: finish paragraph\n")

    strict_res = audit_paper(rep, strict=True, run_invariants=False)
    assert not strict_res["ok"]
    assert any("[ASSETS]" in e and "fig_unused.pdf" in e for e in strict_res["errors"])
    assert any("[ASSETS]" in e and "tab_unused.tex" in e for e in strict_res["errors"])
    assert any("[CLEANLINESS]" in e and "TODO" in e for e in strict_res["errors"])

    stub_res = audit_paper(rep, strict=False, run_invariants=False)
    assert stub_res["ok"], f"Expected --allow-stubs to permit TODO and unused assets: {stub_res['errors']}"


def test_audit_paper_always_catches_privacy_leaks(tmp_path: Path) -> None:
    """Student IDs and institutional PolyU emails fail BOTH --strict and --allow-stubs."""
    # Construct synthetic test tokens dynamically so privacy scanners never self-match this file.
    fake_sid = "21098765" + "D"
    fake_email = "testuser" + "@connect." + "polyu.hk"

    rep1 = _make_clean_synthetic_report(tmp_path / "case_sid")
    with (rep1 / "sections" / "01_intro.tex").open("a", encoding="utf-8") as f:
        f.write(f"% Author ID {fake_sid}\n")
    res1 = audit_paper(rep1, strict=False, run_invariants=False)
    assert not res1["ok"]
    assert any("[PRIVACY]" in e and "Student ID" in e for e in res1["errors"])

    rep2 = _make_clean_synthetic_report(tmp_path / "case_email")
    with (rep2 / "main.tex").open("a", encoding="utf-8") as f:
        f.write(f"% Contact {fake_email}\n")
    res2 = audit_paper(rep2, strict=False, run_invariants=False)
    assert not res2["ok"]
    assert any("[PRIVACY]" in e and "PolyU email" in e for e in res2["errors"])


def test_audit_paper_passes_on_real_report_allow_stubs() -> None:
    """Real report/ skeleton passes audit_paper with --allow-stubs (including invariants)."""
    res = audit_paper(REPORT_DIR, repo_root=REPO_ROOT, strict=False, run_invariants=True)
    assert res["ok"], f"Real report/ failed --allow-stubs audit: {res['errors']}"
    assert res["macro_count"] >= 250
    assert res["section_count"] == 10

    # Phase R3 complete v1 draft: the real report/ must now pass the strict publication gate
    # (stub/asset rejection logic remains covered by the synthetic strict-mode test above).
    strict_res = audit_paper(REPORT_DIR, repo_root=REPO_ROOT, strict=True, run_invariants=False)
    assert strict_res["ok"], f"Real report/ failed --strict audit: {strict_res['errors']}"


# ---------------------------------------------------------------------------
# 5. Phase R2: ACL p-Value Polish, Verified Bibliography, Outline & Overleaf Sync
# ---------------------------------------------------------------------------


def test_format_p_display_and_companion_pexpr_macros() -> None:
    """Verify format_p_display/expr/table_cell helpers and 1-to-1 *PExpr macro coverage."""
    assert format_p_display(0.0) == "<0.0001"
    assert format_p_display(0.00005) == "<0.0001"
    assert format_p_display(0.0001) == "=0.0001"
    assert format_p_display(0.0002) == "=0.0002"
    assert format_p_display(1.0) == "=1.0000"

    assert format_p_expr(0.0) == "$p < 0.0001$"
    assert format_p_expr(0.0002) == "$p = 0.0002$"
    assert format_p_expr(0.0, symbol=r"p_{\text{adj}}") == r"$p_{\text{adj}} < 0.0001$"
    assert format_p_expr(0.04, symbol=r"p_{\text{adj}}") == r"$p_{\text{adj}} = 0.0400$"

    assert format_p_table_cell(0.0) == "$<0.0001$"
    assert format_p_table_cell(0.0, bold=True) == r"\textbf{\boldmath$<0.0001$}"
    assert format_p_table_cell(0.04, bold=True) == r"\textbf{0.0400}"

    tex_macros = _parse_macros_tex(GENERATED_DIR / "macros.tex")
    manifest = json.loads((GENERATED_DIR / "macros_manifest.json").read_text(encoding="utf-8"))
    manifest_macros = manifest["macros"]

    # Spot-check headline ACL display macros
    assert tex_macros["PrimaryEmHardDropP"] == "0.0000"
    assert tex_macros["PrimaryEmHardDropPExpr"] == "$p < 0.0001$"
    assert tex_macros["PrimaryEmGapP"] == "0.0002"
    assert tex_macros["PrimaryEmGapPExpr"] == "$p = 0.0002$"
    assert tex_macros["PrimaryFoneHardDropPExpr"] == "$p < 0.0001$"
    assert tex_macros["PrimaryFoneGapPExpr"] == "$p = 0.0004$"
    assert tex_macros["ExpEmScaleGapCoreHolmPExpr"] == r"$p_{\text{adj}} = 0.0400$"
    assert tex_macros["ExpEmFamilyHardDropFullHolmPExpr"] == r"$p_{\text{adj}} < 0.0001$"

    # Assert every single *P macro has a matching *PExpr companion with zero literal "= 0.0000"
    p_macros = [k for k in tex_macros if k.endswith("P")]
    assert len(p_macros) >= 180
    for pname in p_macros:
        expr_name = f"{pname}Expr"
        assert expr_name in tex_macros, f"Missing companion display macro {expr_name} for {pname}"
        raw_num = float(manifest_macros[pname]["numeric"])
        is_adj = "HolmP" in pname
        expected = format_p_expr(raw_num, symbol=r"p_{\text{adj}}" if is_adj else "p")
        assert tex_macros[expr_name] == expected
        assert "0.0000" not in tex_macros[expr_name]


def test_no_zero_pvalues_in_generated_tables() -> None:
    """Assert 'p=0.0000' and '0.0000' never appear as p-values in any generated LaTeX table."""
    for tname in EXPECTED_TABLES:
        tpath = TABLES_DIR / tname
        text = tpath.read_text(encoding="utf-8")
        assert "p=0.0000" not in text, f"Found literal 'p=0.0000' in {tname}"
        assert "p = 0.0000" not in text, f"Found literal 'p = 0.0000' in {tname}"
        assert "0.0000" not in text, f"Found literal '0.0000' in {tname}"

    tab1 = (TABLES_DIR / "tab1_h1_primary.tex").read_text(encoding="utf-8")
    assert "$p < 0.0001$" in tab1
    assert "$p = 0.0002$" in tab1

    tab3 = (TABLES_DIR / "tab3_exploratory_summary.tex").read_text(encoding="utf-8")
    assert "$<0.0001$" in tab3

    tab3b = (TABLES_DIR / "tab3b_exploratory_full_appendix.tex").read_text(encoding="utf-8")
    assert "$<0.0001$" in tab3b


def test_verified_custom_bib_and_locked_outline() -> None:
    """Verify report/custom.bib has exactly 19 verified keys and OUTLINE.md maps all assets & citations."""
    expected_bib_keys = {
        "lewis2020rag",
        "shi2023irrelevant",
        "yoran2024making",
        "cuconasu2024power",
        "jia2017adversarial",
        "liu2024lost",
        "levy2024same",
        "longpre2021entity",
        "mallen2023trust",
        "xie2024adaptive",
        "rajpurkar2018know",
        "yang2025qwen3",
        "grattafiori2024llama3",
        "reimers2019sentence",
        "johnson2021billion",
        "holm1979simple",
        "efron1993bootstrap",
        "dror2018hitchhiker",
        "yang2018hotpotqa",
    }
    bib_keys = parse_bib_keys(REPORT_DIR / "custom.bib")
    assert len(bib_keys) == 19
    assert bib_keys == expected_bib_keys

    outline_path = REPORT_DIR / "OUTLINE.md"
    assert outline_path.exists(), "Missing report/OUTLINE.md"
    outline_text = outline_path.read_text(encoding="utf-8")

    for key in expected_bib_keys:
        assert key in outline_text, f"BibTeX key {key!r} missing from report/OUTLINE.md"
    for pdf_name in ("fig0_pipeline_architecture.pdf", *ANALYSIS_FIGURE_PDFS):
        assert pdf_name in outline_text, f"Figure {pdf_name!r} missing from report/OUTLINE.md"
    for tname in EXPECTED_TABLES:
        assert tname in outline_text, f"Table {tname!r} missing from report/OUTLINE.md"
    assert "70%" in outline_text and "30%" in outline_text


def test_sync_overleaf_script_behavior(tmp_path: Path) -> None:
    """Verify scripts/sync_overleaf.sh is executable, guards missing dir, and syncs cleanly offline."""
    script_path = REPO_ROOT / "scripts" / "sync_overleaf.sh"
    assert script_path.exists(), "Missing scripts/sync_overleaf.sh"
    assert os.access(script_path, os.X_OK), "scripts/sync_overleaf.sh must be executable"

    # 1. Missing OVERLEAF_DIR exits non-zero with clear setup instructions
    missing_dir = tmp_path / "does-not-exist"
    env = dict(os.environ)
    env["OVERLEAF_DIR"] = str(missing_dir)
    env["HF_HUB_OFFLINE"] = "1"
    proc_missing = subprocess.run(
        [str(script_path)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode != 0
    assert "git clone" in proc_missing.stderr

    # 2. Offline local bare remote + mirror clone end-to-end sync verification
    bare_remote = tmp_path / "overleaf-remote.git"
    mirror_dir = tmp_path / "rag-study-overleaf"
    subprocess.run(["git", "init", "--bare", str(bare_remote)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(bare_remote), str(mirror_dir)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(mirror_dir), "config", "user.name", "Test Sync"], check=True)
    subprocess.run(["git", "-C", str(mirror_dir), "config", "user.email", "test@example.com"], check=True)
    (mirror_dir / "README_INIT.txt").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(mirror_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(mirror_dir), "commit", "-m", "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(mirror_dir), "push", "-u", "origin", "HEAD"], check=True, capture_output=True)

    env["OVERLEAF_DIR"] = str(mirror_dir)
    proc_sync = subprocess.run(
        [str(script_path), "test: sync ACL report"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sync.returncode == 0, f"sync_overleaf.sh failed:\nSTDOUT:\n{proc_sync.stdout}\nSTDERR:\n{proc_sync.stderr}"
    assert (mirror_dir / "main.tex").exists()
    assert (mirror_dir / "custom.bib").exists()
    assert (mirror_dir / "generated" / "macros.tex").exists()
    assert (mirror_dir / "generated" / "tables" / "tab1_h1_primary.tex").exists()
    assert (mirror_dir / "figures" / "fig0_pipeline_architecture.pdf").exists()
    # Excluded internal planning/manifest files must NOT be synced to Overleaf
    assert not (mirror_dir / "REPORT_RULES.md").exists()
    assert not (mirror_dir / "OUTLINE.md").exists()
    assert not (mirror_dir / "generated" / "macros_manifest.json").exists()
    assert not (mirror_dir / "README_INIT.txt").exists()

    # Verify commit message landed on remote
    log_out = subprocess.run(
        ["git", "-C", str(bare_remote), "log", "-n", "1", "--pretty=%s"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert log_out == "test: sync ACL report"


# ---------------------------------------------------------------------------
# 6. Phase R5A: Polished Paper Figures, New Macros, Table Polish, & Flip Taxonomy
# ---------------------------------------------------------------------------


def test_render_paper_figures_deterministic_and_not_overwritten_by_analysis_pdfs(
    tmp_path: Path,
) -> None:
    """render_paper_figures.py produces deterministic valid PDFs distinct from raw results/analysis/*.pdf."""
    out1 = tmp_path / "figs1"
    out2 = tmp_path / "figs2"
    png1 = tmp_path / "pngs1"

    r1 = render_paper_figures(repo_root=REPO_ROOT, pdf_out_dir=out1, preview_png_dir=png1)
    r2 = render_paper_figures(repo_root=REPO_ROOT, pdf_out_dir=out2, preview_png_dir=None)

    assert tuple(sorted(r1.keys())) == tuple(sorted(PAPER_FIGURE_PDFS))
    for pdf_name in PAPER_FIGURE_PDFS:
        p1 = out1 / pdf_name
        p2 = out2 / pdf_name
        rep_pdf = FIGURES_DIR / pdf_name
        raw_p9_pdf = REPO_ROOT / "results" / "analysis" / pdf_name
        png_path = png1 / pdf_name.replace(".pdf", ".png")

        assert p1.exists() and p2.exists() and rep_pdf.exists()
        assert png_path.exists() and png_path.read_bytes().startswith(b"\x89PNG")
        assert p1.read_bytes().startswith(b"%PDF-")
        # Byte-for-byte deterministic PDF rendering
        assert _sha256(p1) == _sha256(p2), f"Non-deterministic PDF rendering for {pdf_name}"
        # Committed report/figures/*.pdf matches render_paper_figures.py (not stale results/analysis/*.pdf)
        assert _sha256(rep_pdf) == _sha256(p1), (
            f"report/figures/{pdf_name} out of sync with render_paper_figures.py"
        )
        assert _sha256(rep_pdf) != _sha256(raw_p9_pdf), (
            f"report/figures/{pdf_name} was overwritten with raw results/analysis copy"
        )

    # Verify export_paper_assets also preserves rendered figures (never copies raw results/analysis/*.pdf)
    exp_out = tmp_path / "export_check"
    export_paper_assets(repo_root=REPO_ROOT, out_dir=exp_out, copy_figures=True)
    for pdf_name in PAPER_FIGURE_PDFS:
        assert _sha256(exp_out / "figures" / pdf_name) == _sha256(out1 / pdf_name)


def test_fig0_diagram_removes_internal_codes() -> None:
    """Pipeline diagram script uses plain descriptions without internal A3/D12 codes."""
    src_text = (REPO_ROOT / "scripts" / "make_pipeline_diagram.py").read_text(encoding="utf-8")
    assert "A3 Token-Sequence" not in src_text
    assert "D12 2-Pass" not in src_text
    assert "Token-Sequence Leak Filter" in src_text
    assert "2-Pass Input Freeze" in src_text
    assert "Shared gold fraction" in src_text


def test_r5a_table_polish_invariants() -> None:
    """Verify all Phase R5A formatting, terminology, precision, and rounding polish across tab1--tab5 & tab3b."""
    tab1 = (TABLES_DIR / "tab1_h1_primary.tex").read_text(encoding="utf-8")
    assert "\\texttt{Qwen3-8B}" not in tab1
    assert "on Qwen3-8B at" in tab1

    tab2 = (TABLES_DIR / "tab2_dose_response.tex").read_text(encoding="utf-8")
    assert "\\renewcommand{\\arraystretch}{0.93}" in tab2
    assert "Bold highlights the primary $n{=}8$ dose" in tab2
    assert "Llama-3.1-8B abbreviates Llama-3.1-8B-Instruct" in tab2

    tab3 = (TABLES_DIR / "tab3_exploratory_summary.tex").read_text(encoding="utf-8")
    assert "\\textbf{Direction}" not in tab3
    assert "Scale: Qwen3-4B $-$ Qwen3-8B" in tab3
    assert "Family: Qwen3-8B $-$ Llama-3.1-8B-Instruct" in tab3
    assert "[-1.92, +2.47]" in tab3
    assert "-1.93" not in tab3

    tab3b = (TABLES_DIR / "tab3b_exploratory_full_appendix.tex").read_text(encoding="utf-8")
    assert "Simult." not in tab3b
    assert "simultaneous" not in tab3b.lower()
    assert "\\textbf{Holm Step-Level CI}" in tab3b
    assert "1 - \\alpha/(m - k + 1)" in tab3b
    assert "closed_book_wrong" not in tab3b
    assert "scale_gap" not in tab3b
    assert "stratified_hard_drop" not in tab3b
    assert "Scale: Gap" in tab3b
    assert "CB Strat. (Qwen3-8B): Hard Drop" in tab3b
    assert "[-1.92, +2.47]" in tab3b
    assert "-1.93" not in tab3b

    tab4 = (TABLES_DIR / "tab4_mechanisms.tex").read_text(encoding="utf-8")
    assert "77.08\\%" in tab4
    assert "76.47\\%" in tab4
    assert "86.39\\%" in tab4
    assert "+2.94 [-0.37, +6.34]" in tab4
    assert "+6.16 [+2.44, +9.78]" in tab4
    assert "+10.08 [+6.53, +13.73]" in tab4
    assert "+9.08 [+5.87, +12.51]" in tab4


def test_r5a_new_macros_and_flip_taxonomy_exact_ground_truth() -> None:
    """Verify all newly exported Phase R5A macros match ground-truth frozen/pilot/analysis files exactly."""
    tex_macros = _parse_macros_tex(GENERATED_DIR / "macros.tex")

    # 1. Weak/strong pool threshold, means, and model drops from mechanism_diagnostics.csv
    assert tex_macros["MechThreshCutoff"] == "0.30"
    assert tex_macros["MechThreshWeakCosMean"] == "0.2619"
    assert tex_macros["MechThreshStrongCosMean"] == "0.4105"

    with (REPO_ROOT / "results" / "analysis" / "mechanism_diagnostics.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        thresh_rows = {
            (r["model"], r["subgroup"]): r
            for r in csv.DictReader(f)
            if r["section"] == "retrieval_hardness_threshold"
        }
    for model_name, mtok in MODEL_TOKENS.items():
        for subgroup, ltok in (
            ("Threshold < 0.30 (Weak Hard Pool)", "Weak"),
            ("Threshold >= 0.30 (Strong Hard Pool)", "Strong"),
        ):
            r = thresh_rows[(model_name, subgroup)]
            assert tex_macros[f"MechThresh{mtok}{ltok}HardDropEm"] == fmt_signed(
                float(r["hard_drop_em_pts"]), 2
            )
            assert tex_macros[f"MechThresh{mtok}{ltok}RandDropEm"] == fmt_signed(
                float(r["random_drop_em_pts"]), 2
            )
            assert tex_macros[f"MechThresh{mtok}{ltok}GapEm"] == fmt_signed(
                float(r["gap_em_pts"]), 2
            )

    # 2. Independent recomputation of same-article vs cross-article hard-negative distractor shares
    main_rows = json.loads((REPO_ROOT / "data" / "frozen" / "main.json").read_text(encoding="utf-8"))
    art_by_qid = {r["question_id"]: int(r["article_index"]) for r in main_rows}
    seed_recs = {}
    for s in (0, 1, 2):
        with (REPO_ROOT / "data" / "frozen" / f"main_seed{s}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                seed_recs[(rec["question_id"], s)] = rec

    q_means = {
        q: sum(float(x) for s in (0, 1, 2) for x in seed_recs[(q, s)]["hard_candidate_scores"][:8]) / 24.0
        for q in art_by_qid
    }
    for ptok, qids in (
        ("Overall", list(art_by_qid)),
        ("Strong", [q for q in art_by_qid if q_means[q] >= 0.30]),
        ("Weak", [q for q in art_by_qid if q_means[q] < 0.30]),
    ):
        same = sum(
            1
            for q in qids
            for s in (0, 1, 2)
            for pid in seed_recs[(q, s)]["hard_paragraph_ids"][:8]
            if int(pid[0]) == art_by_qid[q]
        )
        tot = len(qids) * 24
        cross = tot - same
        assert tex_macros[f"HardPool{ptok}SameArtPct"] == fmt_float(100.0 * same / tot, 2)
        assert tex_macros[f"HardPool{ptok}CrossArtPct"] == fmt_float(100.0 * cross / tot, 2)
        assert tex_macros[f"HardPool{ptok}SameArtCount"] == f"{same:,}"
        assert tex_macros[f"HardPool{ptok}CrossArtCount"] == f"{cross:,}"

    # 3. Pilot & Freeze macros
    assert tex_macros["PilotQwenFourValidPooledPct"] == "78.28"
    assert tex_macros["PilotQwenFourValidRagPct"] == "81.08"
    assert tex_macros["PilotQwenFourInvalidN"] == "43"
    assert tex_macros["PilotQwenFourInvalidOverTenN"] == "41"
    assert tex_macros["PilotValidGatePct"] == "85.0"
    assert tex_macros["PilotQwenEightGapPowerMain"] == "0.365"
    assert tex_macros["StudyPowerTarget"] == "0.80"
    assert tex_macros["StudyPowerExtendN"] == "800"
    assert tex_macros["PilotDroppedRowsN"] == "6"
    assert tex_macros["FreezeSocalPreN"] == "15"
    assert tex_macros["FreezeSocalPostN"] == "6"

    # 4. Valid-subset CIs & rounding consistency
    assert tex_macros["MechValidQwenEightHardDropEmCi"] == "[-0.37, +6.34]"
    assert tex_macros["MechValidQwenFourHardDropEmCi"] == "[+2.44, +9.78]"
    assert tex_macros["MechValidLlamaEightHardDropEmCi"] == "[+6.53, +13.73]"
    assert tex_macros["MechValidLlamaEightRandDropEmCi"] == "[+5.87, +12.51]"
    assert tex_macros["LenMatchLlamaHardMeanTokEight"] == "1,511.5"
    assert tex_macros["ExpFoneFamilyGapCi"] == "[-1.92, +2.47]"

    # 5. 20-Item Qualitative Flip Taxonomy Counts (Option A)
    with (REPO_ROOT / "results" / "analysis" / "flipped_items.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        flip_rows = list(csv.DictReader(f))
    assignments, counts = classify_flipped_items_20(flip_rows)
    assert len(assignments) == 20
    assert sum(counts.values()) == 20
    assert counts[FLIP_TAX_SUB] == 5
    assert counts[FLIP_TAX_VERBOSE] == 5
    assert counts[FLIP_TAX_BOUNDARY] == 7
    assert counts[FLIP_TAX_PARAPHRASE] == 3

    by_cat = {
        cat: sorted(a["sample_rank"] for a in assignments if a["primary_category"] == cat)
        for cat in (FLIP_TAX_SUB, FLIP_TAX_VERBOSE, FLIP_TAX_BOUNDARY, FLIP_TAX_PARAPHRASE)
    }
    assert by_cat[FLIP_TAX_SUB] == [7, 10, 12, 17, 19]
    assert by_cat[FLIP_TAX_VERBOSE] == [2, 3, 5, 11, 15]
    assert by_cat[FLIP_TAX_BOUNDARY] == [1, 4, 6, 9, 13, 14, 18]
    assert by_cat[FLIP_TAX_PARAPHRASE] == [8, 16, 20]

    n_sub = int(tex_macros["FlipTaxSubN"])
    n_verb = int(tex_macros["FlipTaxVerboseN"])
    n_bnd = int(tex_macros["FlipTaxBoundaryN"])
    n_para = int(tex_macros["FlipTaxParaphraseN"])
    assert (n_sub, n_verb, n_bnd, n_para) == (5, 5, 7, 3)
    assert n_sub + n_verb + n_bnd + n_para == 20
