#!/usr/bin/env python3
"""Deterministic data-to-LaTeX asset exporter for the ACL ARR paper (Phase R1).

Reads strictly read-only from committed artifacts under `results/`, `data/`,
and `configs/`, and deterministically writes:
  1. `report/generated/macros.tex` (pure ASCII letter-only macro names)
  2. `report/generated/macros_manifest.json` (macro -> rendered value, numeric value, provenance)
  3. Six publication-ready `booktabs` LaTeX tables under `report/generated/tables/`:
     - `tab1_h1_primary.tex`
     - `tab2_dose_response.tex`
     - `tab3_exploratory_summary.tex`
     - `tab3b_exploratory_full_appendix.tex`
     - `tab4_mechanisms.tex`
     - `tab5_failure_taxonomy.tex`
  4. Copies the 5 vector PDF figures (`fig1`, `fig1b`, `fig2`, `fig3`, `fig4`)
     from `results/analysis/` into `report/figures/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from decimal import Decimal, ROUND_HALF_EVEN
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.omp_guard  # noqa: F401, E402
import yaml  # noqa: E402

from scripts.audit_agreement import evaluate_audit_agreement  # noqa: E402
from scripts.evaluate_pilot import (  # noqa: E402
    VALID_RATE_MIN_PCT,
    summarize_invalid_rows,
)
from scripts.render_paper_figures import render_all as render_paper_figures  # noqa: E402
from src.harness import compute_study_hashes, load_extraction_config  # noqa: E402
from src.metrics import exact_match, get_tokens, normalize_answer, token_f1  # noqa: E402

MODEL_TOKENS: dict[str, str] = {
    "Qwen3-8B": "QwenEight",
    "Qwen3-4B": "QwenFour",
    "Llama-3.1-8B-Instruct": "LlamaEight",
}

MODEL_DISPLAY: dict[str, str] = {
    "Qwen3-8B": "Qwen3-8B",
    "Qwen3-4B": "Qwen3-4B",
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
}

CANONICAL_MODELS: tuple[str, ...] = ("Qwen3-8B", "Qwen3-4B", "Llama-3.1-8B-Instruct")

DOSE_WORDS: dict[int, str] = {
    0: "Zero",
    1: "One",
    2: "Two",
    4: "Four",
    8: "Eight",
}

ANALYSIS_FIGURE_PDFS: tuple[str, ...] = (
    "fig1_dose_response.pdf",
    "fig1b_dose_response_f1.pdf",
    "fig2_primary_h1_qwen3_8b.pdf",
    "fig3_scale_and_family_contrasts.pdf",
    "fig4_closed_book_stratification.pdf",
)

# Curated verbatim qualitative failure rows (sample_rank, expected_qid, compact_class_label)
CURATED_FAILURE_SPECS: tuple[tuple[int, str, str], ...] = (
    (10, "571ccc00dd7acb1400e4c15d", "Sibling-Entity / Attribute Subst."),
    (19, "571c96095efbb31900334dbf", "Sibling-Entity / Attribute Subst."),
    (5, "572ff932a23a5019007fcbd6", "Verbose Clause Copying (>10w)"),
    (11, "57275411dd62a815002e9b30", "Verbose Clause Copying (>10w)"),
    (9, "572fd6aa04bcaa1900d76da1", "Span-Boundary Over-Extension"),
    (18, "572847ff3acd2414000df86a", "Span-Boundary Over-Extension"),
)

WEAK_POOL_COSINE_CUTOFF = 0.30

# Canonical primary taxonomy categories for the 20-item strict flip sample (Option A)
FLIP_TAX_SUB = "sibling_entity_substitution"
FLIP_TAX_VERBOSE = "verbose_clause_copying"
FLIP_TAX_BOUNDARY = "span_boundary_over_extension_or_truncation"
FLIP_TAX_PARAPHRASE = "paraphrase_or_morphological_variant"

FLIP_TAX_DISPLAY: dict[str, str] = {
    FLIP_TAX_SUB: "Sibling-Entity / Attribute Substitution",
    FLIP_TAX_VERBOSE: "Verbose Clause Copying (>10w)",
    FLIP_TAX_BOUNDARY: "Span-Boundary Over-Extension / Truncation",
    FLIP_TAX_PARAPHRASE: "Paraphrase / Morphological Variant",
}

MACRO_NAME_RE = re.compile(r"^[A-Za-z]+$")


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters and normalize typographic Unicode symbols."""
    out: list[str] = []
    for ch in str(text):
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "\u00b0":  # degree symbol °
            out.append(r"$^\circ$")
        elif ch == "\u2013":  # en-dash
            out.append("--")
        elif ch == "\u2014":  # em-dash
            out.append("---")
        elif ch in ("\u2018", "\u2019"):
            out.append("'")
        elif ch == "\u201c":
            out.append("``")
        elif ch == "\u201d":
            out.append("''")
        else:
            out.append(ch)
    return "".join(out)


def fmt_int(value: int) -> str:
    """Format an integer count with thousands separators."""
    return f"{int(value):,}"


def fmt_plain_int(value: int) -> str:
    """Format an integer identifier/seed without thousands separators."""
    return str(int(value))


def _round_decimal(value: float | str, digits: int) -> Decimal:
    """Round via exact Decimal half-to-even for CSV strings with midpoint ties (e.g., `-1.9250 -> -1.92`)."""
    dec = Decimal(str(value).strip())
    quant = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    rounded = dec.quantize(quant, rounding=ROUND_HALF_EVEN)
    if rounded == 0:
        return Decimal("0").quantize(quant)
    return rounded


def fmt_signed_dec(value: float | str, digits: int = 2) -> str:
    """Format a signed float via exact Decimal half-to-even (eliminates `-1.9250 -> -1.93` drift)."""
    qval = _round_decimal(value, digits)
    return f"{qval:+.{digits}f}"


def fmt_ci_dec(low: float | str, high: float | str, digits: int = 2) -> str:
    """Format a signed CI via exact Decimal half-to-even."""
    return f"[{fmt_signed_dec(low, digits)}, {fmt_signed_dec(high, digits)}]"


def fmt_float(value: float, digits: int = 2, comma: bool = False) -> str:
    """Format a float to fixed decimals without negative zero."""
    val = 0.0 if abs(value) < (0.5 * (10.0 ** (-digits))) else float(value)
    if comma:
        return f"{val:,.{digits}f}"
    return f"{val:.{digits}f}"


def fmt_signed(value: float, digits: int = 2) -> str:
    """Format a signed float (`+7.80`, `-9.20`, `+0.00`)."""
    val = 0.0 if abs(value) < (0.5 * (10.0 ** (-digits))) else float(value)
    return f"{val:+.{digits}f}"


def fmt_ci(low: float, high: float, *, signed: bool = True, digits: int = 2) -> str:
    """Format a 95% confidence interval bracket string."""
    if signed:
        return f"[{fmt_signed(low, digits)}, {fmt_signed(high, digits)}]"
    return f"[{fmt_float(low, digits)}, {fmt_float(high, digits)}]"


def fmt_p(value: float) -> str:
    """Format a raw numeric p-value to 4 decimal places."""
    val = 0.0 if abs(value) < 5e-5 else float(value)
    return f"{val:.4f}"


def format_p_display(val: float) -> str:
    """Format a bootstrap p-value relation suffix respecting B=10,000 resolution (1e-4).

    Returns `"<0.0001"` when `val < 0.0001` (e.g., `0.0`), else `f"={val:.4f}"`.
    """
    v = float(val)
    if v < 0.0001:
        return "<0.0001"
    return f"={v:.4f}"


def format_p_expr(val: float, *, symbol: str = "p") -> str:
    """Format an ACL-compliant inline LaTeX p-value expression (`$p < 0.0001$` or `$p = 0.0002$`)."""
    rel = format_p_display(val)
    if rel.startswith("<"):
        return f"${symbol} < 0.0001$"
    return f"${symbol} = {rel[1:]}$"


def format_p_table_cell(val: float, *, bold: bool = False) -> str:
    """Format a standalone table-column p-value cell (`$<0.0001$` or `0.0002`, optionally bold)."""
    rel = format_p_display(val)
    if rel.startswith("<"):
        return r"\textbf{\boldmath$<0.0001$}" if bold else "$<0.0001$"
    num = rel[1:]
    return f"\\textbf{{{num}}}" if bold else num


def parse_float(raw: str | None) -> float:
    """Parse a non-empty CSV float cell."""
    if raw is None or str(raw).strip() == "":
        raise ValueError("Expected float value, got empty cell")
    return float(str(raw).strip())


def parse_int(raw: str | None) -> int:
    """Parse a non-empty CSV integer cell."""
    if raw is None or str(raw).strip() == "":
        raise ValueError("Expected int value, got empty cell")
    return int(float(str(raw).strip()))


def parse_optional_float(raw: str | None) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    return float(str(raw).strip())


def parse_optional_int(raw: str | None) -> int | None:
    if raw is None or str(raw).strip() == "":
        return None
    return int(float(str(raw).strip()))


def parse_bool(raw: str | None) -> bool:
    return str(raw or "").strip().lower() == "true"


class MacroRegistry:
    """Ordered, strictly validated registry of letter-only LaTeX macros."""

    def __init__(self) -> None:
        self._groups: list[tuple[str, list[str]]] = []
        self._current_group: list[str] | None = None
        self._entries: dict[str, dict[str, Any]] = {}

    def start_group(self, title: str) -> None:
        group_names: list[str] = []
        self._groups.append((title, group_names))
        self._current_group = group_names

    def add(
        self,
        name: str,
        value: str,
        *,
        numeric: float | int | None,
        source_file: str,
        source_field: str,
        description: str,
    ) -> None:
        if not MACRO_NAME_RE.fullmatch(name):
            raise ValueError(
                f"Invalid LaTeX macro name {name!r}: must contain pure ASCII letters only [A-Za-z]+"
            )
        if name in self._entries:
            raise ValueError(f"Duplicate macro name registered: {name!r}")
        if self._current_group is None:
            self.start_group("General")
        assert self._current_group is not None
        self._current_group.append(name)
        self._entries[name] = {
            "macro": f"\\{name}",
            "value": value,
            "numeric": numeric,
            "source_file": source_file,
            "source_field": source_field,
            "description": description,
        }

    @property
    def entries(self) -> dict[str, dict[str, Any]]:
        return self._entries

    def render_tex(self) -> str:
        lines: list[str] = [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "% Every empirical value is derived deterministically from committed files in",
            "% results/, data/, and configs/. Lookup manifest: report/generated/macros_manifest.json.",
            "",
        ]
        for title, names in self._groups:
            if not names:
                continue
            lines.append(f"% --- {title} ---")
            for name in names:
                val = self._entries[name]["value"]
                lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
            lines.append("")
        return "\n".join(lines)

    def render_manifest_json(self) -> str:
        payload = {
            "generator": "scripts/export_paper_assets.py",
            "macro_count": len(self._entries),
            "macros": self._entries,
        }
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _count_length_match_windows(paths: list[Path]) -> tuple[Counter[int], int]:
    counts: Counter[int] = Counter()
    total = 0
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Required input JSONL not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                for w in rec["random_length_match_windows"]:
                    counts[int(round(float(w)))] += 1
                    total += 1
    return counts, total


def _compute_qwen8_flip_pool_counts(repo_root: Path) -> dict[str, int]:
    """Compute exact Qwen3-8B Oracle -> Hard n=8 flip pool counts from results/*.jsonl."""
    main_path = repo_root / "data" / "frozen" / "main.json"
    main_list = json.loads(main_path.read_text(encoding="utf-8"))
    gold_by_qid = {row["question_id"]: row["gold_answers"] for row in main_list}

    def _load_em_map(jsonl_path: Path) -> dict[str, float]:
        out: dict[str, float] = {}
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                qid = rec["qid"]
                out[qid] = float(exact_match(rec["extracted_answer"], gold_by_qid[qid]))
        return out

    results_dir = repo_root / "results"
    oracle_em = _load_em_map(results_dir / "Qwen3-8B__oracle__none__n0__seednone__main.jsonl")
    hard_ems = [
        _load_em_map(results_dir / f"Qwen3-8B__rag__hard_negative__n8__seed{s}__main.jsonl")
        for s in (0, 1, 2)
    ]
    rand_ems = [
        _load_em_map(
            results_dir / f"Qwen3-8B__rag__random_length_matched__n8__seed{s}__main.jsonl"
        )
        for s in (0, 1, 2)
    ]

    oracle_correct = [q for q in gold_by_qid if oracle_em[q] == 1.0]
    any_seed_flips = [q for q in oracle_correct if sum(hard_ems[s][q] for s in (0, 1, 2)) < 3.0]
    strict_flips = [q for q in oracle_correct if sum(hard_ems[s][q] for s in (0, 1, 2)) == 0.0]
    strict_rand_all_correct = [
        q for q in strict_flips if sum(rand_ems[s][q] for s in (0, 1, 2)) == 3.0
    ]
    strict_rand_pos = [q for q in strict_flips if sum(rand_ems[s][q] for s in (0, 1, 2)) > 0.0]
    any_rand_all_correct = [
        q for q in any_seed_flips if sum(rand_ems[s][q] for s in (0, 1, 2)) == 3.0
    ]
    any_rand_gt_hard = [
        q
        for q in any_seed_flips
        if sum(rand_ems[s][q] for s in (0, 1, 2)) > sum(hard_ems[s][q] for s in (0, 1, 2))
    ]

    return {
        "n_total": len(gold_by_qid),
        "oracle_correct": len(oracle_correct),
        "any_seed_flips": len(any_seed_flips),
        "strict_three_seed_flips": len(strict_flips),
        "strict_rand_all_correct": len(strict_rand_all_correct),
        "strict_rand_pos": len(strict_rand_pos),
        "any_rand_all_correct": len(any_rand_all_correct),
        "any_rand_gt_hard": len(any_rand_gt_hard),
    }


def _parse_notes_kv(notes: str) -> dict[str, str]:
    """Parse `key=value` comma-separated metadata embedded in `mechanism_diagnostics.csv` notes."""
    result: dict[str, str] = {}
    for match in re.finditer(r"([a-zA-Z0-9_]+)=([^,;]+)", notes or ""):
        result[match.group(1).strip()] = match.group(2).strip()
    return result


def _compute_hard_pool_article_stats(
    repo_root: Path,
    cutoff: float = WEAK_POOL_COSINE_CUTOFF,
) -> dict[str, dict[str, Any]]:
    """Compute exact same-article vs. cross-article hard-negative distractor shares at n=8.

    Reads strictly read-only from `data/frozen/main.json` and `data/frozen/main_seed{0,1,2}.jsonl`,
    using the identical per-question mean cosine definition (`mean(hard_candidate_scores[:8])`
    over seeds 0..2) as `scripts/run_analysis.py`.
    """
    main_rows = json.loads((repo_root / "data" / "frozen" / "main.json").read_text(encoding="utf-8"))
    art_by_qid: dict[str, int] = {str(r["question_id"]): int(r["article_index"]) for r in main_rows}

    seed_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for seed in (0, 1, 2):
        path = repo_root / "data" / "frozen" / f"main_seed{seed}.jsonl"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                seed_rows[(str(rec["question_id"]), seed)] = rec

    q_mean_score: dict[str, float] = {}
    for qid in art_by_qid:
        scores: list[float] = []
        for seed in (0, 1, 2):
            scores.extend(float(x) for x in seed_rows[(qid, seed)]["hard_candidate_scores"][:8])
        q_mean_score[qid] = sum(scores) / len(scores)

    pools: dict[str, list[str]] = {
        "Overall": list(art_by_qid.keys()),
        "Strong": [q for q in art_by_qid if q_mean_score[q] >= cutoff],
        "Weak": [q for q in art_by_qid if q_mean_score[q] < cutoff],
    }

    stats: dict[str, dict[str, Any]] = {}
    for pool_name, qids in pools.items():
        same_cnt = 0
        cross_cnt = 0
        for qid in qids:
            gold_art = art_by_qid[qid]
            for seed in (0, 1, 2):
                for pid in seed_rows[(qid, seed)]["hard_paragraph_ids"][:8]:
                    if int(pid[0]) == gold_art:
                        same_cnt += 1
                    else:
                        cross_cnt += 1
        total_slots = same_cnt + cross_cnt
        stats[pool_name] = {
            "n_questions": len(qids),
            "same_count": same_cnt,
            "cross_count": cross_cnt,
            "total_slots": total_slots,
            "same_pct": 100.0 * same_cnt / total_slots,
            "cross_pct": 100.0 * cross_cnt / total_slots,
        }
    return stats


def _compute_pilot_and_freeze_details(
    repo_root: Path,
    prereg: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute pilot acceptance diagnostics and freeze article counts read-only from disk."""
    extraction_cfg = load_extraction_config(repo_root / "configs" / "extraction_v1.yaml")
    pilot_files = sorted((repo_root / "results" / "pilot").glob("*.jsonl"))

    q4_all_tot = 0
    q4_all_valid = 0
    q4_ctx_tot = 0
    q4_ctx_valid = 0
    q4_invalid = 0
    q4_invalid_over_ten_only = 0
    total_pilot_rows = 0

    q4_all_rows: list[dict[str, Any]] = []
    for pfile in pilot_files:
        rows = [json.loads(line) for line in pfile.read_text(encoding="utf-8").splitlines() if line.strip()]
        total_pilot_rows += len(rows)
        if not pfile.name.startswith("Qwen3-4B__"):
            continue
        q4_all_rows.extend(rows)
        for rec in rows:
            q4_all_tot += 1
            is_valid = bool(rec["valid"])
            if is_valid:
                q4_all_valid += 1
            if str(rec["condition"]) in ("oracle", "rag"):
                q4_ctx_tot += 1
                if is_valid:
                    q4_ctx_valid += 1

    inv_summary = summarize_invalid_rows(q4_all_rows, extraction_cfg=extraction_cfg)
    q4_invalid = int(inv_summary["total_invalid"])
    q4_invalid_over_ten_only = int(inv_summary["length_only"])

    expected_pilot_rows = len(pilot_files) * int(prereg["design"]["pilot_questions"])
    pilot_dropped_rows = expected_pilot_rows - total_pilot_rows

    # Read Qwen3-8B single-seed pilot gap power at N=500 from results/pilot/acceptance_report.md
    acc_report = (repo_root / "results" / "pilot" / "acceptance_report.md").read_text(encoding="utf-8")
    m_pow = re.search(
        r"\|\s*Qwen3-8B\s*\(primary,\s*decisive\)\s*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\|\s*([0-9]+\.[0-9]+)\s*\|",
        acc_report,
    )
    if m_pow is None:
        raise ValueError("Could not parse Qwen3-8B pilot gap power from results/pilot/acceptance_report.md")
    q8_gap_power_main = float(m_pow.group(1))

    # Southern_California pre- vs post-freeze counts directly from JSON splits
    pre_main = json.loads((repo_root / "data" / "sampling" / "main.json").read_text(encoding="utf-8"))
    post_main = json.loads((repo_root / "data" / "frozen" / "main.json").read_text(encoding="utf-8"))
    socal_pre_n = sum(1 for r in pre_main if str(r["article_title"]) == "Southern_California")
    socal_post_n = sum(1 for r in post_main if str(r["article_title"]) == "Southern_California")

    return {
        "pilot_qwen4_valid_pooled_pct": 100.0 * q4_all_valid / q4_all_tot,
        "pilot_qwen4_valid_rag_pct": 100.0 * q4_ctx_valid / q4_ctx_tot,
        "pilot_qwen4_invalid_n": q4_invalid,
        "pilot_qwen4_invalid_over_ten_n": q4_invalid_over_ten_only,
        "pilot_valid_gate_pct": float(VALID_RATE_MIN_PCT),
        "pilot_qwen8_gap_power_main": q8_gap_power_main,
        "study_power_target": float(prereg["power_rule"]["if_power_below"]),
        "study_power_extend_n": int(prereg["power_rule"]["extend_primary_comparison_to"]),
        "pilot_dropped_rows_n": pilot_dropped_rows,
        "freeze_socal_pre_n": socal_pre_n,
        "freeze_socal_post_n": socal_post_n,
    }


def _contains_contiguous_tokens(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    n_len = len(needle)
    for idx in range(len(haystack) - n_len + 1):
        if list(haystack[idx : idx + n_len]) == list(needle):
            return True
    return False


def _is_morphological_variant(ans: str, gold_answers: Sequence[str]) -> bool:
    """Detect concise morphological variants of a gold answer (e.g., 'non-violence' vs. 'non-violent')."""
    ans_toks = get_tokens(ans)
    if not ans_toks:
        return False
    for gold in gold_answers:
        g_toks = get_tokens(gold)
        if not g_toks or len(g_toks) != len(ans_toks):
            continue
        if all(
            len(a) >= 5
            and len(g) >= 5
            and a[:4] == g[:4]
            and SequenceMatcher(None, a, g).ratio() >= 0.75
            for a, g in zip(ans_toks, g_toks)
        ):
            return True
    return False


def verify_seed0_verbatim_in_context(row: Mapping[str, str]) -> bool:
    """Verify seed-0 hard n=8 output is a case-insensitive verbatim substring of seed-0 context."""
    passages = json.loads(row["ordered_passages_seed0_json"])
    all_text_lower = "\n".join(str(p["text"]) for p in passages).lower()
    ans = str(row["hard_n8_seed0_answer"]).strip()
    if not ans:
        return False
    ans_lower = ans.lower()
    ans_no_period = ans_lower.rstrip(".")
    return (ans_lower in all_text_lower) or (bool(ans_no_period) and ans_no_period in all_text_lower)


def classify_flipped_items_20(
    flip_csv_rows: Sequence[Mapping[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically classify all 20 strict flips into 4 mutually exclusive categories (Option A).

    Per-seed rule (evaluated on hard n=8 seeds 0, 1, 2; item assigned by majority vote,
    breaking rare 3-way ties via seed 0):
      1. `boundary` if normalized output is a strict contiguous sub-span (truncation) of a
         gold answer with token F1 >= 0.50 (handles >10w truncated spans like Rank 4 Warsaw).
      2. `verbose` if raw whitespace word count > 10.
      3. `boundary` if concise (<=10w), contains a normalized gold answer as a contiguous
         token subsequence, AND appears verbatim (normalized) inside the seed-0 context.
      4. `paraphrase` if concise (<=10w) and either (a) non-verbatim (absent from normalized
         seed-0 context) while sharing content/stem overlap with gold, or (b) a morphological
         variant of a gold answer (e.g., `non-violence` vs. `non-violent`).
      5. `substitution` otherwise (concise wrong entity, value, or attribute from context).
    """
    assignments: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        FLIP_TAX_SUB: 0,
        FLIP_TAX_VERBOSE: 0,
        FLIP_TAX_BOUNDARY: 0,
        FLIP_TAX_PARAPHRASE: 0,
    }

    for row in flip_csv_rows:
        rank = parse_int(row["sample_rank"])
        qid = str(row["qid"])
        gold_answers = [str(g) for g in json.loads(row["gold_answers_json"])]
        gold_norm_toks = [get_tokens(g) for g in gold_answers]
        passages = json.loads(row["ordered_passages_seed0_json"])
        ctx_norm = " " + normalize_answer(" ".join(str(p["text"]) for p in passages)) + " "

        seeds = [
            str(row["hard_n8_seed0_answer"]).strip(),
            str(row["hard_n8_seed1_answer"]).strip(),
            str(row["hard_n8_seed2_answer"]).strip(),
        ]
        seed_labels: list[str] = []
        for ans in seeds:
            wc = len(ans.split())
            ans_toks = get_tokens(ans)
            ans_norm_padded = " " + normalize_answer(ans) + " "
            in_ctx = bool(ans_toks) and (ans_norm_padded in ctx_norm)
            is_truncation = bool(ans_toks) and any(
                len(ans_toks) < len(gt) and _contains_contiguous_tokens(gt, ans_toks)
                for gt in gold_norm_toks
            ) and token_f1(ans, gold_answers) >= 0.50
            contains_gold = any(
                len(ans_toks) > len(gt) and _contains_contiguous_tokens(ans_toks, gt)
                for gt in gold_norm_toks
                if gt
            )

            if is_truncation:
                label = FLIP_TAX_BOUNDARY
            elif wc > 10:
                label = FLIP_TAX_VERBOSE
            elif contains_gold and in_ctx:
                label = FLIP_TAX_BOUNDARY
            elif (not in_ctx and token_f1(ans, gold_answers) > 0.0) or _is_morphological_variant(
                ans, gold_answers
            ):
                label = FLIP_TAX_PARAPHRASE
            else:
                label = FLIP_TAX_SUB
            seed_labels.append(label)

        vote = Counter(seed_labels)
        top_label, top_freq = vote.most_common(1)[0]
        primary = top_label if top_freq >= 2 else seed_labels[0]
        counts[primary] += 1
        assignments.append(
            {
                "sample_rank": rank,
                "qid": qid,
                "article_title": str(row["article_title"]),
                "oracle_answer": str(row["oracle_answer"]),
                "hard_seed_answers": seeds,
                "seed_labels": seed_labels,
                "primary_category": primary,
                "primary_label": FLIP_TAX_DISPLAY[primary],
                "seed0_verbatim_in_context": verify_seed0_verbatim_in_context(row),
            }
        )

    if sum(counts.values()) != len(flip_csv_rows):
        raise ValueError(
            f"Flip taxonomy counts {counts} do not sum to row count {len(flip_csv_rows)}"
        )
    return assignments, counts


def build_macros_and_tables(repo_root: Path) -> tuple[MacroRegistry, dict[str, str]]:
    """Read all source files read-only and construct the macro registry + 6 LaTeX tables."""
    reg = MacroRegistry()

    # --- Load read-only source artifacts ---
    prereg = yaml.safe_load((repo_root / "configs" / "prereg.yaml").read_text(encoding="utf-8"))
    runtime = yaml.safe_load((repo_root / "configs" / "runtime.yaml").read_text(encoding="utf-8"))
    frozen_manifest = json.loads(
        (repo_root / "data" / "frozen" / "manifest.json").read_text(encoding="utf-8")
    )
    sampling_manifest = json.loads(
        (repo_root / "data" / "sampling" / "manifest.json").read_text(encoding="utf-8")
    )
    exclusions = json.loads(
        (repo_root / "data" / "audit" / "exclusions.json").read_text(encoding="utf-8")
    )
    study_hashes = compute_study_hashes(repo_root, split="main")

    analysis_dir = repo_root / "results" / "analysis"
    dose_rows = _read_csv_rows(analysis_dir / "dose_response_summary.csv")
    h1_rows = _read_csv_rows(analysis_dir / "h1_primary_verdict.csv")
    exp_rows = _read_csv_rows(analysis_dir / "exploratory_contrasts_holm.csv")
    mech_rows = _read_csv_rows(analysis_dir / "mechanism_diagnostics.csv")
    flip_csv_rows = _read_csv_rows(analysis_dir / "flipped_items.csv")
    mac_log_rows = _read_csv_rows(repo_root / "results" / "mac_run_log.csv")

    # Audit agreement (computed directly from completed blind audit sheets)
    audit_res = evaluate_audit_agreement(
        csv_a_path=repo_root / "data" / "audit" / "annotator_A_completed.csv",
        csv_b_path=repo_root / "data" / "audit" / "annotator_B_completed.csv",
        adjudicated_csv_path=repo_root / "data" / "audit" / "audit_adjudicated.csv",
        exclusions_out_path=None,
    )

    # Pilot generations (exact count from results/pilot/*.jsonl)
    pilot_files = sorted((repo_root / "results" / "pilot").glob("*.jsonl"))
    pilot_units_n = len(pilot_files)
    pilot_gens_n = sum(
        sum(1 for line in p.open("r", encoding="utf-8") if line.strip()) for p in pilot_files
    )

    # Main wall-clock & units from results/mac_run_log.csv
    main_unique_units = len({r["unit_key"] for r in mac_log_rows})
    main_total_gens = sum(parse_int(r["newly_written"]) for r in mac_log_rows)
    main_wall_seconds = sum(parse_float(r["wall_seconds"]) for r in mac_log_rows)
    main_wall_hours = main_wall_seconds / 3600.0

    # Progressive length-match slot window statistics
    prefreeze_jsonl = [
        repo_root / "data" / "inputs" / f"{split}_seed{s}.jsonl"
        for split in ("main", "pilot", "reserve")
        for s in (0, 1, 2)
    ]
    pf_win_counts, pf_total_slots = _count_length_match_windows(prefreeze_jsonl)
    pf_five_count = pf_win_counts[5]
    pf_ten_count = pf_win_counts[10]
    pf_twenty_count = pf_win_counts[20]
    pf_five_pct = 100.0 * pf_five_count / pf_total_slots

    frozen_jsonl = [repo_root / "data" / "frozen" / f"main_seed{s}.jsonl" for s in (0, 1, 2)]
    fr_win_counts, fr_total_slots = _count_length_match_windows(frozen_jsonl)
    fr_five_count = fr_win_counts[5]
    fr_five_pct = 100.0 * fr_five_count / fr_total_slots

    # Index dose rows by (model, condition, distractor_type, n)
    dose_idx: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for row in dose_rows:
        key = (row["model"], row["condition"], row["distractor_type"], parse_int(row["n"]))
        dose_idx[key] = row

    # Context token lengths at n=8 (identical across models for Qwen3 & Llama3 tokenizers; read from Qwen3-8B)
    q8_hard8 = dose_idx[("Qwen3-8B", "rag", "hard_negative", 8)]
    q8_rand8 = dose_idx[("Qwen3-8B", "rag", "random_length_matched", 8)]
    hard8_qwen_tok = parse_float(q8_hard8["qwen3_ctx_tokens_mean"])
    rand8_qwen_tok = parse_float(q8_rand8["qwen3_ctx_tokens_mean"])
    diff8_qwen_tok = abs(hard8_qwen_tok - rand8_qwen_tok)
    diff8_qwen_pct = 100.0 * diff8_qwen_tok / hard8_qwen_tok
    hard8_llama_tok = parse_float(q8_hard8["llama3_ctx_tokens_mean"])
    rand8_llama_tok = parse_float(q8_rand8["llama3_ctx_tokens_mean"])
    diff8_llama_tok = abs(hard8_llama_tok - rand8_llama_tok)
    diff8_llama_pct = 100.0 * diff8_llama_tok / hard8_llama_tok

    # =========================================================================
    # GROUP 1: Study, Sampling, Audit, Freeze, Length-Match & Provenance
    # =========================================================================
    reg.start_group("Study Design, Sampling, Audit, and Freeze Metadata")
    reg.add(
        "StudyMainN",
        fmt_int(prereg["design"]["n_questions"]),
        numeric=int(prereg["design"]["n_questions"]),
        source_file="configs/prereg.yaml",
        source_field="design.n_questions",
        description="Main split question count (N=500)",
    )
    reg.add(
        "StudyPilotN",
        fmt_int(prereg["design"]["pilot_questions"]),
        numeric=int(prereg["design"]["pilot_questions"]),
        source_file="configs/prereg.yaml",
        source_field="design.pilot_questions",
        description="Disjoint pilot split question count",
    )
    reg.add(
        "StudyReserveN",
        fmt_int(prereg["design"]["reserve_questions"]),
        numeric=int(prereg["design"]["reserve_questions"]),
        source_file="configs/prereg.yaml",
        source_field="design.reserve_questions",
        description="Disjoint reserve split question count",
    )
    reg.add(
        "StudySeeds",
        fmt_int(prereg["design"]["seeds"]),
        numeric=int(prereg["design"]["seeds"]),
        source_file="configs/prereg.yaml",
        source_field="design.seeds",
        description="Independent distractor draw seeds per dose level",
    )
    reg.add(
        "StudyHardPoolK",
        fmt_int(prereg["design"]["hard_negative_pool_k"]),
        numeric=int(prereg["design"]["hard_negative_pool_k"]),
        source_file="configs/prereg.yaml",
        source_field="design.hard_negative_pool_k",
        description="Non-leaking hard-negative candidate pool size k",
    )
    reg.add(
        "StudyMaxNewTokens",
        fmt_int(prereg["decoding"]["max_new_tokens"]),
        numeric=int(prereg["decoding"]["max_new_tokens"]),
        source_file="configs/prereg.yaml",
        source_field="decoding.max_new_tokens",
        description="Greedy decoding maximum new tokens",
    )
    reg.add(
        "StudyBootstrapResamples",
        fmt_int(prereg["statistics"]["bootstrap_resamples"]),
        numeric=int(prereg["statistics"]["bootstrap_resamples"]),
        source_file="configs/prereg.yaml",
        source_field="statistics.bootstrap_resamples",
        description="Paired question bootstrap resample count",
    )
    reg.add(
        "StudyMasterSeed",
        fmt_plain_int(prereg["rng"]["master_seed"]),
        numeric=int(prereg["rng"]["master_seed"]),
        source_file="configs/prereg.yaml",
        source_field="rng.master_seed",
        description="Master RNG seed for deterministic sampling and bootstrap",
    )
    reg.add(
        "StudyLengthTolPct",
        fmt_int(int(round(100.0 * float(prereg["design"]["length_match_tolerance"])))),
        numeric=int(round(100.0 * float(prereg["design"]["length_match_tolerance"]))),
        source_file="configs/prereg.yaml",
        source_field="design.length_match_tolerance",
        description="Hard upper tolerance percentage for length-matched random controls",
    )
    reg.add(
        "StudyHardDropThreshPts",
        fmt_int(prereg["thresholds"]["hard_drop_min_pts"]),
        numeric=int(prereg["thresholds"]["hard_drop_min_pts"]),
        source_file="configs/prereg.yaml",
        source_field="thresholds.hard_drop_min_pts",
        description="Pre-registered H1 minimum hard-negative drop threshold (pts)",
    )
    reg.add(
        "StudyGapThreshPts",
        fmt_int(prereg["thresholds"]["gap_min_pts"]),
        numeric=int(prereg["thresholds"]["gap_min_pts"]),
        source_file="configs/prereg.yaml",
        source_field="thresholds.gap_min_pts",
        description="Pre-registered H1 minimum hard-vs-random gap threshold (pts)",
    )
    reg.add(
        "StudyCiLevelPct",
        fmt_int(int(round(100.0 * float(prereg["thresholds"]["ci_level"])))),
        numeric=int(round(100.0 * float(prereg["thresholds"]["ci_level"]))),
        source_file="configs/prereg.yaml",
        source_field="thresholds.ci_level",
        description="Nominal confidence interval level (%)",
    )
    reg.add(
        "StudyMainUnits",
        fmt_int(main_unique_units),
        numeric=main_unique_units,
        source_file="results/mac_run_log.csv",
        source_field="count(distinct unit_key)",
        description="Total main-grid experimental units",
    )
    reg.add(
        "StudyMainGenerations",
        fmt_int(main_total_gens),
        numeric=main_total_gens,
        source_file="results/mac_run_log.csv",
        source_field="sum(newly_written)",
        description="Total main-grid LLM generations",
    )
    reg.add(
        "StudyPilotUnits",
        fmt_int(pilot_units_n),
        numeric=pilot_units_n,
        source_file="results/pilot/*.jsonl",
        source_field="count(pilot files)",
        description="Total pilot experimental units",
    )
    reg.add(
        "StudyPilotGenerations",
        fmt_int(pilot_gens_n),
        numeric=pilot_gens_n,
        source_file="results/pilot/*.jsonl",
        source_field="sum(rows across 12 pilot files)",
        description="Total pilot LLM generations executed on disk",
    )
    reg.add(
        "StudyMainWallHours",
        fmt_float(main_wall_hours, 2),
        numeric=round(main_wall_hours, 4),
        source_file="results/mac_run_log.csv",
        source_field="sum(wall_seconds)/3600",
        description="Total main-grid wall-clock execution hours on M4 Pro",
    )
    reg.add(
        "StudyMainWallSeconds",
        fmt_float(main_wall_seconds, 1, comma=True),
        numeric=round(main_wall_seconds, 3),
        source_file="results/mac_run_log.csv",
        source_field="sum(wall_seconds)",
        description="Total main-grid wall-clock execution seconds",
    )

    raw_stats = sampling_manifest["raw_statistics"]
    reg.add(
        "StudyDevParagraphs",
        fmt_int(raw_stats["num_paragraphs"]),
        numeric=int(raw_stats["num_paragraphs"]),
        source_file="data/sampling/manifest.json",
        source_field="raw_statistics.num_paragraphs",
        description="Total SQuAD 2.0 dev paragraphs",
    )
    reg.add(
        "StudyDevArticles",
        fmt_int(raw_stats["num_articles"]),
        numeric=int(raw_stats["num_articles"]),
        source_file="data/sampling/manifest.json",
        source_field="raw_statistics.num_articles",
        description="Total SQuAD 2.0 dev Wikipedia articles",
    )
    reg.add(
        "StudyDevAnswerable",
        fmt_int(raw_stats["num_answerable_questions"]),
        numeric=int(raw_stats["num_answerable_questions"]),
        source_file="data/sampling/manifest.json",
        source_field="raw_statistics.num_answerable_questions",
        description="Total SQuAD 2.0 dev answerable questions",
    )

    # Audit stats
    reg.add(
        "AuditSampleN",
        fmt_int(audit_res["n"]),
        numeric=int(audit_res["n"]),
        source_file="data/audit/annotator_A_completed.csv",
        source_field="row_count",
        description="Double-blind ambiguity audit sample size",
    )
    reg.add(
        "AuditKappa",
        fmt_float(audit_res["cohens_kappa"], 4),
        numeric=round(float(audit_res["cohens_kappa"]), 6),
        source_file="data/audit/annotator_A_completed.csv + annotator_B_completed.csv",
        source_field="cohens_kappa",
        description="Inter-annotator Cohen's kappa across double-blind audit",
    )
    reg.add(
        "AuditAgreePct",
        fmt_float(audit_res["percent_agreement"], 2),
        numeric=round(float(audit_res["percent_agreement"]), 4),
        source_file="data/audit/annotator_A_completed.csv + annotator_B_completed.csv",
        source_field="percent_agreement",
        description="Raw percent agreement in double-blind audit",
    )
    reg.add(
        "AuditExclusionsN",
        fmt_int(len(exclusions)),
        numeric=len(exclusions),
        source_file="data/audit/exclusions.json",
        source_field="length",
        description="Adjudicated audit-excluded questions",
    )
    reg.add(
        "AuditCleanN",
        fmt_int(audit_res["counts"]["n_00"]),
        numeric=int(audit_res["counts"]["n_00"]),
        source_file="data/audit/annotator_A_completed.csv + annotator_B_completed.csv",
        source_field="counts.n_00",
        description="Unanimously clean questions in blind audit sample",
    )

    # Freeze metadata
    fcounts = frozen_manifest["counts"]
    reg.add(
        "FreezeRetainedN",
        fmt_int(fcounts["retained"]),
        numeric=int(fcounts["retained"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.retained",
        description="Original main questions retained at D12 freeze",
    )
    reg.add(
        "FreezeIncompleteExclN",
        fmt_int(fcounts["incomplete_seed_exclusions"]),
        numeric=int(fcounts["incomplete_seed_exclusions"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.incomplete_seed_exclusions",
        description="Questions excluded for incomplete random length-match seeds",
    )
    reg.add(
        "FreezeAuditExclN",
        fmt_int(fcounts["audit_exclusions"]),
        numeric=int(fcounts["audit_exclusions"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.audit_exclusions",
        description="Questions excluded by blind ambiguity audit",
    )
    reg.add(
        "FreezeOverlapN",
        fmt_int(fcounts["overlap"]),
        numeric=int(fcounts["overlap"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.overlap",
        description="Overlap between incomplete-seed and audit exclusions",
    )
    reg.add(
        "FreezeReplacedN",
        fmt_int(fcounts["replaced"]),
        numeric=int(fcounts["replaced"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.replaced",
        description="Total questions replaced from reserve pool at D12 freeze",
    )
    reg.add(
        "FreezeSameArticleReplN",
        fmt_int(fcounts["same_article_replacements"]),
        numeric=int(fcounts["same_article_replacements"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.same_article_replacements",
        description="Pass-1 same-article replacements from reserve",
    )
    reg.add(
        "FreezeCrossArticleReplN",
        fmt_int(fcounts["cross_article_replacements"]),
        numeric=int(fcounts["cross_article_replacements"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.cross_article_replacements",
        description="Pass-2 cross-article fallback replacements from reserve",
    )
    reg.add(
        "FreezeEligibleReserveN",
        fmt_int(fcounts["eligible_reserve"]),
        numeric=int(fcounts["eligible_reserve"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.eligible_reserve",
        description="Eligible reserve questions complete across all 3 seeds",
    )
    reg.add(
        "FreezeIneligibleReserveN",
        fmt_int(fcounts["ineligible_reserve"]),
        numeric=int(fcounts["ineligible_reserve"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.ineligible_reserve",
        description="Ineligible reserve questions excluded from replacement pool",
    )
    reg.add(
        "FreezeUnusedReserveN",
        fmt_int(fcounts["unused_reserve"]),
        numeric=int(fcounts["unused_reserve"]),
        source_file="data/frozen/manifest.json",
        source_field="counts.unused_reserve",
        description="Unused eligible reserve questions remaining after freeze",
    )

    # Pilot acceptance & freeze article shift details (Phase R5A)
    pf_details = _compute_pilot_and_freeze_details(repo_root, prereg)
    reg.add(
        "PilotQwenFourValidPooledPct",
        fmt_float(pf_details["pilot_qwen4_valid_pooled_pct"], 2),
        numeric=round(float(pf_details["pilot_qwen4_valid_pooled_pct"]), 4),
        source_file="results/pilot/Qwen3-4B__*.jsonl",
        source_field="pooled_4_units.valid_pct",
        description="Qwen3-4B pilot strict valid-answer rate pooled across all 4 units (155/198)",
    )
    reg.add(
        "PilotQwenFourValidRagPct",
        fmt_float(pf_details["pilot_qwen4_valid_rag_pct"], 2),
        numeric=round(float(pf_details["pilot_qwen4_valid_rag_pct"]), 4),
        source_file="results/pilot/Qwen3-4B__*.jsonl",
        source_field="pooled_3_context_units.valid_pct",
        description="Qwen3-4B pilot strict valid-answer rate pooled across 3 context-bearing units (oracle + hard + random, 120/148)",
    )
    reg.add(
        "PilotQwenFourInvalidN",
        fmt_int(pf_details["pilot_qwen4_invalid_n"]),
        numeric=int(pf_details["pilot_qwen4_invalid_n"]),
        source_file="results/pilot/Qwen3-4B__*.jsonl",
        source_field="pooled_4_units.invalid_count",
        description="Qwen3-4B pilot total invalid rows across all 4 units",
    )
    reg.add(
        "PilotQwenFourInvalidOverTenN",
        fmt_int(pf_details["pilot_qwen4_invalid_over_ten_n"]),
        numeric=int(pf_details["pilot_qwen4_invalid_over_ten_n"]),
        source_file="results/pilot/Qwen3-4B__*.jsonl",
        source_field="pooled_4_units.over_10_words_only_count",
        description="Qwen3-4B pilot invalid rows exceeding 10 words only (excluding 2 both->10w-and-prefix rows)",
    )
    reg.add(
        "PilotValidGatePct",
        fmt_float(pf_details["pilot_valid_gate_pct"], 1),
        numeric=float(pf_details["pilot_valid_gate_pct"]),
        source_file="scripts/evaluate_pilot.py + results/pilot/acceptance_report.md",
        source_field="VALID_RATE_MIN_PCT",
        description="Fixed pre-registered pilot valid-short-answer acceptance threshold (%)",
    )
    reg.add(
        "PilotQwenEightGapPowerMain",
        fmt_float(pf_details["pilot_qwen8_gap_power_main"], 3),
        numeric=float(pf_details["pilot_qwen8_gap_power_main"]),
        source_file="results/pilot/acceptance_report.md",
        source_field="power_table.Qwen3-8B.power_gap_n500",
        description="Single-seed pilot power estimate for Qwen3-8B 3-pt gap at N=500",
    )
    reg.add(
        "StudyPowerTarget",
        fmt_float(pf_details["study_power_target"], 2),
        numeric=float(pf_details["study_power_target"]),
        source_file="configs/prereg.yaml",
        source_field="power_rule.if_power_below",
        description="Pre-registered statistical power target for the N-extension rule",
    )
    reg.add(
        "StudyPowerExtendN",
        fmt_plain_int(pf_details["study_power_extend_n"]),
        numeric=int(pf_details["study_power_extend_n"]),
        source_file="configs/prereg.yaml",
        source_field="power_rule.extend_primary_comparison_to",
        description="Pre-registered extended sample size N under the power rule",
    )
    reg.add(
        "PilotDroppedRowsN",
        fmt_int(pf_details["pilot_dropped_rows_n"]),
        numeric=int(pf_details["pilot_dropped_rows_n"]),
        source_file="results/pilot/*.jsonl + configs/prereg.yaml",
        source_field="12*pilot_questions - actual_pilot_rows",
        description="Pilot generations dropped (1 pilot question missing seed-0 length match x 3 models x 2 distractor types)",
    )
    reg.add(
        "FreezeSocalPreN",
        fmt_int(pf_details["freeze_socal_pre_n"]),
        numeric=int(pf_details["freeze_socal_pre_n"]),
        source_file="data/sampling/main.json + data/frozen/freeze_report.md",
        source_field="count(article_title=='Southern_California') pre-freeze",
        description="Southern_California question count in initial main split before freeze",
    )
    reg.add(
        "FreezeSocalPostN",
        fmt_int(pf_details["freeze_socal_post_n"]),
        numeric=int(pf_details["freeze_socal_post_n"]),
        source_file="data/frozen/main.json + data/frozen/freeze_report.md",
        source_field="count(article_title=='Southern_California') post-freeze",
        description="Southern_California question count in frozen main split after Pass-2 cross-article replacement",
    )

    # Length matching & context token parity
    reg.start_group("Progressive Length-Matching and Token-Length Parity")
    reg.add(
        "LenMatchPreFreezeFivePctRate",
        fmt_float(pf_five_pct, 2),
        numeric=round(pf_five_pct, 4),
        source_file="data/inputs/{main,pilot,reserve}_seed{0,1,2}.jsonl",
        source_field="pct(window==5)",
        description="Percentage of all pre-freeze matched distractor slots within +/-5% tokens",
    )
    reg.add(
        "LenMatchPreFreezeFivePctCount",
        fmt_int(pf_five_count),
        numeric=pf_five_count,
        source_file="data/inputs/{main,pilot,reserve}_seed{0,1,2}.jsonl",
        source_field="count(window==5)",
        description="Count of pre-freeze matched slots within +/-5% tokens",
    )
    reg.add(
        "LenMatchPreFreezeTenPctCount",
        fmt_int(pf_ten_count),
        numeric=pf_ten_count,
        source_file="data/inputs/{main,pilot,reserve}_seed{0,1,2}.jsonl",
        source_field="count(window==10)",
        description="Count of pre-freeze matched slots within +/-10% tokens",
    )
    reg.add(
        "LenMatchPreFreezeTwentyPctCount",
        fmt_int(pf_twenty_count),
        numeric=pf_twenty_count,
        source_file="data/inputs/{main,pilot,reserve}_seed{0,1,2}.jsonl",
        source_field="count(window==20)",
        description="Count of pre-freeze matched slots within +/-20% tokens",
    )
    reg.add(
        "LenMatchPreFreezeTotalSlots",
        fmt_int(pf_total_slots),
        numeric=pf_total_slots,
        source_file="data/inputs/{main,pilot,reserve}_seed{0,1,2}.jsonl",
        source_field="total_matched_slots",
        description="Total pre-freeze matched distractor slots across all splits and seeds",
    )
    reg.add(
        "LenMatchFrozenFivePctRate",
        fmt_float(fr_five_pct, 2),
        numeric=round(fr_five_pct, 4),
        source_file="data/frozen/main_seed{0,1,2}.jsonl",
        source_field="pct(window==5)",
        description="Percentage of frozen main split matched slots within +/-5% tokens",
    )
    reg.add(
        "LenMatchFrozenFivePctCount",
        fmt_int(fr_five_count),
        numeric=fr_five_count,
        source_file="data/frozen/main_seed{0,1,2}.jsonl",
        source_field="count(window==5)",
        description="Count of frozen main split matched slots within +/-5% tokens",
    )
    reg.add(
        "LenMatchFrozenTotalSlots",
        fmt_int(fr_total_slots),
        numeric=fr_total_slots,
        source_file="data/frozen/main_seed{0,1,2}.jsonl",
        source_field="total_matched_slots",
        description="Total matched distractor slots in frozen main split (500 x 3 x 8)",
    )
    reg.add(
        "LenMatchHardMeanTokEight",
        fmt_float(hard8_qwen_tok, 1, comma=True),
        numeric=hard8_qwen_tok,
        source_file="results/analysis/dose_response_summary.csv",
        source_field="Qwen3-8B.hard_negative.n8.qwen3_ctx_tokens_mean",
        description="Mean Qwen3 context length (tokens) at n=8 hard negatives",
    )
    reg.add(
        "LenMatchRandMeanTokEight",
        fmt_float(rand8_qwen_tok, 1, comma=True),
        numeric=rand8_qwen_tok,
        source_file="results/analysis/dose_response_summary.csv",
        source_field="Qwen3-8B.random_length_matched.n8.qwen3_ctx_tokens_mean",
        description="Mean Qwen3 context length (tokens) at n=8 random controls",
    )
    reg.add(
        "LenMatchDiffTokEight",
        fmt_float(diff8_qwen_tok, 1),
        numeric=round(diff8_qwen_tok, 4),
        source_file="results/analysis/dose_response_summary.csv",
        source_field="abs(hard8_qwen3_ctx_tokens_mean - rand8_qwen3_ctx_tokens_mean)",
        description="Absolute mean Qwen3 token difference at n=8",
    )
    reg.add(
        "LenMatchDiffPctEight",
        fmt_float(diff8_qwen_pct, 2),
        numeric=round(diff8_qwen_pct, 4),
        source_file="results/analysis/dose_response_summary.csv",
        source_field="100*abs(hard8-rand8)/hard8",
        description="Relative mean Qwen3 token difference (%) at n=8",
    )
    reg.add(
        "LenMatchLlamaHardMeanTokEight",
        fmt_float(hard8_llama_tok, 1, comma=True),
        numeric=hard8_llama_tok,
        source_file="results/analysis/dose_response_summary.csv",
        source_field="Qwen3-8B.hard_negative.n8.llama3_ctx_tokens_mean",
        description="Mean Llama-3.1 context length (tokens) at n=8 hard negatives",
    )
    reg.add(
        "LenMatchLlamaRandMeanTokEight",
        fmt_float(rand8_llama_tok, 1, comma=True),
        numeric=rand8_llama_tok,
        source_file="results/analysis/dose_response_summary.csv",
        source_field="Qwen3-8B.random_length_matched.n8.llama3_ctx_tokens_mean",
        description="Mean Llama-3.1 context length (tokens) at n=8 random controls",
    )
    reg.add(
        "LenMatchLlamaDiffTokEight",
        fmt_float(diff8_llama_tok, 1),
        numeric=round(diff8_llama_tok, 4),
        source_file="results/analysis/dose_response_summary.csv",
        source_field="abs(hard8_llama3_ctx_tokens_mean - rand8_llama3_ctx_tokens_mean)",
        description="Absolute mean Llama-3.1 token difference at n=8",
    )
    reg.add(
        "LenMatchLlamaDiffPctEight",
        fmt_float(diff8_llama_pct, 2),
        numeric=round(diff8_llama_pct, 4),
        source_file="results/analysis/dose_response_summary.csv",
        source_field="100*abs(hard8_llama3-rand8_llama3)/hard8_llama3",
        description="Relative mean Llama-3.1 token difference (%) at n=8",
    )

    # Provenance hashes & runtime pins
    reg.start_group("Cryptographic Provenance Hashes and Runtime Pins")
    for label, key, src_desc in (
        ("Prereg", "prereg_hash", "configs/prereg.yaml"),
        ("Manifest", "manifest_hash", "data/frozen/manifest.json"),
        ("Config", "config_hash", "configs/{prompt_v1,extraction_v1,runtime}.yaml"),
    ):
        digest = study_hashes[key]
        reg.add(
            f"Hash{label}Short",
            digest[:12],
            numeric=None,
            source_file=src_desc,
            source_field=f"{key}[:12]",
            description=f"12-character truncated SHA-256 for {key}",
        )
        reg.add(
            f"Hash{label}Full",
            digest,
            numeric=None,
            source_file=src_desc,
            source_field=key,
            description=f"Full 64-character SHA-256 for {key}",
        )

    raw_sha = str(frozen_manifest["raw_dev_sha256"])
    reg.add(
        "HashRawDevShort",
        raw_sha[:12],
        numeric=None,
        source_file="data/frozen/manifest.json",
        source_field="raw_dev_sha256[:12]",
        description="Truncated 12-char SHA-256 of SQuAD 2.0 dev-v2.0.json",
    )
    reg.add(
        "HashRawDevFull",
        raw_sha,
        numeric=None,
        source_file="data/frozen/manifest.json",
        source_field="raw_dev_sha256",
        description="Full 64-char SHA-256 of SQuAD 2.0 dev-v2.0.json",
    )
    main_json_sha = str(frozen_manifest["output_files"]["main"]["sha256"])
    reg.add(
        "HashMainJsonShort",
        main_json_sha[:12],
        numeric=None,
        source_file="data/frozen/manifest.json",
        source_field="output_files.main.sha256[:12]",
        description="Truncated 12-char SHA-256 of data/frozen/main.json",
    )
    reg.add(
        "HashMainJsonFull",
        main_json_sha,
        numeric=None,
        source_file="data/frozen/manifest.json",
        source_field="output_files.main.sha256",
        description="Full 64-char SHA-256 of data/frozen/main.json",
    )
    reg.add(
        "RuntimeMlxVersion",
        str(runtime["environment"]["mlx_version"]),
        numeric=None,
        source_file="configs/runtime.yaml",
        source_field="environment.mlx_version",
        description="Pinned MLX framework version",
    )
    reg.add(
        "RuntimeMlxLmVersion",
        str(runtime["environment"]["mlx_lm_version"]),
        numeric=None,
        source_file="configs/runtime.yaml",
        source_field="environment.mlx_lm_version",
        description="Pinned mlx-lm version",
    )
    reg.add(
        "QuantBits",
        fmt_plain_int(runtime["models"]["Qwen3-8B"]["quantization"]["bits"]),
        numeric=int(runtime["models"]["Qwen3-8B"]["quantization"]["bits"]),
        source_file="configs/runtime.yaml",
        source_field="models.Qwen3-8B.quantization.bits",
        description="Quantization bit-width across all three models",
    )
    reg.add(
        "QuantGroupSize",
        fmt_plain_int(runtime["models"]["Qwen3-8B"]["quantization"]["group_size"]),
        numeric=int(runtime["models"]["Qwen3-8B"]["quantization"]["group_size"]),
        source_file="configs/runtime.yaml",
        source_field="models.Qwen3-8B.quantization.group_size",
        description="Affine quantization group size",
    )
    for model_name in CANONICAL_MODELS:
        mtok = MODEL_TOKENS[model_name]
        mcfg = runtime["models"][model_name]
        csha = str(mcfg["commit_sha"])
        bpw = float(mcfg["quantization"]["bits_per_weight"])
        reg.add(
            f"Hash{mtok}CommitShort",
            csha[:12],
            numeric=None,
            source_file="configs/runtime.yaml",
            source_field=f"models.{model_name}.commit_sha[:12]",
            description=f"Truncated Hugging Face commit SHA for {model_name}",
        )
        reg.add(
            f"Quant{mtok}Bpw",
            fmt_float(bpw, 3),
            numeric=bpw,
            source_file="configs/runtime.yaml",
            source_field=f"models.{model_name}.quantization.bits_per_weight",
            description=f"Effective bits per weight for {model_name}",
        )

    # =========================================================================
    # GROUP 2: Primary Hypothesis H1 (Qwen3-8B at n=8, EM & Token F1)
    # =========================================================================
    reg.start_group("Primary Hypothesis H1 (Qwen3-8B at n=8, Exact Match and Token F1)")
    h1_by_metric = {row["metric"]: row for row in h1_rows}
    for metric_key, mtok in (("exact_match", "Em"), ("token_f1", "Fone")):
        row = h1_by_metric[metric_key]
        src_file = "results/analysis/h1_primary_verdict.csv"

        oracle_pct = parse_float(row["oracle_pct"])
        oracle_lo = parse_float(row["oracle_ci_low_pct"])
        oracle_hi = parse_float(row["oracle_ci_high_pct"])
        hard_pct = parse_float(row["hard_n8_pct"])
        hard_lo = parse_float(row["hard_n8_ci_low_pct"])
        hard_hi = parse_float(row["hard_n8_ci_high_pct"])
        rand_pct = parse_float(row["random_n8_pct"])
        rand_lo = parse_float(row["random_n8_ci_low_pct"])
        rand_hi = parse_float(row["random_n8_ci_high_pct"])

        hd = parse_float(row["hard_drop_pts"])
        hd_lo = parse_float(row["hard_drop_ci_low_pts"])
        hd_hi = parse_float(row["hard_drop_ci_high_pts"])
        hd_p = parse_float(row["hard_drop_p_value"])

        rd = parse_float(row["random_drop_pts"])
        rd_lo = parse_float(row["random_drop_ci_low_pts"])
        rd_hi = parse_float(row["random_drop_ci_high_pts"])
        rd_p = parse_float(row["random_drop_p_value"])

        gap = parse_float(row["gap_pts"])
        gap_lo = parse_float(row["gap_ci_low_pts"])
        gap_hi = parse_float(row["gap_ci_high_pts"])
        gap_p = parse_float(row["gap_p_value"])

        reg.add(
            f"Primary{mtok}Oracle",
            fmt_float(oracle_pct, 2),
            numeric=oracle_pct,
            source_file=src_file,
            source_field=f"{metric_key}.oracle_pct",
            description=f"Qwen3-8B oracle {metric_key} (%)",
        )
        reg.add(
            f"Primary{mtok}OracleCi",
            fmt_ci(oracle_lo, oracle_hi, signed=False),
            numeric=None,
            source_file=src_file,
            source_field=f"{metric_key}.oracle_ci",
            description=f"Qwen3-8B oracle {metric_key} 95% CI",
        )
        reg.add(
            f"Primary{mtok}HardEight",
            fmt_float(hard_pct, 2),
            numeric=hard_pct,
            source_file=src_file,
            source_field=f"{metric_key}.hard_n8_pct",
            description=f"Qwen3-8B hard negative n=8 {metric_key} (%)",
        )
        reg.add(
            f"Primary{mtok}HardEightCi",
            fmt_ci(hard_lo, hard_hi, signed=False),
            numeric=None,
            source_file=src_file,
            source_field=f"{metric_key}.hard_n8_ci",
            description=f"Qwen3-8B hard negative n=8 {metric_key} 95% CI",
        )
        reg.add(
            f"Primary{mtok}RandEight",
            fmt_float(rand_pct, 2),
            numeric=rand_pct,
            source_file=src_file,
            source_field=f"{metric_key}.random_n8_pct",
            description=f"Qwen3-8B random length-matched n=8 {metric_key} (%)",
        )
        reg.add(
            f"Primary{mtok}RandEightCi",
            fmt_ci(rand_lo, rand_hi, signed=False),
            numeric=None,
            source_file=src_file,
            source_field=f"{metric_key}.random_n8_ci",
            description=f"Qwen3-8B random length-matched n=8 {metric_key} 95% CI",
        )

        for cname, est, lo, hi, pv, fprefix in (
            ("HardDrop", hd, hd_lo, hd_hi, hd_p, "hard_drop"),
            ("RandDrop", rd, rd_lo, rd_hi, rd_p, "random_drop"),
            ("Gap", gap, gap_lo, gap_hi, gap_p, "gap"),
        ):
            reg.add(
                f"Primary{mtok}{cname}",
                fmt_signed(est, 2),
                numeric=est,
                source_file=src_file,
                source_field=f"{metric_key}.{fprefix}_pts",
                description=f"Primary H1 Qwen3-8B {metric_key} {fprefix} (pts)",
            )
            reg.add(
                f"Primary{mtok}{cname}CiLow",
                fmt_signed(lo, 2),
                numeric=lo,
                source_file=src_file,
                source_field=f"{metric_key}.{fprefix}_ci_low_pts",
                description=f"Primary H1 Qwen3-8B {metric_key} {fprefix} 95% CI lower bound",
            )
            reg.add(
                f"Primary{mtok}{cname}CiHigh",
                fmt_signed(hi, 2),
                numeric=hi,
                source_file=src_file,
                source_field=f"{metric_key}.{fprefix}_ci_high_pts",
                description=f"Primary H1 Qwen3-8B {metric_key} {fprefix} 95% CI upper bound",
            )
            reg.add(
                f"Primary{mtok}{cname}Ci",
                fmt_ci(lo, hi, signed=True),
                numeric=None,
                source_file=src_file,
                source_field=f"{metric_key}.{fprefix}_ci",
                description=f"Primary H1 Qwen3-8B {metric_key} {fprefix} 95% CI",
            )
            reg.add(
                f"Primary{mtok}{cname}P",
                fmt_p(pv),
                numeric=pv,
                source_file=src_file,
                source_field=f"{metric_key}.{fprefix}_p_value",
                description=f"Primary H1 Qwen3-8B {metric_key} {fprefix} bootstrap p-value",
            )
            reg.add(
                f"Primary{mtok}{cname}PExpr",
                format_p_expr(pv),
                numeric=pv,
                source_file=src_file,
                source_field=f"{metric_key}.{fprefix}_p_value",
                description=f"Primary H1 Qwen3-8B {metric_key} {fprefix} ACL display p-value expression",
            )

        reg.add(
            f"Primary{mtok}DecisionClass",
            str(row["decision_class"]),
            numeric=None,
            source_file=src_file,
            source_field=f"{metric_key}.decision_class",
            description=f"Pre-registered H1 decision class for {metric_key}",
        )

    # =========================================================================
    # GROUP 3: Full Dose-Response Across All 3 Models & Conditions
    # =========================================================================
    reg.start_group("Dose-Response Summary Across Models, Conditions, and Doses")
    src_dose = "results/analysis/dose_response_summary.csv"
    for model_name in CANONICAL_MODELS:
        mtok = MODEL_TOKENS[model_name]
        cond_specs: list[tuple[str, str, int, str]] = [
            ("closed_book", "none", 0, "Cb"),
            ("oracle", "none", 0, "Oracle"),
        ]
        for n in (1, 2, 4, 8):
            nw = DOSE_WORDS[n]
            cond_specs.append(("rag", "hard_negative", n, f"Hard{nw}"))
            cond_specs.append(("rag", "random_length_matched", n, f"Rand{nw}"))

        for cond, dtype, n, ctok in cond_specs:
            row = dose_idx[(model_name, cond, dtype, n)]
            em = parse_float(row["em_pct"])
            em_lo = parse_float(row["em_ci_low_pct"])
            em_hi = parse_float(row["em_ci_high_pct"])
            f1 = parse_float(row["f1_pct"])
            f1_lo = parse_float(row["f1_ci_low_pct"])
            f1_hi = parse_float(row["f1_ci_high_pct"])
            svalid = parse_float(row["strict_valid_pct"])
            stvalid = parse_float(row["struct_valid_pct"])
            o10_cnt = parse_int(row["over_10_words_only_count"])
            o10_pct = parse_float(row["over_10_words_only_pct"])
            inv_cnt = parse_int(row["invalid_count"])
            sf_prefix = f"{model_name}.{cond}.{dtype}.n{n}"

            reg.add(
                f"Dose{mtok}{ctok}Em",
                fmt_float(em, 2),
                numeric=em,
                source_file=src_dose,
                source_field=f"{sf_prefix}.em_pct",
                description=f"{model_name} {ctok} Exact Match (%)",
            )
            reg.add(
                f"Dose{mtok}{ctok}EmCi",
                fmt_ci(em_lo, em_hi, signed=False),
                numeric=None,
                source_file=src_dose,
                source_field=f"{sf_prefix}.em_ci",
                description=f"{model_name} {ctok} Exact Match 95% CI",
            )
            reg.add(
                f"Dose{mtok}{ctok}Fone",
                fmt_float(f1, 2),
                numeric=f1,
                source_file=src_dose,
                source_field=f"{sf_prefix}.f1_pct",
                description=f"{model_name} {ctok} Token F1 (%)",
            )
            reg.add(
                f"Dose{mtok}{ctok}FoneCi",
                fmt_ci(f1_lo, f1_hi, signed=False),
                numeric=None,
                source_file=src_dose,
                source_field=f"{sf_prefix}.f1_ci",
                description=f"{model_name} {ctok} Token F1 95% CI",
            )
            reg.add(
                f"Dose{mtok}{ctok}ValidPct",
                fmt_float(svalid, 2),
                numeric=svalid,
                source_file=src_dose,
                source_field=f"{sf_prefix}.strict_valid_pct",
                description=f"{model_name} {ctok} strict valid short-answer rate (%)",
            )
            reg.add(
                f"Dose{mtok}{ctok}StructValidPct",
                fmt_float(stvalid, 2),
                numeric=stvalid,
                source_file=src_dose,
                source_field=f"{sf_prefix}.struct_valid_pct",
                description=f"{model_name} {ctok} structural validity rate (%)",
            )
            reg.add(
                f"Dose{mtok}{ctok}OverTenPct",
                fmt_float(o10_pct, 2),
                numeric=o10_pct,
                source_file=src_dose,
                source_field=f"{sf_prefix}.over_10_words_only_pct",
                description=f"{model_name} {ctok} >10-word-only rate (%)",
            )
            reg.add(
                f"Dose{mtok}{ctok}OverTenCount",
                fmt_int(o10_cnt),
                numeric=o10_cnt,
                source_file=src_dose,
                source_field=f"{sf_prefix}.over_10_words_only_count",
                description=f"{model_name} {ctok} >10-word-only row count",
            )
            reg.add(
                f"Dose{mtok}{ctok}InvalidCount",
                fmt_int(inv_cnt),
                numeric=inv_cnt,
                source_file=src_dose,
                source_field=f"{sf_prefix}.invalid_count",
                description=f"{model_name} {ctok} total invalid row count",
            )

            if cond == "rag":
                d_em = parse_float(row["drop_vs_oracle_em_pts"])
                d_em_lo = parse_float(row["drop_vs_oracle_em_ci_low_pts"])
                d_em_hi = parse_float(row["drop_vs_oracle_em_ci_high_pts"])
                d_em_p = parse_float(row["drop_vs_oracle_em_p_value"])
                d_f1 = parse_float(row["drop_vs_oracle_f1_pts"])
                d_f1_lo = parse_float(row["drop_vs_oracle_f1_ci_low_pts"])
                d_f1_hi = parse_float(row["drop_vs_oracle_f1_ci_high_pts"])
                d_f1_p = parse_float(row["drop_vs_oracle_f1_p_value"])

                reg.add(
                    f"Dose{mtok}{ctok}DropEm",
                    fmt_signed(d_em, 2),
                    numeric=d_em,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_em_pts",
                    description=f"{model_name} {ctok} EM drop vs oracle (pts)",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropEmCi",
                    fmt_ci(d_em_lo, d_em_hi, signed=True),
                    numeric=None,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_em_ci",
                    description=f"{model_name} {ctok} EM drop vs oracle 95% CI",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropEmP",
                    fmt_p(d_em_p),
                    numeric=d_em_p,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_em_p_value",
                    description=f"{model_name} {ctok} EM drop vs oracle p-value",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropEmPExpr",
                    format_p_expr(d_em_p),
                    numeric=d_em_p,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_em_p_value",
                    description=f"{model_name} {ctok} EM drop vs oracle ACL display p-value expression",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropFone",
                    fmt_signed(d_f1, 2),
                    numeric=d_f1,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_f1_pts",
                    description=f"{model_name} {ctok} Token F1 drop vs oracle (pts)",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropFoneCi",
                    fmt_ci(d_f1_lo, d_f1_hi, signed=True),
                    numeric=None,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_f1_ci",
                    description=f"{model_name} {ctok} Token F1 drop vs oracle 95% CI",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropFoneP",
                    fmt_p(d_f1_p),
                    numeric=d_f1_p,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_f1_p_value",
                    description=f"{model_name} {ctok} Token F1 drop vs oracle p-value",
                )
                reg.add(
                    f"Dose{mtok}{ctok}DropFonePExpr",
                    format_p_expr(d_f1_p),
                    numeric=d_f1_p,
                    source_file=src_dose,
                    source_field=f"{sf_prefix}.drop_vs_oracle_f1_p_value",
                    description=f"{model_name} {ctok} Token F1 drop vs oracle ACL display p-value expression",
                )

                if dtype == "hard_negative":
                    nw = DOSE_WORDS[n]
                    g_em = parse_float(row["gap_em_pts"])
                    g_em_lo = parse_float(row["gap_em_ci_low_pts"])
                    g_em_hi = parse_float(row["gap_em_ci_high_pts"])
                    g_em_p = parse_float(row["gap_em_p_value"])
                    g_f1 = parse_float(row["gap_f1_pts"])
                    g_f1_lo = parse_float(row["gap_f1_ci_low_pts"])
                    g_f1_hi = parse_float(row["gap_f1_ci_high_pts"])
                    g_f1_p = parse_float(row["gap_f1_p_value"])
                    reg.add(
                        f"Dose{mtok}Gap{nw}Em",
                        fmt_signed(g_em, 2),
                        numeric=g_em,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_em_pts",
                        description=f"{model_name} n={n} hard-vs-random EM gap (pts)",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}EmCi",
                        fmt_ci(g_em_lo, g_em_hi, signed=True),
                        numeric=None,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_em_ci",
                        description=f"{model_name} n={n} hard-vs-random EM gap 95% CI",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}EmP",
                        fmt_p(g_em_p),
                        numeric=g_em_p,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_em_p_value",
                        description=f"{model_name} n={n} hard-vs-random EM gap p-value",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}EmPExpr",
                        format_p_expr(g_em_p),
                        numeric=g_em_p,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_em_p_value",
                        description=f"{model_name} n={n} hard-vs-random EM gap ACL display p-value expression",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}Fone",
                        fmt_signed(g_f1, 2),
                        numeric=g_f1,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_f1_pts",
                        description=f"{model_name} n={n} hard-vs-random F1 gap (pts)",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}FoneCi",
                        fmt_ci(g_f1_lo, g_f1_hi, signed=True),
                        numeric=None,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_f1_ci",
                        description=f"{model_name} n={n} hard-vs-random F1 gap 95% CI",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}FoneP",
                        fmt_p(g_f1_p),
                        numeric=g_f1_p,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_f1_p_value",
                        description=f"{model_name} n={n} hard-vs-random F1 gap p-value",
                    )
                    reg.add(
                        f"Dose{mtok}Gap{nw}FonePExpr",
                        format_p_expr(g_f1_p),
                        numeric=g_f1_p,
                        source_file=src_dose,
                        source_field=f"{sf_prefix}.gap_f1_p_value",
                        description=f"{model_name} n={n} hard-vs-random F1 gap ACL display p-value expression",
                    )

    # =========================================================================
    # GROUP 4: Exploratory Holm Contrasts at n=8 (Scale & Family, EM & F1)
    # =========================================================================
    reg.start_group("Exploratory Holm Contrasts at n=8 (Scale and Family)")
    src_exp = "results/analysis/exploratory_contrasts_holm.csv"
    exp_primary_idx: dict[tuple[str, str], dict[str, str]] = {}
    exp_dose_idx: dict[tuple[str, str], dict[str, str]] = {}
    exp_within_idx: dict[tuple[str, str], dict[str, str]] = {}

    for row in exp_rows:
        rtype = row["row_type"]
        if rtype == "primary_n8_contrast":
            exp_primary_idx[(row["metric"], row["contrast_id"])] = row
        elif rtype == "dose_scale_family_contrast":
            exp_dose_idx[(row["metric"], row["contrast_id"])] = row
        elif rtype == "within_stratum_summary":
            exp_within_idx[(row["metric"], row["contrast_id"])] = row

    scale_family_specs = (
        ("scale_gap", "ScaleGap"),
        ("scale_hard_drop", "ScaleHardDrop"),
        ("scale_random_drop", "ScaleRandDrop"),
        ("family_gap", "FamilyGap"),
        ("family_hard_drop", "FamilyHardDrop"),
        ("family_random_drop", "FamilyRandDrop"),
    )

    for metric_key, mtok in (("exact_match", "Em"), ("token_f1", "Fone")):
        for cid, ctok in scale_family_specs:
            row = exp_primary_idx[(metric_key, cid)]
            est = parse_float(row["estimate_pts"])
            lo = parse_float(row["ci_low_pts"])
            hi = parse_float(row["ci_high_pts"])
            raw_p = parse_float(row["p_value"])
            core_p = parse_optional_float(row["holm_core_gap_p_adj"])
            core_lo = parse_optional_float(row["holm_core_gap_ci_low_pts"])
            core_hi = parse_optional_float(row["holm_core_gap_ci_high_pts"])
            full_p = parse_float(row["holm_full_p_adj"])
            full_lo = parse_float(row["holm_full_ci_low_pts"])
            full_hi = parse_float(row["holm_full_ci_high_pts"])
            full_lvl = 100.0 * parse_float(row["holm_full_ci_level"])
            sf = f"{metric_key}.{cid}"

            reg.add(
                f"Exp{mtok}{ctok}Est",
                fmt_signed_dec(row["estimate_pts"], 2),
                numeric=est,
                source_file=src_exp,
                source_field=f"{sf}.estimate_pts",
                description=f"Exploratory n=8 {metric_key} {cid} estimate (pts)",
            )
            reg.add(
                f"Exp{mtok}{ctok}Ci",
                fmt_ci_dec(row["ci_low_pts"], row["ci_high_pts"]),
                numeric=None,
                source_file=src_exp,
                source_field=f"{sf}.ci",
                description=f"Exploratory n=8 {metric_key} {cid} unadjusted 95% CI",
            )
            reg.add(
                f"Exp{mtok}{ctok}RawP",
                fmt_p(raw_p),
                numeric=raw_p,
                source_file=src_exp,
                source_field=f"{sf}.p_value",
                description=f"Exploratory n=8 {metric_key} {cid} raw p-value",
            )
            reg.add(
                f"Exp{mtok}{ctok}RawPExpr",
                format_p_expr(raw_p),
                numeric=raw_p,
                source_file=src_exp,
                source_field=f"{sf}.p_value",
                description=f"Exploratory n=8 {metric_key} {cid} raw ACL display p-value expression",
            )
            if core_p is not None and core_lo is not None and core_hi is not None:
                reg.add(
                    f"Exp{mtok}{ctok}CoreHolmP",
                    fmt_p(core_p),
                    numeric=core_p,
                    source_file=src_exp,
                    source_field=f"{sf}.holm_core_gap_p_adj",
                    description=f"Exploratory n=8 {metric_key} {cid} Core Gap Holm p_adj (m=5)",
                )
                reg.add(
                    f"Exp{mtok}{ctok}CoreHolmPExpr",
                    format_p_expr(core_p, symbol=r"p_{\text{adj}}"),
                    numeric=core_p,
                    source_file=src_exp,
                    source_field=f"{sf}.holm_core_gap_p_adj",
                    description=f"Exploratory n=8 {metric_key} {cid} Core Gap Holm ACL display p_adj expression (m=5)",
                )
                reg.add(
                    f"Exp{mtok}{ctok}CoreSimCi",
                    fmt_ci_dec(row["holm_core_gap_ci_low_pts"], row["holm_core_gap_ci_high_pts"]),
                    numeric=None,
                    source_file=src_exp,
                    source_field=f"{sf}.holm_core_gap_ci",
                    description=f"Exploratory n=8 {metric_key} {cid} Core Gap Holm step-level CI",
                )
            reg.add(
                f"Exp{mtok}{ctok}FullHolmP",
                fmt_p(full_p),
                numeric=full_p,
                source_file=src_exp,
                source_field=f"{sf}.holm_full_p_adj",
                description=f"Exploratory n=8 {metric_key} {cid} Full Holm p_adj (m=15)",
            )
            reg.add(
                f"Exp{mtok}{ctok}FullHolmPExpr",
                format_p_expr(full_p, symbol=r"p_{\text{adj}}"),
                numeric=full_p,
                source_file=src_exp,
                source_field=f"{sf}.holm_full_p_adj",
                description=f"Exploratory n=8 {metric_key} {cid} Full Holm ACL display p_adj expression (m=15)",
            )
            reg.add(
                f"Exp{mtok}{ctok}FullSimCi",
                fmt_ci_dec(row["holm_full_ci_low_pts"], row["holm_full_ci_high_pts"]),
                numeric=None,
                source_file=src_exp,
                source_field=f"{sf}.holm_full_ci",
                description=f"Exploratory n=8 {metric_key} {cid} Full Holm step-level CI",
            )
            reg.add(
                f"Exp{mtok}{ctok}FullSimLevel",
                fmt_float(full_lvl, 2),
                numeric=round(full_lvl, 4),
                source_file=src_exp,
                source_field=f"{sf}.holm_full_ci_level",
                description=f"Exploratory n=8 {metric_key} {cid} Full Holm simultaneous CI level (%)",
            )

        # Interior doses n in {1, 2, 4} for scale & family contrasts
        for n in (1, 2, 4):
            nw = DOSE_WORDS[n]
            for cid, ctok in scale_family_specs:
                drow = exp_dose_idx[(metric_key, f"{cid}_n{n}")]
                dest = parse_float(drow["estimate_pts"])
                dlo = parse_float(drow["ci_low_pts"])
                dhi = parse_float(drow["ci_high_pts"])
                dp = parse_float(drow["p_value"])
                reg.add(
                    f"ExpDose{mtok}{ctok}{nw}Est",
                    fmt_signed(dest, 2),
                    numeric=dest,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}_n{n}.estimate_pts",
                    description=f"Exploratory n={n} {metric_key} {cid} estimate (pts)",
                )
                reg.add(
                    f"ExpDose{mtok}{ctok}{nw}Ci",
                    fmt_ci(dlo, dhi, signed=True),
                    numeric=None,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}_n{n}.ci",
                    description=f"Exploratory n={n} {metric_key} {cid} 95% CI",
                )
                reg.add(
                    f"ExpDose{mtok}{ctok}{nw}RawP",
                    fmt_p(dp),
                    numeric=dp,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}_n{n}.p_value",
                    description=f"Exploratory n={n} {metric_key} {cid} raw p-value",
                )
                reg.add(
                    f"ExpDose{mtok}{ctok}{nw}RawPExpr",
                    format_p_expr(dp),
                    numeric=dp,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}_n{n}.p_value",
                    description=f"Exploratory n={n} {metric_key} {cid} raw ACL display p-value expression",
                )

    # =========================================================================
    # GROUP 5: Closed-Book Correctness Stratification (All 3 Models)
    # =========================================================================
    reg.start_group("Closed-Book Correctness Stratification (n=8, All Models)")
    for model_name in CANONICAL_MODELS:
        mtok = MODEL_TOKENS[model_name]
        # Stratum counts
        gap_delta_em = exp_primary_idx[("exact_match", f"{model_name}_stratified_gap")]
        n_corr = parse_int(gap_delta_em["n_correct"])
        n_wrong = parse_int(gap_delta_em["n_wrong"])
        reg.add(
            f"Strat{mtok}CorrectN",
            fmt_int(n_corr),
            numeric=n_corr,
            source_file=src_exp,
            source_field=f"{model_name}_stratified_gap.n_correct",
            description=f"{model_name} closed-book correct (EM=1) stratum question count",
        )
        reg.add(
            f"Strat{mtok}WrongN",
            fmt_int(n_wrong),
            numeric=n_wrong,
            source_file=src_exp,
            source_field=f"{model_name}_stratified_gap.n_wrong",
            description=f"{model_name} closed-book wrong (EM=0) stratum question count",
        )

        # Within-stratum summaries (EM & F1)
        for stratum_key, stok in (("closed_book_correct", "Correct"), ("closed_book_wrong", "Wrong")):
            for metric_key, mettok in (("exact_match", "Em"), ("token_f1", "Fone")):
                for stat_key, stattok, is_signed in (
                    ("oracle", "Oracle", False),
                    ("hard_n", "HardEight", False),
                    ("random_n", "RandEight", False),
                    ("hard_drop", "HardDrop", True),
                    ("random_drop", "RandDrop", True),
                    ("gap", "Gap", True),
                ):
                    wcid = f"{model_name}_{stratum_key}_{stat_key}"
                    wrow = exp_within_idx[(metric_key, wcid)]
                    est = parse_float(wrow["estimate_pts"])
                    lo = parse_float(wrow["ci_low_pts"])
                    hi = parse_float(wrow["ci_high_pts"])
                    reg.add(
                        f"Strat{mtok}{stok}{stattok}{mettok}",
                        fmt_signed(est, 2) if is_signed else fmt_float(est, 2),
                        numeric=est,
                        source_file=src_exp,
                        source_field=f"{metric_key}.{wcid}.estimate_pts",
                        description=f"{model_name} {stratum_key} {stat_key} ({metric_key})",
                    )
                    if stat_key in ("hard_drop", "random_drop", "gap"):
                        reg.add(
                            f"Strat{mtok}{stok}{stattok}{mettok}Ci",
                            fmt_ci(lo, hi, signed=True),
                            numeric=None,
                            source_file=src_exp,
                            source_field=f"{metric_key}.{wcid}.ci",
                            description=f"{model_name} {stratum_key} {stat_key} 95% CI ({metric_key})",
                        )

        # Between-stratum contrasts (wrong - correct)
        for metric_key, mettok in (("exact_match", "Em"), ("token_f1", "Fone")):
            for kind_key, ktok in (
                ("stratified_gap", "DeltaGap"),
                ("stratified_hard_drop", "DeltaHardDrop"),
                ("stratified_random_drop", "DeltaRandDrop"),
            ):
                cid = f"{model_name}_{kind_key}"
                srow = exp_primary_idx[(metric_key, cid)]
                est = parse_float(srow["estimate_pts"])
                lo = parse_float(srow["ci_low_pts"])
                hi = parse_float(srow["ci_high_pts"])
                raw_p = parse_float(srow["p_value"])
                core_p = parse_optional_float(srow["holm_core_gap_p_adj"])
                full_p = parse_float(srow["holm_full_p_adj"])
                full_lo = parse_float(srow["holm_full_ci_low_pts"])
                full_hi = parse_float(srow["holm_full_ci_high_pts"])

                reg.add(
                    f"Strat{mtok}{ktok}{mettok}Est",
                    fmt_signed(est, 2),
                    numeric=est,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.estimate_pts",
                    description=f"{model_name} between-stratum {kind_key} ({metric_key})",
                )
                reg.add(
                    f"Strat{mtok}{ktok}{mettok}Ci",
                    fmt_ci(lo, hi, signed=True),
                    numeric=None,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.ci",
                    description=f"{model_name} between-stratum {kind_key} 95% CI ({metric_key})",
                )
                reg.add(
                    f"Strat{mtok}{ktok}{mettok}RawP",
                    fmt_p(raw_p),
                    numeric=raw_p,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.p_value",
                    description=f"{model_name} between-stratum {kind_key} raw p ({metric_key})",
                )
                reg.add(
                    f"Strat{mtok}{ktok}{mettok}RawPExpr",
                    format_p_expr(raw_p),
                    numeric=raw_p,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.p_value",
                    description=f"{model_name} between-stratum {kind_key} raw ACL display p expression ({metric_key})",
                )
                if core_p is not None:
                    reg.add(
                        f"Strat{mtok}{ktok}{mettok}CoreHolmP",
                        fmt_p(core_p),
                        numeric=core_p,
                        source_file=src_exp,
                        source_field=f"{metric_key}.{cid}.holm_core_gap_p_adj",
                        description=f"{model_name} between-stratum {kind_key} Core Holm p_adj ({metric_key})",
                    )
                    reg.add(
                        f"Strat{mtok}{ktok}{mettok}CoreHolmPExpr",
                        format_p_expr(core_p, symbol=r"p_{\text{adj}}"),
                        numeric=core_p,
                        source_file=src_exp,
                        source_field=f"{metric_key}.{cid}.holm_core_gap_p_adj",
                        description=f"{model_name} between-stratum {kind_key} Core Holm ACL display p_adj expression ({metric_key})",
                    )
                reg.add(
                    f"Strat{mtok}{ktok}{mettok}FullHolmP",
                    fmt_p(full_p),
                    numeric=full_p,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.holm_full_p_adj",
                    description=f"{model_name} between-stratum {kind_key} Full Holm p_adj ({metric_key})",
                )
                reg.add(
                    f"Strat{mtok}{ktok}{mettok}FullHolmPExpr",
                    format_p_expr(full_p, symbol=r"p_{\text{adj}}"),
                    numeric=full_p,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.holm_full_p_adj",
                    description=f"{model_name} between-stratum {kind_key} Full Holm ACL display p_adj expression ({metric_key})",
                )
                reg.add(
                    f"Strat{mtok}{ktok}{mettok}FullSimCi",
                    fmt_ci(full_lo, full_hi, signed=True),
                    numeric=None,
                    source_file=src_exp,
                    source_field=f"{metric_key}.{cid}.holm_full_ci",
                    description=f"{model_name} between-stratum {kind_key} Full Holm simultaneous CI ({metric_key})",
                )

    # =========================================================================
    # GROUP 6: Mechanism Diagnostics (Format-Length, Gold-Position, Hardness, Flips)
    # =========================================================================
    reg.start_group("Mechanism Diagnostics: Format-Length, Gold-Position, Retrieval-Hardness, Flips")
    src_mech = "results/analysis/mechanism_diagnostics.csv"

    # Index mechanism rows
    mech_pos_bin: dict[tuple[str, str, str], dict[str, str]] = {}
    mech_tert: dict[tuple[str, str], dict[str, str]] = {}
    mech_thresh: dict[tuple[str, str], dict[str, str]] = {}
    mech_fmt: dict[tuple[str, str], dict[str, str]] = {}

    for row in mech_rows:
        sec = row["section"]
        if sec == "gold_position_bin":
            mech_pos_bin[(row["model"], row["distractor_type"], row["subgroup"])] = row
        elif sec == "retrieval_hardness_tertile":
            mech_tert[(row["model"], row["subgroup"])] = row
        elif sec == "retrieval_hardness_threshold":
            mech_thresh[(row["model"], row["subgroup"])] = row
        elif sec == "format_length_sensitivity":
            mech_fmt[(row["model"], row["subgroup"])] = row

    # 6A. Format-length paired strictly-valid subset + invalid rows containing gold span
    inv_gold_stats: dict[tuple[str, str], tuple[int, int, float]] = {}
    for model_name in CANONICAL_MODELS:
        mtok = MODEL_TOKENS[model_name]
        prow = mech_fmt[(model_name, "paired_strictly_valid_questions_all_seeds")]
        pnotes = _parse_notes_kv(prow["notes"])
        n_valid_q = parse_int(prow["n_units"])
        valid_q_pct = 100.0 * n_valid_q / float(prereg["design"]["n_questions"])
        oracle_em_v = float(pnotes["oracle_em"].rstrip("%"))
        rand_em_v = float(pnotes["random_em"].rstrip("%"))
        hard_em_v = parse_float(prow["em_pct"])
        hd_v = parse_float(prow["hard_drop_em_pts"])
        hd_v_lo = parse_float(prow["hard_drop_em_ci_low_pts"])
        hd_v_hi = parse_float(prow["hard_drop_em_ci_high_pts"])
        rd_v = parse_float(prow["random_drop_em_pts"])
        rd_v_lo = parse_float(prow["random_drop_em_ci_low_pts"])
        rd_v_hi = parse_float(prow["random_drop_em_ci_high_pts"])
        gap_v = parse_float(prow["gap_em_pts"])
        gap_v_lo = parse_float(prow["gap_em_ci_low_pts"])
        gap_v_hi = parse_float(prow["gap_em_ci_high_pts"])
        hd_f1_v = parse_float(prow["hard_drop_f1_pts"])
        rd_f1_v = parse_float(prow["random_drop_f1_pts"])
        gap_f1_v = parse_float(prow["gap_f1_pts"])

        reg.add(
            f"MechValid{mtok}N",
            fmt_int(n_valid_q),
            numeric=n_valid_q,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid_questions_all_seeds.n_units",
            description=f"{model_name} paired strictly-valid (<=10w across oracle+all seeds) question count",
        )
        reg.add(
            f"MechValid{mtok}Pct",
            fmt_float(valid_q_pct, 1),
            numeric=round(valid_q_pct, 2),
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid_questions_all_seeds.pct_of_500",
            description=f"{model_name} paired strictly-valid question percentage of N=500",
        )
        reg.add(
            f"MechValid{mtok}OracleEm",
            fmt_float(oracle_em_v, 2),
            numeric=oracle_em_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.oracle_em",
            description=f"{model_name} strictly-valid subset Oracle EM (%)",
        )
        reg.add(
            f"MechValid{mtok}HardEm",
            fmt_float(hard_em_v, 2),
            numeric=hard_em_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.hard_em",
            description=f"{model_name} strictly-valid subset Hard n=8 EM (%)",
        )
        reg.add(
            f"MechValid{mtok}RandEm",
            fmt_float(rand_em_v, 2),
            numeric=rand_em_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.random_em",
            description=f"{model_name} strictly-valid subset Random n=8 EM (%)",
        )
        reg.add(
            f"MechValid{mtok}HardDropEm",
            fmt_signed(hd_v, 2),
            numeric=hd_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.hard_drop_em_pts",
            description=f"{model_name} strictly-valid subset Hard Drop EM (pts)",
        )
        reg.add(
            f"MechValid{mtok}HardDropEmCi",
            fmt_ci(hd_v_lo, hd_v_hi, signed=True),
            numeric=None,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.hard_drop_em_ci",
            description=f"{model_name} strictly-valid subset Hard Drop EM 95% CI",
        )
        reg.add(
            f"MechValid{mtok}RandDropEm",
            fmt_signed(rd_v, 2),
            numeric=rd_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.random_drop_em_pts",
            description=f"{model_name} strictly-valid subset Random Drop EM (pts)",
        )
        reg.add(
            f"MechValid{mtok}RandDropEmCi",
            fmt_ci(rd_v_lo, rd_v_hi, signed=True),
            numeric=None,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.random_drop_em_ci",
            description=f"{model_name} strictly-valid subset Random Drop EM 95% CI",
        )
        reg.add(
            f"MechValid{mtok}GapEm",
            fmt_signed(gap_v, 2),
            numeric=gap_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.gap_em_pts",
            description=f"{model_name} strictly-valid subset Gap EM (pts)",
        )
        reg.add(
            f"MechValid{mtok}GapEmCi",
            fmt_ci(gap_v_lo, gap_v_hi, signed=True),
            numeric=None,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.gap_em_ci",
            description=f"{model_name} strictly-valid subset Gap EM 95% CI",
        )
        reg.add(
            f"MechValid{mtok}HardDropFone",
            fmt_signed(hd_f1_v, 2),
            numeric=hd_f1_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.hard_drop_f1_pts",
            description=f"{model_name} strictly-valid subset Hard Drop F1 (pts)",
        )
        reg.add(
            f"MechValid{mtok}RandDropFone",
            fmt_signed(rd_f1_v, 2),
            numeric=rd_f1_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.random_drop_f1_pts",
            description=f"{model_name} strictly-valid subset Random Drop F1 (pts)",
        )
        reg.add(
            f"MechValid{mtok}GapFone",
            fmt_signed(gap_f1_v, 2),
            numeric=gap_f1_v,
            source_file=src_mech,
            source_field=f"{model_name}.paired_strictly_valid.gap_f1_pts",
            description=f"{model_name} strictly-valid subset Gap F1 (pts)",
        )

        # Invalid-rows-containing-gold counts & percentages across conditions
        for sub_prefix, ctok in (
            ("oracle", "Oracle"),
            ("hard_negative_n8", "HardEight"),
            ("random_length_matched_n8", "RandEight"),
        ):
            arow = mech_fmt[(model_name, f"{sub_prefix}::all_rows")]
            anotes = _parse_notes_kv(arow["notes"])
            gold_cnt_str, inv_tot_str = anotes["invalid_with_gold_span"].split("/")
            gold_cnt = int(gold_cnt_str)
            inv_tot = int(inv_tot_str)
            gold_pct = 100.0 * gold_cnt / inv_tot
            inv_f1 = float(anotes["invalid_f1"].rstrip("%"))
            inv_gold_stats[(model_name, sub_prefix)] = (gold_cnt, inv_tot, gold_pct)

            reg.add(
                f"MechInvGold{mtok}{ctok}Count",
                fmt_int(gold_cnt),
                numeric=gold_cnt,
                source_file=src_mech,
                source_field=f"{model_name}.{sub_prefix}::all_rows.invalid_with_gold_span_num",
                description=f"{model_name} {sub_prefix} invalid (>10w) rows containing exact gold span",
            )
            reg.add(
                f"MechInvGold{mtok}{ctok}Total",
                fmt_int(inv_tot),
                numeric=inv_tot,
                source_file=src_mech,
                source_field=f"{model_name}.{sub_prefix}::all_rows.invalid_with_gold_span_den",
                description=f"{model_name} {sub_prefix} total invalid rows",
            )
            reg.add(
                f"MechInvGold{mtok}{ctok}Pct",
                fmt_float(gold_pct, 2),
                numeric=round(gold_pct, 4),
                source_file=src_mech,
                source_field=f"{model_name}.{sub_prefix}::all_rows.invalid_with_gold_span_pct",
                description=f"{model_name} {sub_prefix} % of invalid rows containing gold span",
            )
            reg.add(
                f"MechInv{mtok}{ctok}Fone",
                fmt_float(inv_f1, 2),
                numeric=inv_f1,
                source_file=src_mech,
                source_field=f"{model_name}.{sub_prefix}::all_rows.invalid_f1",
                description=f"{model_name} {sub_prefix} Token F1 on invalid (>10w) rows (%)",
            )

    # 6B. Gold-position Early / Middle / Late & Middle-minus-Edge
    early_n = parse_int(mech_pos_bin[("Qwen3-8B", "hard_negative", "Early (Slots 1-3)")]["n_units"])
    mid_n = parse_int(mech_pos_bin[("Qwen3-8B", "hard_negative", "Middle (Slots 4-6)")]["n_units"])
    late_n = parse_int(mech_pos_bin[("Qwen3-8B", "hard_negative", "Late (Slots 7-9)")]["n_units"])
    reg.add(
        "MechPosEarlyN",
        fmt_int(early_n),
        numeric=early_n,
        source_file=src_mech,
        source_field="gold_position_bin.Early.n_units",
        description="Question-seed draws with gold in Early slots 1-3 at n=8",
    )
    reg.add(
        "MechPosMiddleN",
        fmt_int(mid_n),
        numeric=mid_n,
        source_file=src_mech,
        source_field="gold_position_bin.Middle.n_units",
        description="Question-seed draws with gold in Middle slots 4-6 at n=8",
    )
    reg.add(
        "MechPosLateN",
        fmt_int(late_n),
        numeric=late_n,
        source_file=src_mech,
        source_field="gold_position_bin.Late.n_units",
        description="Question-seed draws with gold in Late slots 7-9 at n=8",
    )

    pos_summary_rows: list[dict[str, Any]] = []
    for model_name in CANONICAL_MODELS:
        mtok = MODEL_TOKENS[model_name]
        for dtype, dtok in (("hard_negative", "Hard"), ("random_length_matched", "Rand")):
            e_row = mech_pos_bin[(model_name, dtype, "Early (Slots 1-3)")]
            m_row = mech_pos_bin[(model_name, dtype, "Middle (Slots 4-6)")]
            l_row = mech_pos_bin[(model_name, dtype, "Late (Slots 7-9)")]
            e_em, m_em, l_em = parse_float(e_row["em_pct"]), parse_float(m_row["em_pct"]), parse_float(l_row["em_pct"])
            e_f1, m_f1, l_f1 = parse_float(e_row["f1_pct"]), parse_float(m_row["f1_pct"]), parse_float(l_row["f1_pct"])
            me_em = m_em - 0.5 * (e_em + l_em)
            me_f1 = m_f1 - 0.5 * (e_f1 + l_f1)
            pos_summary_rows.append(
                {
                    "model": model_name,
                    "dtype": dtype,
                    "early_em": e_em,
                    "middle_em": m_em,
                    "late_em": l_em,
                    "mid_edge_em": me_em,
                    "early_f1": e_f1,
                    "middle_f1": m_f1,
                    "late_f1": l_f1,
                    "mid_edge_f1": me_f1,
                }
            )
            for btok, val_em, val_f1, bsrc in (
                ("Early", e_em, e_f1, "Early"),
                ("Middle", m_em, m_f1, "Middle"),
                ("Late", l_em, l_f1, "Late"),
            ):
                reg.add(
                    f"MechPos{mtok}{dtok}{btok}Em",
                    fmt_float(val_em, 2),
                    numeric=val_em,
                    source_file=src_mech,
                    source_field=f"gold_position_bin.{model_name}.{dtype}.{bsrc}.em_pct",
                    description=f"{model_name} {dtype} {bsrc} gold-position EM (%)",
                )
                reg.add(
                    f"MechPos{mtok}{dtok}{btok}Fone",
                    fmt_float(val_f1, 2),
                    numeric=val_f1,
                    source_file=src_mech,
                    source_field=f"gold_position_bin.{model_name}.{dtype}.{bsrc}.f1_pct",
                    description=f"{model_name} {dtype} {bsrc} gold-position F1 (%)",
                )
            reg.add(
                f"MechPos{mtok}{dtok}MidEdgeEm",
                fmt_signed(me_em, 2),
                numeric=round(me_em, 4),
                source_file=src_mech,
                source_field=f"gold_position_bin.{model_name}.{dtype}.middle_minus_edge_em",
                description=f"{model_name} {dtype} Middle-minus-Edge EM penalty (pts)",
            )
            reg.add(
                f"MechPos{mtok}{dtok}MidEdgeFone",
                fmt_signed(me_f1, 2),
                numeric=round(me_f1, 4),
                source_file=src_mech,
                source_field=f"gold_position_bin.{model_name}.{dtype}.middle_minus_edge_f1",
                description=f"{model_name} {dtype} Middle-minus-Edge F1 penalty (pts)",
            )

    # 6C. Retrieval-hardness tertiles & threshold
    tertile_specs = (
        ("Tertile 1 (Lowest Similarity)", "Low"),
        ("Tertile 2 (Middle Similarity)", "Mid"),
        ("Tertile 3 (Highest Similarity)", "High"),
    )
    for subgroup, ttok in tertile_specs:
        q8_t = mech_tert[("Qwen3-8B", subgroup)]
        reg.add(
            f"MechTert{ttok}N",
            fmt_int(parse_int(q8_t["n_units"])),
            numeric=parse_int(q8_t["n_units"]),
            source_file=src_mech,
            source_field=f"retrieval_hardness_tertile.{subgroup}.n_units",
            description=f"Question count in retrieval-hardness {subgroup}",
        )
        reg.add(
            f"MechTert{ttok}CosMean",
            fmt_float(parse_float(q8_t["score_mean"]), 4),
            numeric=parse_float(q8_t["score_mean"]),
            source_file=src_mech,
            source_field=f"retrieval_hardness_tertile.{subgroup}.score_mean",
            description=f"Mean hard-negative cosine similarity in {subgroup}",
        )
        for model_name in CANONICAL_MODELS:
            mtok = MODEL_TOKENS[model_name]
            trow = mech_tert[(model_name, subgroup)]
            hd = parse_float(trow["hard_drop_em_pts"])
            rd = parse_float(trow["random_drop_em_pts"])
            gap = parse_float(trow["gap_em_pts"])
            gap_lo = parse_float(trow["gap_em_ci_low_pts"])
            gap_hi = parse_float(trow["gap_em_ci_high_pts"])
            gap_f1 = parse_float(trow["gap_f1_pts"])
            reg.add(
                f"MechTert{mtok}{ttok}HardDropEm",
                fmt_signed(hd, 2),
                numeric=hd,
                source_file=src_mech,
                source_field=f"retrieval_hardness_tertile.{model_name}.{subgroup}.hard_drop_em_pts",
                description=f"{model_name} {subgroup} Hard Drop EM (pts)",
            )
            reg.add(
                f"MechTert{mtok}{ttok}RandDropEm",
                fmt_signed(rd, 2),
                numeric=rd,
                source_file=src_mech,
                source_field=f"retrieval_hardness_tertile.{model_name}.{subgroup}.random_drop_em_pts",
                description=f"{model_name} {subgroup} Random Drop EM (pts)",
            )
            reg.add(
                f"MechTert{mtok}{ttok}GapEm",
                fmt_signed(gap, 2),
                numeric=gap,
                source_file=src_mech,
                source_field=f"retrieval_hardness_tertile.{model_name}.{subgroup}.gap_em_pts",
                description=f"{model_name} {subgroup} Gap EM (pts)",
            )
            reg.add(
                f"MechTert{mtok}{ttok}GapEmCi",
                fmt_ci(gap_lo, gap_hi, signed=True),
                numeric=None,
                source_file=src_mech,
                source_field=f"retrieval_hardness_tertile.{model_name}.{subgroup}.gap_em_ci",
                description=f"{model_name} {subgroup} Gap EM 95% CI",
            )
            reg.add(
                f"MechTert{mtok}{ttok}GapFone",
                fmt_signed(gap_f1, 2),
                numeric=gap_f1,
                source_file=src_mech,
                source_field=f"retrieval_hardness_tertile.{model_name}.{subgroup}.gap_f1_pts",
                description=f"{model_name} {subgroup} Gap F1 (pts)",
            )

    reg.add(
        "MechThreshCutoff",
        fmt_float(WEAK_POOL_COSINE_CUTOFF, 2),
        numeric=WEAK_POOL_COSINE_CUTOFF,
        source_file="results/analysis/mechanism_diagnostics.csv",
        source_field="retrieval_hardness_threshold.cutoff",
        description="Post-hoc exploratory mean cosine similarity cut-off separating weak (<0.30) and strong (>=0.30) hard pools",
    )

    thresh_specs = (
        ("Threshold < 0.30 (Weak Hard Pool)", "Weak"),
        ("Threshold >= 0.30 (Strong Hard Pool)", "Strong"),
    )
    for subgroup, ltok in thresh_specs:
        q8_th = mech_thresh[("Qwen3-8B", subgroup)]
        reg.add(
            f"MechThresh{ltok}N",
            fmt_int(parse_int(q8_th["n_units"])),
            numeric=parse_int(q8_th["n_units"]),
            source_file=src_mech,
            source_field=f"retrieval_hardness_threshold.{subgroup}.n_units",
            description=f"Question count for {subgroup}",
        )
        reg.add(
            f"MechThresh{ltok}CosMean",
            fmt_float(parse_float(q8_th["score_mean"]), 4),
            numeric=parse_float(q8_th["score_mean"]),
            source_file=src_mech,
            source_field=f"retrieval_hardness_threshold.{subgroup}.score_mean",
            description=f"Mean hard-negative cosine similarity for {subgroup}",
        )
        for model_name in CANONICAL_MODELS:
            mtok = MODEL_TOKENS[model_name]
            th_row = mech_thresh[(model_name, subgroup)]
            hd = parse_float(th_row["hard_drop_em_pts"])
            hd_lo = parse_float(th_row["hard_drop_em_ci_low_pts"])
            hd_hi = parse_float(th_row["hard_drop_em_ci_high_pts"])
            rd = parse_float(th_row["random_drop_em_pts"])
            rd_lo = parse_float(th_row["random_drop_em_ci_low_pts"])
            rd_hi = parse_float(th_row["random_drop_em_ci_high_pts"])
            gap = parse_float(th_row["gap_em_pts"])
            gap_lo = parse_float(th_row["gap_em_ci_low_pts"])
            gap_hi = parse_float(th_row["gap_em_ci_high_pts"])
            gap_f1 = parse_float(th_row["gap_f1_pts"])
            reg.add(
                f"MechThresh{mtok}{ltok}HardDropEm",
                fmt_signed(hd, 2),
                numeric=hd,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.hard_drop_em_pts",
                description=f"{model_name} {subgroup} Hard Drop EM (pts)",
            )
            reg.add(
                f"MechThresh{mtok}{ltok}HardDropEmCi",
                fmt_ci(hd_lo, hd_hi, signed=True),
                numeric=None,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.hard_drop_em_ci",
                description=f"{model_name} {subgroup} Hard Drop EM 95% CI",
            )
            reg.add(
                f"MechThresh{mtok}{ltok}RandDropEm",
                fmt_signed(rd, 2),
                numeric=rd,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.random_drop_em_pts",
                description=f"{model_name} {subgroup} Random Drop EM (pts)",
            )
            reg.add(
                f"MechThresh{mtok}{ltok}RandDropEmCi",
                fmt_ci(rd_lo, rd_hi, signed=True),
                numeric=None,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.random_drop_em_ci",
                description=f"{model_name} {subgroup} Random Drop EM 95% CI",
            )
            reg.add(
                f"MechThresh{mtok}{ltok}GapEm",
                fmt_signed(gap, 2),
                numeric=gap,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.gap_em_pts",
                description=f"{model_name} {subgroup} Gap EM (pts)",
            )
            reg.add(
                f"MechThresh{mtok}{ltok}GapEmCi",
                fmt_ci(gap_lo, gap_hi, signed=True),
                numeric=None,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.gap_em_ci",
                description=f"{model_name} {subgroup} Gap EM 95% CI",
            )
            reg.add(
                f"MechThresh{mtok}{ltok}GapFone",
                fmt_signed(gap_f1, 2),
                numeric=gap_f1,
                source_file=src_mech,
                source_field=f"retrieval_hardness_threshold.{model_name}.{subgroup}.gap_f1_pts",
                description=f"{model_name} {subgroup} Gap F1 (pts)",
            )

    # Same-article vs. cross-article hard-negative composition (n=8 drawn slots across seeds 0-2)
    hard_art_stats = _compute_hard_pool_article_stats(repo_root, cutoff=WEAK_POOL_COSINE_CUTOFF)
    src_frozen_art = "data/frozen/main.json + data/frozen/main_seed{0,1,2}.jsonl"
    for pool_tok in ("Overall", "Strong", "Weak"):
        st = hard_art_stats[pool_tok]
        reg.add(
            f"HardPool{pool_tok}SameArtPct",
            fmt_float(st["same_pct"], 2),
            numeric=round(float(st["same_pct"]), 4),
            source_file=src_frozen_art,
            source_field=f"{pool_tok.lower()}.same_article_pct",
            description=f"Same-article hard-negative distractor percentage at n=8 ({pool_tok.lower()} pool)",
        )
        reg.add(
            f"HardPool{pool_tok}CrossArtPct",
            fmt_float(st["cross_pct"], 2),
            numeric=round(float(st["cross_pct"]), 4),
            source_file=src_frozen_art,
            source_field=f"{pool_tok.lower()}.cross_article_pct",
            description=f"Cross-article hard-negative distractor percentage at n=8 ({pool_tok.lower()} pool)",
        )
        reg.add(
            f"HardPool{pool_tok}SameArtCount",
            fmt_int(st["same_count"]),
            numeric=int(st["same_count"]),
            source_file=src_frozen_art,
            source_field=f"{pool_tok.lower()}.same_article_slots",
            description=f"Same-article hard-negative distractor slot count at n=8 ({pool_tok.lower()} pool)",
        )
        reg.add(
            f"HardPool{pool_tok}CrossArtCount",
            fmt_int(st["cross_count"]),
            numeric=int(st["cross_count"]),
            source_file=src_frozen_art,
            source_field=f"{pool_tok.lower()}.cross_article_slots",
            description=f"Cross-article hard-negative distractor slot count at n=8 ({pool_tok.lower()} pool)",
        )
        reg.add(
            f"HardPool{pool_tok}TotalSlots",
            fmt_int(st["total_slots"]),
            numeric=int(st["total_slots"]),
            source_file=src_frozen_art,
            source_field=f"{pool_tok.lower()}.total_slots",
            description=f"Total n=8 hard-negative distractor slots across seeds 0-2 ({pool_tok.lower()} pool)",
        )

    # 6D. Qualitative flip pool counts (computed directly from results/Qwen3-8B__*.jsonl + flipped_items.csv)
    flip_counts = _compute_qwen8_flip_pool_counts(repo_root)
    sampled_n = len(flip_csv_rows)
    sampled_rand_all_correct = sum(
        1 for r in flip_csv_rows if math.isclose(parse_float(r["random_n8_mean_em"]), 1.0, abs_tol=1e-6)
    )
    src_flips = "results/Qwen3-8B__*.jsonl + results/analysis/flipped_items.csv"
    reg.add(
        "FlipOracleCorrectN",
        fmt_int(flip_counts["oracle_correct"]),
        numeric=flip_counts["oracle_correct"],
        source_file=src_flips,
        source_field="count(oracle_em==1)",
        description="Qwen3-8B oracle-correct questions out of N=500",
    )
    reg.add(
        "FlipAnySeedN",
        fmt_int(flip_counts["any_seed_flips"]),
        numeric=flip_counts["any_seed_flips"],
        source_file=src_flips,
        source_field="count(oracle_em==1 & hard_n8_mean_em<1)",
        description="Qwen3-8B oracle-correct questions failing >=1 hard n=8 seed",
    )
    reg.add(
        "FlipStrictThreeSeedN",
        fmt_int(flip_counts["strict_three_seed_flips"]),
        numeric=flip_counts["strict_three_seed_flips"],
        source_file=src_flips,
        source_field="count(oracle_em==1 & hard_n8_mean_em==0)",
        description="Qwen3-8B strict 3-seed flipped questions (oracle=1, hard=0/3)",
    )
    reg.add(
        "FlipStrictOfAllPct",
        fmt_float(100.0 * flip_counts["strict_three_seed_flips"] / flip_counts["n_total"], 2),
        numeric=round(100.0 * flip_counts["strict_three_seed_flips"] / flip_counts["n_total"], 4),
        source_file=src_flips,
        source_field="100*strict_three_seed_flips/500",
        description="Strict 3-seed flips as % of all 500 questions",
    )
    reg.add(
        "FlipStrictOfOraclePct",
        fmt_float(100.0 * flip_counts["strict_three_seed_flips"] / flip_counts["oracle_correct"], 2),
        numeric=round(
            100.0 * flip_counts["strict_three_seed_flips"] / flip_counts["oracle_correct"], 4
        ),
        source_file=src_flips,
        source_field="100*strict_three_seed_flips/oracle_correct",
        description="Strict 3-seed flips as % of oracle-correct questions",
    )
    reg.add(
        "FlipStrictRandAllCorrectN",
        fmt_int(flip_counts["strict_rand_all_correct"]),
        numeric=flip_counts["strict_rand_all_correct"],
        source_file=src_flips,
        source_field="count(oracle_em==1 & hard_n8_mean_em==0 & random_n8_mean_em==1)",
        description="Strict 3-seed pure semantic flips (hard=0/3 and random=3/3)",
    )
    reg.add(
        "FlipStrictRandPosN",
        fmt_int(flip_counts["strict_rand_pos"]),
        numeric=flip_counts["strict_rand_pos"],
        source_file=src_flips,
        source_field="count(oracle_em==1 & hard_n8_mean_em==0 & random_n8_mean_em>0)",
        description="Strict 3-seed flips where random control succeeds on >=1 seed",
    )
    reg.add(
        "FlipAnyRandAllCorrectN",
        fmt_int(flip_counts["any_rand_all_correct"]),
        numeric=flip_counts["any_rand_all_correct"],
        source_file=src_flips,
        source_field="count(oracle_em==1 & hard_n8_mean_em<1 & random_n8_mean_em==1)",
        description="Any-seed hard flips where random n=8 achieves 100% EM across all 3 seeds",
    )
    reg.add(
        "FlipAnyRandGtHardN",
        fmt_int(flip_counts["any_rand_gt_hard"]),
        numeric=flip_counts["any_rand_gt_hard"],
        source_file=src_flips,
        source_field="count(oracle_em==1 & hard_n8_mean_em<random_n8_mean_em)",
        description="Any-seed hard flips where random n=8 outperforms hard n=8",
    )
    reg.add(
        "FlipSampledN",
        fmt_int(sampled_n),
        numeric=sampled_n,
        source_file="results/analysis/flipped_items.csv",
        source_field="row_count",
        description="Deterministic qualitative review sample size",
    )
    reg.add(
        "FlipSampledRandAllCorrectN",
        fmt_int(sampled_rand_all_correct),
        numeric=sampled_rand_all_correct,
        source_file="results/analysis/flipped_items.csv",
        source_field="count(random_n8_mean_em==1.0)",
        description="Pure semantic flips (random_n8_mean_em==1.0) inside 20-item review sample",
    )

    # 20-item qualitative flip taxonomy counts (mutually exclusive Option A majority-seed rule)
    _, flip_tax_counts = classify_flipped_items_20(flip_csv_rows)
    reg.add(
        "FlipTaxSubN",
        fmt_plain_int(flip_tax_counts[FLIP_TAX_SUB]),
        numeric=int(flip_tax_counts[FLIP_TAX_SUB]),
        source_file="results/analysis/flipped_items.csv",
        source_field="taxonomy_option_a.sibling_entity_substitution",
        description="20-item strict flip sample count: Sibling-Entity / Attribute Substitution",
    )
    reg.add(
        "FlipTaxVerboseN",
        fmt_plain_int(flip_tax_counts[FLIP_TAX_VERBOSE]),
        numeric=int(flip_tax_counts[FLIP_TAX_VERBOSE]),
        source_file="results/analysis/flipped_items.csv",
        source_field="taxonomy_option_a.verbose_clause_copying",
        description="20-item strict flip sample count: Verbose Clause Copying (>10w)",
    )
    reg.add(
        "FlipTaxBoundaryN",
        fmt_plain_int(flip_tax_counts[FLIP_TAX_BOUNDARY]),
        numeric=int(flip_tax_counts[FLIP_TAX_BOUNDARY]),
        source_file="results/analysis/flipped_items.csv",
        source_field="taxonomy_option_a.span_boundary_over_extension_or_truncation",
        description="20-item strict flip sample count: Span-Boundary Over-Extension / Truncation",
    )
    reg.add(
        "FlipTaxParaphraseN",
        fmt_plain_int(flip_tax_counts[FLIP_TAX_PARAPHRASE]),
        numeric=int(flip_tax_counts[FLIP_TAX_PARAPHRASE]),
        source_file="results/analysis/flipped_items.csv",
        source_field="taxonomy_option_a.paraphrase_or_morphological_variant",
        description="20-item strict flip sample count: Paraphrase / Morphological Variant",
    )

    # =========================================================================
    # BUILD 6 PUBLICATION-READY BOOKTABS LATEX TABLES
    # =========================================================================
    tables: dict[str, str] = {
        "tab1_h1_primary.tex": _render_tab1_h1_primary(h1_by_metric),
        "tab2_dose_response.tex": _render_tab2_dose_response(dose_idx),
        "tab3_exploratory_summary.tex": _render_tab3_exploratory_summary(exp_primary_idx),
        "tab3b_exploratory_full_appendix.tex": _render_tab3b_exploratory_full(exp_rows),
        "tab4_mechanisms.tex": _render_tab4_mechanisms(
            dose_idx, mech_fmt, inv_gold_stats, pos_summary_rows
        ),
        "tab5_failure_taxonomy.tex": _render_tab5_failure_taxonomy(flip_csv_rows),
    }

    return reg, tables


def _render_tab1_h1_primary(h1_by_metric: dict[str, dict[str, str]]) -> str:
    rows_tex: list[str] = []
    for metric_key, label in (("exact_match", "Exact Match (Primary)"), ("token_f1", "Token F1 (Secondary)")):
        r = h1_by_metric[metric_key]
        oracle = fmt_float(parse_float(r["oracle_pct"]), 2)
        hard = fmt_float(parse_float(r["hard_n8_pct"]), 2)
        rand = fmt_float(parse_float(r["random_n8_pct"]), 2)
        hd = f"{fmt_signed(parse_float(r['hard_drop_pts']), 2)} {fmt_ci(parse_float(r['hard_drop_ci_low_pts']), parse_float(r['hard_drop_ci_high_pts']))}"
        hd_p_expr = format_p_expr(parse_float(r["hard_drop_p_value"]))
        rd = f"{fmt_signed(parse_float(r['random_drop_pts']), 2)} {fmt_ci(parse_float(r['random_drop_ci_low_pts']), parse_float(r['random_drop_ci_high_pts']))}"
        rd_p_expr = format_p_expr(parse_float(r["random_drop_p_value"]))
        gap = f"{fmt_signed(parse_float(r['gap_pts']), 2)} {fmt_ci(parse_float(r['gap_ci_low_pts']), parse_float(r['gap_ci_high_pts']))}"
        gap_p_expr = format_p_expr(parse_float(r["gap_p_value"]))
        dcls = latex_escape(r["decision_class"])
        rows_tex.append(
            f"{label} & {oracle} & {hard} & {rand} & \\textbf{{{hd}}} ({hd_p_expr}) & "
            f"{rd} ({rd_p_expr}) & \\textbf{{{gap}}} ({gap_p_expr}) & {dcls} \\\\"
        )

    return "\n".join(
        [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lrrrcccc}",
            "\\toprule",
            "\\textbf{Metric} & \\textbf{Oracle} & \\textbf{Hard $n{=}8$} & \\textbf{Rand $n{=}8$} & "
            "\\textbf{Hard Drop [95\\% CI]} & \\textbf{Rand Drop [95\\% CI]} & \\textbf{Gap (Rand$-$Hard) [95\\% CI]} & \\textbf{Class} \\\\",
            "\\midrule",
            *rows_tex,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{Pre-registered primary hypothesis H1 on Qwen3-8B at $n{=}8$ "
            "($N{=}500$, 3 distractor seeds averaged per question, 10,000 paired bootstrap resamples; "
            "$p < 0.0001$ indicates zero exceedances at $B{=}10{,}000$). "
            "Both pre-registered criteria (Hard Drop $\\ge 5.0$ pts, Gap $\\ge 3.0$ pts, 95\\% CIs $> 0$) "
            "pass on both metrics (Decision Class (i)).}",
            "\\label{tab:h1_primary}",
            "\\end{table*}",
            "",
        ]
    )


def _render_tab2_dose_response(
    dose_idx: dict[tuple[str, str, str, int], dict[str, str]],
) -> str:
    body: list[str] = []
    for idx, model_name in enumerate(CANONICAL_MODELS):
        if idx > 0:
            body.append("\\midrule")
        mdisp = latex_escape(MODEL_DISPLAY[model_name])
        cb = dose_idx[(model_name, "closed_book", "none", 0)]
        ora = dose_idx[(model_name, "oracle", "none", 0)]

        body.append(
            f"\\multirow{{6}}{{*}}{{\\textbf{{{mdisp}}}}} & Closed-book & "
            f"{fmt_float(parse_float(cb['em_pct']), 2)} & {fmt_float(parse_float(cb['f1_pct']), 2)} & "
            f"-- & -- & -- & -- & -- & {fmt_float(parse_float(cb['strict_valid_pct']), 2)} & -- \\\\"
        )
        body.append(
            f" & Oracle ($n{{=}}0$) & "
            f"{fmt_float(parse_float(ora['em_pct']), 2)} & {fmt_float(parse_float(ora['f1_pct']), 2)} & "
            f"-- & -- & -- & -- & -- & {fmt_float(parse_float(ora['strict_valid_pct']), 2)} & -- \\\\"
        )
        for n in (1, 2, 4, 8):
            h = dose_idx[(model_name, "rag", "hard_negative", n)]
            r = dose_idx[(model_name, "rag", "random_length_matched", n)]
            gap_str = fmt_signed(parse_float(h["gap_em_pts"]), 2)
            if n == 8:
                gap_cell = f"\\textbf{{{gap_str}}}"
            else:
                gap_cell = gap_str
            body.append(
                f" & $n{{=}}{n}$ & "
                f"{fmt_float(parse_float(h['em_pct']), 2)} & {fmt_float(parse_float(h['f1_pct']), 2)} & "
                f"{fmt_float(parse_float(r['em_pct']), 2)} & {fmt_float(parse_float(r['f1_pct']), 2)} & "
                f"{fmt_signed(parse_float(h['drop_vs_oracle_em_pts']), 2)} & "
                f"{fmt_signed(parse_float(r['drop_vs_oracle_em_pts']), 2)} & "
                f"{gap_cell} & "
                f"{fmt_float(parse_float(h['strict_valid_pct']), 2)} & "
                f"{fmt_float(parse_float(r['strict_valid_pct']), 2)} \\\\"
            )

    return "\n".join(
        [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\footnotesize",
            "\\renewcommand{\\arraystretch}{0.93}",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llrrrrrrrrr}",
            "\\toprule",
            " & & \\multicolumn{2}{c}{\\textbf{Hard / Baseline (\\%)}} & "
            "\\multicolumn{2}{c}{\\textbf{Random Ctrl (\\%)}} & "
            "\\multicolumn{3}{c}{\\textbf{EM Contrasts (pts)}} & "
            "\\multicolumn{2}{c}{\\textbf{Strict Valid (\\%)}} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\\cmidrule(lr){10-11}",
            "\\textbf{Model} & \\textbf{Condition} & \\textbf{EM} & \\textbf{F1} & "
            "\\textbf{EM} & \\textbf{F1} & \\textbf{Hard Drop} & \\textbf{Rand Drop} & \\textbf{Gap} & "
            "\\textbf{Hard/Base} & \\textbf{Rand} \\\\",
            "\\midrule",
            *body,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{Full dose--response trajectory across all three models ($N{=}500$; "
            "3 distractor seeds averaged per question for $n\\in\\{1,2,4,8\\}$). "
            "Drops are Oracle minus RAG EM (positive = loss); Gap is Random minus Hard EM "
            "(positive = greater topical interference); Strict Valid is the share satisfying "
            "$\\le 10$ words without boilerplate prefixes. "
            "Bold highlights the primary $n{=}8$ dose; Llama-3.1-8B abbreviates Llama-3.1-8B-Instruct.}",
            "\\label{tab:dose_response}",
            "\\end{table*}",
            "",
        ]
    )


def _render_tab3_exploratory_summary(
    exp_primary_idx: dict[tuple[str, str], dict[str, str]],
) -> str:
    groups = (
        (
            "Scale: Qwen3-4B $-$ Qwen3-8B",
            (
                ("scale_gap", "Gap (Rand$-$Hard)"),
                ("scale_hard_drop", "Hard Drop"),
                ("scale_random_drop", "Rand Drop"),
            ),
        ),
        (
            "Family: Qwen3-8B $-$ Llama-3.1-8B-Instruct",
            (
                ("family_gap", "Gap (Rand$-$Hard)"),
                ("family_hard_drop", "Hard Drop"),
                ("family_random_drop", "Rand Drop"),
            ),
        ),
    )

    def _fmt_block(r: dict[str, str]) -> str:
        est = fmt_signed_dec(r["estimate_pts"], 2)
        ci = fmt_ci_dec(r["ci_low_pts"], r["ci_high_pts"])
        rp = format_p_table_cell(parse_float(r["p_value"]), bold=False)
        cp_raw = parse_optional_float(r["holm_core_gap_p_adj"])
        cp = (
            format_p_table_cell(cp_raw, bold=parse_bool(r["holm_core_gap_significant"]))
            if cp_raw is not None
            else "--"
        )
        fp_raw = parse_float(r["holm_full_p_adj"])
        fp = format_p_table_cell(fp_raw, bold=parse_bool(r["holm_full_significant"]))
        return f"{est} {ci} & {rp} & {cp} & {fp}"

    rows_tex: list[str] = []
    for g_idx, (group_header, specs) in enumerate(groups):
        if g_idx > 0:
            rows_tex.append("\\midrule")
        rows_tex.append(f"\\multicolumn{{9}}{{l}}{{\\textbf{{{group_header}}}}} \\\\")
        for cid, label in specs:
            em_r = exp_primary_idx[("exact_match", cid)]
            f1_r = exp_primary_idx[("token_f1", cid)]
            rows_tex.append(f"\\quad {label} & {_fmt_block(em_r)} & {_fmt_block(f1_r)} \\\\")

    return "\n".join(
        [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lrrrrrrrr}",
            "\\toprule",
            " & \\multicolumn{4}{c}{\\textbf{Exact Match (Primary)}} & "
            "\\multicolumn{4}{c}{\\textbf{Token F1 (Secondary)}} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
            "\\textbf{Contrast ($n{=}8$)} & "
            "\\textbf{Est [95\\% CI]} & \\textbf{Raw $p$} & \\textbf{Core $p_{\\text{adj}}$} & \\textbf{Full $p_{\\text{adj}}$} & "
            "\\textbf{Est [95\\% CI]} & \\textbf{Raw $p$} & \\textbf{Core $p_{\\text{adj}}$} & \\textbf{Full $p_{\\text{adj}}$} \\\\",
            "\\midrule",
            *rows_tex,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{Pre-registered exploratory scale and family contrasts at $n{=}8$ "
            "(10,000 paired bootstrap resamples; $<0.0001$ indicates zero exceedances). "
            "Core $p_{\\text{adj}}$ applies Holm--Bonferroni across the Core Gap family ($m{=}5$); "
            "Full $p_{\\text{adj}}$ adjusts across all $m{=}15$ contrasts (Table~\\ref{tab:exploratory_full}). "
            "Bold marks $p_{\\text{adj}} < 0.05$.}",
            "\\label{tab:exploratory_summary}",
            "\\end{table*}",
            "",
        ]
    )


def _format_exploratory_contrast_label(contrast_id: str) -> str:
    """Convert raw CSV `contrast_id` into clean human-readable ACL table text."""
    fixed = {
        "scale_gap": "Scale: Gap",
        "scale_hard_drop": "Scale: Hard Drop",
        "scale_random_drop": "Scale: Rand Drop",
        "family_gap": "Family: Gap",
        "family_hard_drop": "Family: Hard Drop",
        "family_random_drop": "Family: Rand Drop",
    }
    if contrast_id in fixed:
        return fixed[contrast_id]
    for model_name in CANONICAL_MODELS:
        prefix = f"{model_name}_stratified_"
        if contrast_id.startswith(prefix):
            suffix = contrast_id[len(prefix) :]
            suffix_map = {
                "gap": "Gap",
                "hard_drop": "Hard Drop",
                "random_drop": "Rand Drop",
            }
            return f"CB Strat. ({MODEL_DISPLAY[model_name]}): {suffix_map[suffix]}"
    return latex_escape(contrast_id)


def _format_exploratory_direction(direction: str) -> str:
    """Convert raw CSV `direction` into clean human-readable ACL table text."""
    if direction == "closed_book_wrong - closed_book_correct":
        return "CB Wrong $-$ CB Correct"
    return latex_escape(direction).replace(" - ", " $-$ ")


def _render_tab3b_exploratory_full(exp_rows: list[dict[str, str]]) -> str:
    primary_rows = [r for r in exp_rows if r["row_type"] == "primary_n8_contrast"]
    em_rows = [r for r in primary_rows if r["metric"] == "exact_match"]
    f1_rows = [r for r in primary_rows if r["metric"] == "token_f1"]

    def _section_rows(rows: list[dict[str, str]]) -> list[str]:
        out: list[str] = []
        for r in rows:
            clabel = _format_exploratory_contrast_label(r["contrast_id"])
            direction = _format_exploratory_direction(r["direction"])
            est = fmt_signed_dec(r["estimate_pts"], 2)
            ci = fmt_ci_dec(r["ci_low_pts"], r["ci_high_pts"])
            rp = format_p_table_cell(parse_float(r["p_value"]), bold=False)
            cp_raw = parse_optional_float(r["holm_core_gap_p_adj"])
            cp = (
                format_p_table_cell(cp_raw, bold=parse_bool(r["holm_core_gap_significant"]))
                if cp_raw is not None
                else "--"
            )
            fp = format_p_table_cell(
                parse_float(r["holm_full_p_adj"]),
                bold=parse_bool(r["holm_full_significant"]),
            )
            fsim = fmt_ci_dec(r["holm_full_ci_low_pts"], r["holm_full_ci_high_pts"])
            flvl = fmt_float(100.0 * parse_float(r["holm_full_ci_level"]), 2)
            out.append(
                f"{clabel} & {direction} & {est} & {ci} & {rp} & {cp} & {fp} & {fsim} ({flvl}\\%) \\\\"
            )
        return out

    return "\n".join(
        [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llrrrrrl}",
            "\\toprule",
            "\\textbf{Contrast} & \\textbf{Direction} & \\textbf{Est (pts)} & \\textbf{Unadj. 95\\% CI} & "
            "\\textbf{Raw $p$} & \\textbf{Core $p_{\\text{adj}}$ ($m{=}5$)} & \\textbf{Full $p_{\\text{adj}}$ ($m{=}15$)} & "
            "\\textbf{Holm Step-Level CI} \\\\",
            "\\midrule",
            "\\multicolumn{8}{l}{\\textbf{Panel A: Exact Match (Primary Metric)}} \\\\",
            "\\midrule",
            *_section_rows(em_rows),
            "\\midrule",
            "\\multicolumn{8}{l}{\\textbf{Panel B: Token F1 (Secondary Metric)}} \\\\",
            "\\midrule",
            *_section_rows(f1_rows),
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{Complete 15-contrast exploratory Holm--Bonferroni family at $n{=}8$ across "
            "Exact Match (Panel A) and Token F1 (Panel B), reporting step-down adjusted $p$-values "
            "for the Core Gap ($m{=}5$) and Full Exploratory ($m{=}15$) families alongside "
            "Holm step-level marginal percentile CIs at rank-specific level $1 - \\alpha/(m - k + 1)$ "
            "($<0.0001$ indicates zero exceedances at $B{=}10{,}000$; bold marks $p_{\\text{adj}} < 0.05$; "
            "CB = closed-book, Llama-3.1-8B = Llama-3.1-8B-Instruct).}",
            "\\label{tab:exploratory_full}",
            "\\end{table*}",
            "",
        ]
    )


def _render_tab4_mechanisms(
    dose_idx: dict[tuple[str, str, str, int], dict[str, str]],
    mech_fmt: dict[tuple[str, str], dict[str, str]],
    inv_gold_stats: dict[tuple[str, str], tuple[int, int, float]],
    pos_summary_rows: list[dict[str, Any]],
) -> str:
    panel_a_rows: list[str] = []
    for model_name in CANONICAL_MODELS:
        mdisp = latex_escape(MODEL_DISPLAY[model_name])
        h_all = dose_idx[(model_name, "rag", "hard_negative", 8)]
        r_all = dose_idx[(model_name, "rag", "random_length_matched", 8)]
        vrow = mech_fmt[(model_name, "paired_strictly_valid_questions_all_seeds")]
        n_v = parse_int(vrow["n_units"])
        hc, ht, hp = inv_gold_stats[(model_name, "hard_negative_n8")]
        rc, rt, rp = inv_gold_stats[(model_name, "random_length_matched_n8")]
        v_hd = (
            f"{fmt_signed(parse_float(vrow['hard_drop_em_pts']), 2)} "
            f"{fmt_ci(parse_float(vrow['hard_drop_em_ci_low_pts']), parse_float(vrow['hard_drop_em_ci_high_pts']))}"
        )
        v_rd = (
            f"{fmt_signed(parse_float(vrow['random_drop_em_pts']), 2)} "
            f"{fmt_ci(parse_float(vrow['random_drop_em_ci_low_pts']), parse_float(vrow['random_drop_em_ci_high_pts']))}"
        )
        v_gap = (
            f"{fmt_signed(parse_float(vrow['gap_em_pts']), 2)} "
            f"{fmt_ci(parse_float(vrow['gap_em_ci_low_pts']), parse_float(vrow['gap_em_ci_high_pts']))}"
        )
        panel_a_rows.append(
            f"\\textbf{{{mdisp}}} & {n_v}/500 & "
            f"{fmt_signed(parse_float(h_all['drop_vs_oracle_em_pts']), 2)} / "
            f"{fmt_signed(parse_float(r_all['drop_vs_oracle_em_pts']), 2)} / "
            f"{fmt_signed(parse_float(h_all['gap_em_pts']), 2)} & "
            f"{v_hd} & {v_rd} & {v_gap} & "
            f"{hc}/{ht} ({fmt_float(hp, 2)}\\%) & "
            f"{rc}/{rt} ({fmt_float(rp, 2)}\\%) \\\\"
        )

    panel_b_rows: list[str] = []
    for prow in pos_summary_rows:
        mdisp = latex_escape(MODEL_DISPLAY[prow["model"]])
        dlabel = "Hard negative" if prow["dtype"] == "hard_negative" else "Random control"
        panel_b_rows.append(
            f"\\textbf{{{mdisp}}} & {dlabel} & "
            f"{fmt_float(prow['early_em'], 2)} & {fmt_float(prow['middle_em'], 2)} & "
            f"{fmt_float(prow['late_em'], 2)} & {fmt_signed(prow['mid_edge_em'], 2)} & "
            f"{fmt_float(prow['early_f1'], 2)} / {fmt_float(prow['middle_f1'], 2)} / {fmt_float(prow['late_f1'], 2)} & "
            f"{fmt_signed(prow['mid_edge_f1'], 2)} \\\\"
        )

    return "\n".join(
        [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "\\multicolumn{8}{l}{\\textbf{Panel A: Format-Length Decomposition at $n{=}8$ (All-Rows vs.\\ Strictly-Valid Paired Subset [95\\% CI] \\& Invalid Gold Containment)}} \\\\",
            "\\midrule",
            "\\textbf{Model} & \\textbf{Valid $N$} & \\textbf{All Hard/Rand/Gap} & "
            "\\textbf{Valid Hard Drop [95\\% CI]} & \\textbf{Valid Rand Drop [95\\% CI]} & \\textbf{Valid Gap [95\\% CI]} & "
            "\\textbf{Inv. w/ Gold (Hard)} & \\textbf{Inv. w/ Gold (Rand)} \\\\",
            "\\midrule",
            *panel_a_rows,
            "\\midrule",
            "\\multicolumn{8}{l}{\\textbf{Panel B: Gold-Position Sensitivity at $n{=}8$ (Slots 1--3 Early, 4--6 Middle, 7--9 Late; Descriptive)}} \\\\",
            "\\midrule",
            "\\textbf{Model} & \\textbf{Distractor} & \\textbf{Early EM (\\%)} & \\textbf{Middle EM (\\%)} & "
            "\\textbf{Late EM (\\%)} & \\textbf{Mid$-$Edge EM} & \\textbf{Early / Mid / Late F1 (\\%)} & \\textbf{Mid$-$Edge F1} \\\\",
            "\\midrule",
            *panel_b_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\caption{Descriptive mechanism diagnostics at $n{=}8$ (outside Holm families; Llama-3.1-8B = Llama-3.1-8B-Instruct). "
            "Panel A compares all-row EM drops against the post-outcome paired subset whose oracle and all six $n{=}8$ outputs "
            "are strictly valid ($\\le 10$ words, non-empty, no boilerplate prefix; Qwen3-8B's concise hard-drop CI spans zero), "
            "alongside exact gold-span containment among all invalid rows (predominantly $>10$ words, plus 1--6 boilerplate rows). "
            "Panel B reports positional EM/F1 across Early ($n{=}474$), Middle ($n{=}589$), and Late ($n{=}437$) gold slots, with Middle minus mean Edge (pts).}",
            "\\label{tab:mechanisms}",
            "\\end{table*}",
            "",
        ]
    )


def _render_tab5_failure_taxonomy(flip_csv_rows: list[dict[str, str]]) -> str:
    by_rank = {parse_int(r["sample_rank"]): r for r in flip_csv_rows}
    rows_tex: list[str] = []

    # Group curated specs by failure class preserving exact order (2 rows per class)
    grouped: list[tuple[str, list[tuple[int, str]]]] = []
    for rank, expected_qid, fail_class in CURATED_FAILURE_SPECS:
        if not grouped or grouped[-1][0] != fail_class:
            grouped.append((fail_class, [(rank, expected_qid)]))
        else:
            grouped[-1][1].append((rank, expected_qid))

    for g_idx, (fail_class, items) in enumerate(grouped):
        if g_idx > 0:
            rows_tex.append("\\midrule")
        class_tex = latex_escape(fail_class).replace("(>10w)", "($>10$w)")
        n_rows = len(items)
        for item_idx, (rank, expected_qid) in enumerate(items):
            if rank not in by_rank:
                raise KeyError(f"Curated failure example rank={rank} not found in flipped_items.csv")
            r = by_rank[rank]
            if r["qid"] != expected_qid:
                raise ValueError(
                    f"flipped_items.csv rank={rank} qid mismatch: got {r['qid']!r}, expected {expected_qid!r}"
                )
            if not verify_seed0_verbatim_in_context(r):
                raise ValueError(
                    f"Table 5 curated row rank={rank} ({expected_qid}) seed-0 output is NOT a verbatim "
                    f"substring of its retrieved seed-0 context: {r['hard_n8_seed0_answer']!r}"
                )

            article_clean = r["article_title"].replace("_", " ")
            q_tex = latex_escape(r["question"])
            art_tex = latex_escape(article_clean)
            art_suffix = "$^\\dagger$" if rank == 11 else ""
            oracle_tex = latex_escape(r["oracle_answer"])
            hard0_tex = latex_escape(r["hard_n8_seed0_answer"])
            rand_em_pct = fmt_float(100.0 * parse_float(r["random_n8_mean_em"]), 1)
            hard_f1_pct = fmt_float(100.0 * parse_float(r["hard_n8_mean_f1"]), 1)

            class_cell = (
                f"\\multirow{{{n_rows}}}{{2.25cm}}{{\\raggedright {class_tex}}}"
                if item_idx == 0
                else ""
            )
            rows_tex.append(
                f"{class_cell} & {q_tex} (\\textit{{{art_tex}}}){art_suffix} & {oracle_tex} & "
                f"{hard0_tex} & {rand_em_pct}\\% / {hard_f1_pct}\\% \\\\"
            )

    return "\n".join(
        [
            "% AUTO-GENERATED by scripts/export_paper_assets.py — DO NOT EDIT MANUALLY.",
            "\\begin{table*}[t]",
            "\\centering",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabularx}{\\textwidth}{p{2.25cm} >{\\raggedright\\arraybackslash}p{4.0cm} >{\\raggedright\\arraybackslash}p{2.2cm} >{\\raggedright\\arraybackslash}X r}",
            "\\toprule",
            "\\textbf{Failure Class} & \\textbf{Question (Article)} & \\textbf{Oracle ($n{=}0$)} & "
            "\\textbf{Hard $n{=}8$ Output (Seed 0, Verbatim)} & \\textbf{Rand EM / Hard F1} \\\\",
            "\\midrule",
            *rows_tex,
            "\\bottomrule",
            "\\end{tabularx}",
            "\\caption{Curated verbatim examples from the 20-item Qwen3-8B strict 3-seed flip sample "
            "(Oracle EM $= 1$, Hard $n{=}8$ EM $= 0/3$). Every seed-0 output shown is a verified verbatim "
            "substring of its retrieved context. Rand EM is 3-seed mean EM under random controls; "
            "Hard F1 is 3-seed mean token F1 under hard negatives. "
            "$^\\dagger$Construction (Rand EM $= 0.0\\%$) illustrates volume-triggered verbosity "
            "(identical failure under random controls), whereas Islamism (Rand EM $= 100.0\\%$) "
            "illustrates hard-distractor-triggered verbosity.}",
            "\\label{tab:failure_taxonomy}",
            "\\end{table*}",
            "",
        ]
    )


def export_paper_assets(
    repo_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    *,
    copy_figures: bool = True,
) -> dict[str, Any]:
    """Export macros, manifest JSON, 6 LaTeX tables, and render polished ACL paper vector PDFs."""
    report_dir = (out_dir or (repo_root / "report")).resolve()
    gen_dir = report_dir / "generated"
    tables_dir = gen_dir / "tables"
    figures_dir = report_dir / "figures"

    gen_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    reg, tables = build_macros_and_tables(repo_root)

    macros_tex_path = gen_dir / "macros.tex"
    manifest_json_path = gen_dir / "macros_manifest.json"
    macros_tex_path.write_text(reg.render_tex(), encoding="utf-8", newline="\n")
    manifest_json_path.write_text(reg.render_manifest_json(), encoding="utf-8", newline="\n")

    written_tables: list[Path] = []
    for fname, content in sorted(tables.items()):
        tpath = tables_dir / fname
        tpath.write_text(content, encoding="utf-8", newline="\n")
        written_tables.append(tpath)

    rendered_figures: list[Path] = []
    if copy_figures:
        rendered_map = render_paper_figures(
            repo_root=repo_root,
            pdf_out_dir=figures_dir,
            preview_png_dir=None,
        )
        rendered_figures = [rendered_map[pdf_name] for pdf_name in ANALYSIS_FIGURE_PDFS]

    return {
        "macro_count": len(reg.entries),
        "macros_tex": macros_tex_path,
        "macros_manifest": manifest_json_path,
        "tables": written_tables,
        "figures": rendered_figures,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministically export LaTeX macros, manifest JSON, 6 booktabs tables, and vector figures."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: project root).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output report directory (default: <repo-root>/report).",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Do not copy vector PDFs from results/analysis/ into report/figures/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = export_paper_assets(
        repo_root=args.repo_root.resolve(),
        out_dir=args.out_dir,
        copy_figures=not args.skip_figures,
    )
    print(
        f"[PAPER ASSETS OK] Exported {summary['macro_count']} macros -> {summary['macros_tex']}, "
        f"{len(summary['tables'])} tables -> {summary['macros_tex'].parent / 'tables'}, "
        f"{len(summary['figures'])} vector PDFs -> {summary['macros_tex'].parent.parent / 'figures'}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
