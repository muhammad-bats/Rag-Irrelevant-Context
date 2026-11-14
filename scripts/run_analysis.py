#!/usr/bin/env python3
"""Final statistical analysis, publication figures, and qualitative flip extraction (P9).

Reads ONLY from committed main-split result files (`results/*.jsonl`, 78 units = 39,000 rows)
and frozen inputs (`data/frozen/main.json`, `data/frozen/main_seed{0,1,2}.jsonl`) using
`src/analysis_loader.py` and `src/stats.py` (10,000 bootstrap resamples, seed 4207).
Resolves `[article_index, paragraph_index]` passage texts read-only from
`data/raw/dev-v2.0.json` when present (falling back gracefully to paragraph IDs if absent).

Outputs under `results/analysis/`:
  - `dose_response_summary.csv`
  - `h1_primary_verdict.csv`
  - `exploratory_contrasts_holm.csv`
  - `mechanism_diagnostics.csv`
  - `flipped_items.csv`
  - `flipped_items_review.md`
  - `analysis_report.md`
  - `fig1_dose_response.{png,pdf}`
  - `fig1b_dose_response_f1.{png,pdf}`
  - `fig2_primary_h1_qwen3_8b.{png,pdf}`
  - `fig3_scale_and_family_contrasts.{png,pdf}`
  - `fig4_closed_book_stratification.{png,pdf}`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.omp_guard  # noqa: F401, E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

from scripts.evaluate_pilot import diagnose_invalid_reason, summarize_invalid_rows  # noqa: E402
from scripts.evaluate_r1_h1 import classify_r1_outcome  # noqa: E402
from src.analysis_loader import (  # noqa: E402
    ConditionKey,
    align_conditions_by_qid,
    load_and_score_results,
    load_gold_answers,
    summarize_context_tokens,
)
from src.harness import (  # noqa: E402
    RunUnit,
    assemble_rag_passage_ids,
    compute_study_hashes,
    load_extraction_config,
    load_paragraph_lookup,
    load_result_rows,
    sha256_file,
)
from src.metrics import exact_match, get_tokens, normalize_answer, token_f1  # noqa: E402
from src.stats import (  # noqa: E402
    bootstrap_two_sided_p_value,
    compute_all_exploratory_contrasts,
    compute_closed_book_stratified_contrasts,
    compute_scale_and_family_contrasts,
    evaluate_h1,
    load_prereg,
    paired_bootstrap,
)

CANONICAL_MODELS: tuple[str, ...] = ("Qwen3-8B", "Qwen3-4B", "Llama-3.1-8B-Instruct")
HASH_KEYS: tuple[str, ...] = ("config_hash", "prereg_hash", "manifest_hash")

# Okabe-Ito colorblind-safe palette
COLOR_HARD = "#D55E00"      # Vermilion
COLOR_RANDOM = "#0072B2"    # Blue
COLOR_ORACLE = "#009E73"    # Bluish green
COLOR_CB = "#555555"        # Dark gray
COLOR_GAP = "#CC79A7"       # Reddish purple
COLOR_CORRECT = "#0072B2"   # Blue (Closed-book correct)
COLOR_WRONG = "#E69F00"     # Orange (Closed-book wrong)


class AnalysisError(ValueError):
    """Raised when required main-split results or frozen inputs fail validation."""


def _configure_matplotlib() -> None:
    """Configure projector-legible publication styling for all figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 10.5,
            "figure.titlesize": 16,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save figure as both 300-DPI PNG and vector PDF with deterministic metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "Producer": "DSAI4207-P9", "Creator": "DSAI4207-P9"},
    )
    plt.close(fig)
    return png_path, pdf_path


def build_main_grid_units(prereg: Mapping[str, Any]) -> list[RunUnit]:
    """Build the 78 canonical main-split RunUnits in canonical model & condition order."""
    prereg_models = [str(m) for m in prereg["models"]]
    models = [m for m in CANONICAL_MODELS if m in prereg_models] + [
        m for m in prereg_models if m not in CANONICAL_MODELS
    ]
    n_levels = sorted(int(n) for n in prereg["design"]["n_levels"] if int(n) > 0)
    distractor_types = [str(d) for d in prereg["design"]["distractor_types"]]
    draw_seeds = [int(s) for s in prereg["rng"]["draw_seeds"]]

    units: list[RunUnit] = []
    for model in models:
        units.append(
            RunUnit(
                model=model,
                condition="closed_book",
                distractor_type=None,
                n=0,
                seed=None,
                split="main",
            )
        )
        units.append(
            RunUnit(
                model=model,
                condition="oracle",
                distractor_type=None,
                n=0,
                seed=None,
                split="main",
            )
        )
        for dtype in distractor_types:
            for n in n_levels:
                for seed in draw_seeds:
                    units.append(
                        RunUnit(
                            model=model,
                            condition="rag",
                            distractor_type=dtype,
                            n=n,
                            seed=seed,
                            split="main",
                        )
                    )
    return units


def load_frozen_main_metadata(
    frozen_dir: Path,
    draw_seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Load `data/frozen/main.json` and `data/frozen/main_seed{0,1,2}.jsonl`."""
    main_json_path = frozen_dir / "main.json"
    if not main_json_path.exists():
        raise AnalysisError(f"Missing frozen main.json: {main_json_path}")

    items = json.loads(main_json_path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise AnalysisError(f"Expected non-empty JSON list in {main_json_path}")

    qid_order: list[str] = []
    questions_by_qid: dict[str, dict[str, Any]] = {}
    gold_by_qid: dict[str, list[str]] = {}
    for item in items:
        qid = str(item["question_id"])
        qid_order.append(qid)
        questions_by_qid[qid] = dict(item)
        gold_by_qid[qid] = [str(a) for a in item["gold_answers"]]

    seed_rows: dict[tuple[str, int], dict[str, Any]] = {}
    rows_by_seed: dict[int, list[dict[str, Any]]] = {}
    for s in draw_seeds:
        seed_path = frozen_dir / f"main_seed{int(s)}.jsonl"
        if not seed_path.exists():
            raise AnalysisError(f"Missing frozen seed input file: {seed_path}")
        s_list: list[dict[str, Any]] = []
        for line_no, raw_line in enumerate(
            seed_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = raw_line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            qid = str(obj["question_id"])
            if qid not in questions_by_qid:
                raise AnalysisError(
                    f"{seed_path.name}:{line_no}: unknown question_id {qid!r} not in main.json"
                )
            seed_rows[(qid, int(s))] = obj
            s_list.append(obj)
        if len(s_list) != len(qid_order):
            raise AnalysisError(
                f"{seed_path.name}: expected {len(qid_order)} rows, got {len(s_list)}"
            )
        rows_by_seed[int(s)] = s_list

    return {
        "main_json_path": main_json_path,
        "qid_order": qid_order,
        "questions_by_qid": questions_by_qid,
        "gold_by_qid": gold_by_qid,
        "seed_rows": seed_rows,
        "rows_by_seed": rows_by_seed,
    }


def load_and_validate_main_unit_rows(
    results_dir: Path,
    units: Sequence[RunUnit],
    gold_by_qid: Mapping[str, Sequence[str]],
    expected_hashes: Mapping[str, str],
    repo_root: Path,
) -> dict[str, list[dict[str, Any]]]:
    """Strictly validate all 78 main-split JSONL unit files (39,000 rows)."""
    rows_by_unit_id: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        path = unit.output_path(results_dir)
        if not path.exists():
            raise AnalysisError(f"Missing required main result file: {path}")
        rows = load_result_rows(path, allow_stub=False, repo_root=repo_root)
        if len(rows) != len(gold_by_qid):
            raise AnalysisError(
                f"{path.name}: expected {len(gold_by_qid)} rows, found {len(rows)}"
            )
        seen_qids: set[str] = set()
        expected_fields = {
            "model": unit.model,
            "condition": unit.condition,
            "distractor_type": unit.distractor_type,
            "n": unit.n,
            "seed": unit.seed,
            "split": unit.split,
        }
        for idx, row in enumerate(rows, start=1):
            where = f"{path.name}:{idx}"
            qid = str(row.get("qid", ""))
            if not qid or qid not in gold_by_qid:
                raise AnalysisError(f"{where}: invalid or unknown qid {qid!r}")
            if qid in seen_qids:
                raise AnalysisError(f"{where}: duplicate qid {qid!r}")
            seen_qids.add(qid)
            for field, exp_val in expected_fields.items():
                if row.get(field) != exp_val:
                    raise AnalysisError(
                        f"{where}: {field}={row.get(field)!r} != expected {exp_val!r}"
                    )
            for h_key in HASH_KEYS:
                if row.get(h_key) != expected_hashes[h_key]:
                    raise AnalysisError(
                        f"{where}: {h_key}={row.get(h_key)!r} != expected {expected_hashes[h_key]!r}"
                    )
            if not isinstance(row.get("valid"), bool):
                raise AnalysisError(f"{where}: 'valid' must be a boolean")
            if not isinstance(row.get("extracted_answer"), str):
                raise AnalysisError(f"{where}: 'extracted_answer' must be a string")
        rows_by_unit_id[unit.unit_id] = rows
    return rows_by_unit_id


def _bootstrap_vector_ci(
    vec: np.ndarray,
    resample_indices: np.ndarray,
    ci_level: float = 0.95,
) -> tuple[float, float, float]:
    """Compute (mean_pct, ci_low_pct, ci_high_pct) for a 1D per-question accuracy vector."""
    alpha = 1.0 - ci_level
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    est = float(np.mean(vec)) * 100.0
    reps = np.mean(vec[resample_indices], axis=1) * 100.0
    ci_lo, ci_hi = np.percentile(reps, [low_pct, high_pct])
    return est, float(ci_lo), float(ci_hi)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _fmt_num(val: float | int | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    if isinstance(val, int):
        return str(val)
    return f"{float(val):.{digits}f}"


# ---------------------------------------------------------------------------
# 1(a) Dose-Response Summary Table
# ---------------------------------------------------------------------------


def compute_dose_response_table(
    *,
    models: Sequence[str],
    n_levels: Sequence[int],
    draw_seeds: Sequence[int],
    aligned_em: Mapping[str, Any],
    aligned_f1: Mapping[str, Any],
    rows_by_unit_id: Mapping[str, Sequence[Mapping[str, Any]]],
    token_summary: Mapping[str, Any],
    extraction_cfg: Mapping[str, Any],
    n_resamples: int,
    ci_level: float,
    boot_seed: int,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], dict[str, Any]]]:
    """Build `dose_response_summary.csv` rows and cache paired bootstrap outputs per (model, n, metric)."""
    n_questions = int(aligned_em["n_questions"])
    rng = np.random.default_rng(boot_seed)
    resample_indices = rng.integers(0, n_questions, size=(n_resamples, n_questions))

    rag_doses = sorted(int(n) for n in n_levels if int(n) > 0)
    paired_cache: dict[tuple[str, int, str], dict[str, Any]] = {}

    for model in models:
        for metric_key, aligned_obj in (("em", aligned_em), ("f1", aligned_f1)):
            vecs = aligned_obj["vectors"][model]
            oracle_vec = vecs["oracle"]
            for n in rag_doses:
                hard_vec = vecs["hard_negative"][n]
                rand_vec = vecs["random_length_matched"][n]
                boot = paired_bootstrap(
                    oracle_vec,
                    hard_vec,
                    rand_vec,
                    n_resamples=n_resamples,
                    ci_level=ci_level,
                    seed=boot_seed,
                    return_replicates=True,
                )
                for c_key in ("hard_drop", "random_drop", "gap"):
                    c_entry = boot[c_key]
                    c_entry["p_value"] = bootstrap_two_sided_p_value(c_entry["replicates"])
                paired_cache[(model, n, metric_key)] = boot

    summary_rows: list[dict[str, Any]] = []
    token_by_tuple = token_summary["by_tuple"]

    for model in models:
        em_vecs = aligned_em["vectors"][model]
        f1_vecs = aligned_f1["vectors"][model]

        cond_specs: list[tuple[str, str | None, int]] = [
            ("closed_book", None, 0),
            ("oracle", None, 0),
        ]
        for dtype in ("hard_negative", "random_length_matched"):
            for n in rag_doses:
                cond_specs.append(("rag", dtype, n))

        for cond, dtype, n in cond_specs:
            if cond in ("closed_book", "oracle"):
                em_vec = em_vecs[cond]
                f1_vec = f1_vecs[cond]
                unit = RunUnit(
                    model=model,
                    condition=cond,
                    distractor_type=None,
                    n=0,
                    seed=None,
                    split="main",
                )
                unit_rows = list(rows_by_unit_id[unit.unit_id])
                n_seeds = 1
                dtype_str = "none"
            else:
                assert dtype is not None
                em_vec = em_vecs[dtype][n]
                f1_vec = f1_vecs[dtype][n]
                unit_rows = []
                for s in draw_seeds:
                    u = RunUnit(
                        model=model,
                        condition="rag",
                        distractor_type=dtype,
                        n=n,
                        seed=int(s),
                        split="main",
                    )
                    unit_rows.extend(rows_by_unit_id[u.unit_id])
                n_seeds = len(draw_seeds)
                dtype_str = dtype

            em_mean, em_lo, em_hi = _bootstrap_vector_ci(em_vec, resample_indices, ci_level)
            f1_mean, f1_lo, f1_hi = _bootstrap_vector_ci(f1_vec, resample_indices, ci_level)

            n_total_rows = len(unit_rows)
            n_strict_valid = sum(1 for r in unit_rows if r["valid"] is True)
            inv = summarize_invalid_rows(unit_rows, extraction_cfg)
            n_struct_valid = (
                n_total_rows
                - inv["empty"]
                - inv["prefix_only"]
                - inv["both_length_and_prefix"]
                - inv["other"]
            )
            strict_valid_pct = 100.0 * n_strict_valid / n_total_rows
            struct_valid_pct = 100.0 * n_struct_valid / n_total_rows
            over10_count = int(inv["length_only"])
            over10_pct = 100.0 * over10_count / n_total_rows

            tok_entry = token_by_tuple[(cond, dtype, n)]
            qwen_mean = float(tok_entry["qwen3"]["mean"])
            qwen_med = float(tok_entry["qwen3"]["median"])
            llama_mean = float(tok_entry["llama3"]["mean"])
            llama_med = float(tok_entry["llama3"]["median"])

            row_dict: dict[str, Any] = {
                "model": model,
                "condition": cond,
                "distractor_type": dtype_str,
                "n": int(n),
                "n_questions": n_questions,
                "n_seeds": n_seeds,
                "n_rows": n_total_rows,
                "em_pct": _fmt_num(em_mean, 4),
                "em_ci_low_pct": _fmt_num(em_lo, 4),
                "em_ci_high_pct": _fmt_num(em_hi, 4),
                "f1_pct": _fmt_num(f1_mean, 4),
                "f1_ci_low_pct": _fmt_num(f1_lo, 4),
                "f1_ci_high_pct": _fmt_num(f1_hi, 4),
            }

            if cond == "rag":
                boot_em = paired_cache[(model, n, "em")]
                boot_f1 = paired_cache[(model, n, "f1")]
                own_key = "hard_drop" if dtype == "hard_negative" else "random_drop"
                own_em = boot_em[own_key]
                own_f1 = boot_f1[own_key]

                row_dict.update(
                    {
                        "drop_vs_oracle_em_pts": _fmt_num(own_em["estimate_pts"], 4),
                        "drop_vs_oracle_em_ci_low_pts": _fmt_num(own_em["ci_low_pts"], 4),
                        "drop_vs_oracle_em_ci_high_pts": _fmt_num(own_em["ci_high_pts"], 4),
                        "drop_vs_oracle_em_p_value": _fmt_num(own_em["p_value"], 6),
                        "drop_vs_oracle_f1_pts": _fmt_num(own_f1["estimate_pts"], 4),
                        "drop_vs_oracle_f1_ci_low_pts": _fmt_num(own_f1["ci_low_pts"], 4),
                        "drop_vs_oracle_f1_ci_high_pts": _fmt_num(own_f1["ci_high_pts"], 4),
                        "drop_vs_oracle_f1_p_value": _fmt_num(own_f1["p_value"], 6),
                        "hard_drop_em_pts": _fmt_num(boot_em["hard_drop"]["estimate_pts"], 4),
                        "hard_drop_em_ci_low_pts": _fmt_num(boot_em["hard_drop"]["ci_low_pts"], 4),
                        "hard_drop_em_ci_high_pts": _fmt_num(boot_em["hard_drop"]["ci_high_pts"], 4),
                        "hard_drop_em_p_value": _fmt_num(boot_em["hard_drop"]["p_value"], 6),
                        "random_drop_em_pts": _fmt_num(boot_em["random_drop"]["estimate_pts"], 4),
                        "random_drop_em_ci_low_pts": _fmt_num(boot_em["random_drop"]["ci_low_pts"], 4),
                        "random_drop_em_ci_high_pts": _fmt_num(boot_em["random_drop"]["ci_high_pts"], 4),
                        "random_drop_em_p_value": _fmt_num(boot_em["random_drop"]["p_value"], 6),
                        "gap_em_pts": _fmt_num(boot_em["gap"]["estimate_pts"], 4),
                        "gap_em_ci_low_pts": _fmt_num(boot_em["gap"]["ci_low_pts"], 4),
                        "gap_em_ci_high_pts": _fmt_num(boot_em["gap"]["ci_high_pts"], 4),
                        "gap_em_p_value": _fmt_num(boot_em["gap"]["p_value"], 6),
                        "hard_drop_f1_pts": _fmt_num(boot_f1["hard_drop"]["estimate_pts"], 4),
                        "hard_drop_f1_ci_low_pts": _fmt_num(boot_f1["hard_drop"]["ci_low_pts"], 4),
                        "hard_drop_f1_ci_high_pts": _fmt_num(boot_f1["hard_drop"]["ci_high_pts"], 4),
                        "hard_drop_f1_p_value": _fmt_num(boot_f1["hard_drop"]["p_value"], 6),
                        "random_drop_f1_pts": _fmt_num(boot_f1["random_drop"]["estimate_pts"], 4),
                        "random_drop_f1_ci_low_pts": _fmt_num(boot_f1["random_drop"]["ci_low_pts"], 4),
                        "random_drop_f1_ci_high_pts": _fmt_num(boot_f1["random_drop"]["ci_high_pts"], 4),
                        "random_drop_f1_p_value": _fmt_num(boot_f1["random_drop"]["p_value"], 6),
                        "gap_f1_pts": _fmt_num(boot_f1["gap"]["estimate_pts"], 4),
                        "gap_f1_ci_low_pts": _fmt_num(boot_f1["gap"]["ci_low_pts"], 4),
                        "gap_f1_ci_high_pts": _fmt_num(boot_f1["gap"]["ci_high_pts"], 4),
                        "gap_f1_p_value": _fmt_num(boot_f1["gap"]["p_value"], 6),
                    }
                )
            else:
                for col in (
                    "drop_vs_oracle_em_pts",
                    "drop_vs_oracle_em_ci_low_pts",
                    "drop_vs_oracle_em_ci_high_pts",
                    "drop_vs_oracle_em_p_value",
                    "drop_vs_oracle_f1_pts",
                    "drop_vs_oracle_f1_ci_low_pts",
                    "drop_vs_oracle_f1_ci_high_pts",
                    "drop_vs_oracle_f1_p_value",
                    "hard_drop_em_pts",
                    "hard_drop_em_ci_low_pts",
                    "hard_drop_em_ci_high_pts",
                    "hard_drop_em_p_value",
                    "random_drop_em_pts",
                    "random_drop_em_ci_low_pts",
                    "random_drop_em_ci_high_pts",
                    "random_drop_em_p_value",
                    "gap_em_pts",
                    "gap_em_ci_low_pts",
                    "gap_em_ci_high_pts",
                    "gap_em_p_value",
                    "hard_drop_f1_pts",
                    "hard_drop_f1_ci_low_pts",
                    "hard_drop_f1_ci_high_pts",
                    "hard_drop_f1_p_value",
                    "random_drop_f1_pts",
                    "random_drop_f1_ci_low_pts",
                    "random_drop_f1_ci_high_pts",
                    "random_drop_f1_p_value",
                    "gap_f1_pts",
                    "gap_f1_ci_low_pts",
                    "gap_f1_ci_high_pts",
                    "gap_f1_p_value",
                ):
                    row_dict[col] = ""

            row_dict.update(
                {
                    "strict_valid_count": n_strict_valid,
                    "strict_valid_pct": _fmt_num(strict_valid_pct, 4),
                    "struct_valid_count": n_struct_valid,
                    "struct_valid_pct": _fmt_num(struct_valid_pct, 4),
                    "invalid_count": int(inv["total_invalid"]),
                    "over_10_words_only_count": over10_count,
                    "over_10_words_only_pct": _fmt_num(over10_pct, 4),
                    "prefix_only_count": int(inv["prefix_only"]),
                    "empty_count": int(inv["empty"]),
                    "both_length_and_prefix_count": int(inv["both_length_and_prefix"]),
                    "other_invalid_count": int(inv["other"]),
                    "qwen3_ctx_tokens_mean": _fmt_num(qwen_mean, 2),
                    "qwen3_ctx_tokens_median": _fmt_num(qwen_med, 2),
                    "llama3_ctx_tokens_mean": _fmt_num(llama_mean, 2),
                    "llama3_ctx_tokens_median": _fmt_num(llama_med, 2),
                }
            )
            summary_rows.append(row_dict)

    return summary_rows, paired_cache


# ---------------------------------------------------------------------------
# 1(b) Primary H1 Verdict Table
# ---------------------------------------------------------------------------


def compute_h1_verdict_table(
    *,
    primary_model: str,
    primary_n: int,
    aligned_em: Mapping[str, Any],
    aligned_f1: Mapping[str, Any],
    paired_cache: Mapping[tuple[str, int, str], Mapping[str, Any]],
    prereg_path: Path,
    n_resamples: int,
    ci_level: float,
    boot_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build `h1_primary_verdict.csv` for Qwen3-8B at n=8 (EM primary, Token F1 secondary)."""
    n_questions = int(aligned_em["n_questions"])
    rng = np.random.default_rng(boot_seed)
    resample_indices = rng.integers(0, n_questions, size=(n_resamples, n_questions))

    rows: list[dict[str, Any]] = []
    h1_details: dict[str, Any] = {}

    for metric_key, metric_label, role in (
        ("em", "exact_match", "primary"),
        ("f1", "token_f1", "secondary"),
    ):
        aligned_obj = aligned_em if metric_key == "em" else aligned_f1
        vecs = aligned_obj["vectors"][primary_model]
        o_vec = vecs["oracle"]
        h_vec = vecs["hard_negative"][primary_n]
        r_vec = vecs["random_length_matched"][primary_n]

        o_mean, o_lo, o_hi = _bootstrap_vector_ci(o_vec, resample_indices, ci_level)
        h_mean, h_lo, h_hi = _bootstrap_vector_ci(h_vec, resample_indices, ci_level)
        r_mean, r_lo, r_hi = _bootstrap_vector_ci(r_vec, resample_indices, ci_level)

        boot = paired_cache[(primary_model, primary_n, metric_key)]
        h1_eval = evaluate_h1(
            bootstrap_result=boot,
            prereg_path=prereg_path,
            seed=boot_seed,
            n_resamples=n_resamples,
        )
        decision_class, verdict_msg = classify_r1_outcome(h1_eval)
        matched = h1_eval["matched_classes"]
        thresholds = h1_eval["thresholds"]

        h1_details[metric_key] = {
            "h1_eval": h1_eval,
            "decision_class": decision_class,
            "verdict_message": verdict_msg,
            "oracle_ci": (o_mean, o_lo, o_hi),
            "hard_ci": (h_mean, h_lo, h_hi),
            "random_ci": (r_mean, r_lo, r_hi),
            "bootstrap": boot,
        }

        rows.append(
            {
                "metric": metric_label,
                "role": role,
                "model": primary_model,
                "n": primary_n,
                "n_questions": n_questions,
                "n_seeds": 3,
                "n_resamples": n_resamples,
                "seed": boot_seed,
                "ci_level": _fmt_num(ci_level, 2),
                "oracle_pct": _fmt_num(o_mean, 4),
                "oracle_ci_low_pct": _fmt_num(o_lo, 4),
                "oracle_ci_high_pct": _fmt_num(o_hi, 4),
                "hard_n8_pct": _fmt_num(h_mean, 4),
                "hard_n8_ci_low_pct": _fmt_num(h_lo, 4),
                "hard_n8_ci_high_pct": _fmt_num(h_hi, 4),
                "random_n8_pct": _fmt_num(r_mean, 4),
                "random_n8_ci_low_pct": _fmt_num(r_lo, 4),
                "random_n8_ci_high_pct": _fmt_num(r_hi, 4),
                "hard_drop_pts": _fmt_num(boot["hard_drop"]["estimate_pts"], 4),
                "hard_drop_ci_low_pts": _fmt_num(boot["hard_drop"]["ci_low_pts"], 4),
                "hard_drop_ci_high_pts": _fmt_num(boot["hard_drop"]["ci_high_pts"], 4),
                "hard_drop_p_value": _fmt_num(boot["hard_drop"]["p_value"], 6),
                "hard_drop_min_pts": _fmt_num(thresholds["hard_drop_min_pts"], 2),
                "hard_criterion_met": bool(h1_eval["hard_criterion_met"]),
                "random_drop_pts": _fmt_num(boot["random_drop"]["estimate_pts"], 4),
                "random_drop_ci_low_pts": _fmt_num(boot["random_drop"]["ci_low_pts"], 4),
                "random_drop_ci_high_pts": _fmt_num(boot["random_drop"]["ci_high_pts"], 4),
                "random_drop_p_value": _fmt_num(boot["random_drop"]["p_value"], 6),
                "gap_pts": _fmt_num(boot["gap"]["estimate_pts"], 4),
                "gap_ci_low_pts": _fmt_num(boot["gap"]["ci_low_pts"], 4),
                "gap_ci_high_pts": _fmt_num(boot["gap"]["ci_high_pts"], 4),
                "gap_p_value": _fmt_num(boot["gap"]["p_value"], 6),
                "gap_min_pts": _fmt_num(thresholds["gap_min_pts"], 2),
                "gap_criterion_met": bool(h1_eval["gap_criterion_met"]),
                "h1_met": bool(h1_eval["h1_met"]),
                "decision_class": decision_class,
                "decision_label": str(h1_eval["decision_label"]),
                "decision_description": verdict_msg,
                "sub_reason": str(h1_eval["sub_reason"] or ""),
                "matched_class_i": bool(matched["(i)"]),
                "matched_class_ii": bool(matched["(ii)"]),
                "matched_class_iii": bool(matched["(iii)"]),
                "matched_class_iv": bool(matched["(iv)"]),
                "matched_class_v": bool(matched["(v)"]),
            }
        )

    return rows, h1_details


# ---------------------------------------------------------------------------
# 1(c) Exploratory Contrasts & Holm Correction Table
# ---------------------------------------------------------------------------


def compute_exploratory_table(
    *,
    models: Sequence[str],
    n_levels: Sequence[int],
    primary_n: int,
    aligned_em: Mapping[str, Any],
    aligned_f1: Mapping[str, Any],
    prereg_path: Path,
    n_resamples: int,
    ci_level: float,
    boot_seed: int,
    alpha: float = 0.05,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute all exploratory contrasts (scale, family, closed-book stratification) and Holm families."""
    rag_doses = sorted(int(n) for n in n_levels if int(n) > 0)

    # Order models in CANONICAL_MODELS order so stratified_by_model iterates deterministically
    model_conds_em: dict[str, dict[str, Any]] = {}
    model_conds_f1: dict[str, dict[str, Any]] = {}
    for m in models:
        em_m = dict(aligned_em["by_qid"][m])
        f1_m = dict(aligned_f1["by_qid"][m])
        # Stratification is always defined by binary closed-book EM (1 vs 0)
        f1_m["closed_book"] = em_m["closed_book"]
        model_conds_em[m] = em_m
        model_conds_f1[m] = f1_m

    exp_by_metric: dict[str, dict[str, Any]] = {}
    dose_sf_by_metric: dict[str, dict[int, dict[str, Any]]] = {"em": {}, "f1": {}}

    for metric_key, m_conds in (("em", model_conds_em), ("f1", model_conds_f1)):
        exp_by_metric[metric_key] = compute_all_exploratory_contrasts(
            m_conds,
            primary_n=primary_n,
            prereg_path=prereg_path,
            n_resamples=n_resamples,
            ci_level=ci_level,
            seed=boot_seed,
            alpha=alpha,
        )
        for dose in rag_doses:
            dose_sf_by_metric[metric_key][dose] = compute_scale_and_family_contrasts(
                m_conds,
                primary_n=dose,
                prereg_path=prereg_path,
                n_resamples=n_resamples,
                ci_level=ci_level,
                seed=boot_seed,
                alpha=alpha,
            )

    csv_rows: list[dict[str, Any]] = []

    for metric_key, metric_label in (("em", "exact_match"), ("f1", "token_f1")):
        exp = exp_by_metric[metric_key]
        holm_core_map = exp["holm_core_gap_family"]["results_by_name"]
        holm_full_map = exp["holm_full_family"]["results_by_name"]
        sf_n8 = exp["scale_and_family"]
        strat_map = exp["stratified_by_model"]

        # 1. Primary n=8 scale & family contrasts (6 rows per metric)
        for c_name in (
            "scale_gap",
            "scale_hard_drop",
            "scale_random_drop",
            "family_gap",
            "family_hard_drop",
            "family_random_drop",
        ):
            c = sf_n8["contrasts"][c_name]
            h_full = holm_full_map[c_name]
            h_core = holm_core_map.get(c_name)
            csv_rows.append(
                {
                    "row_type": "primary_n8_contrast",
                    "metric": metric_label,
                    "contrast_id": c_name,
                    "family_group": str(c["comparison"]),
                    "contrast_metric": str(c["metric"]),
                    "direction": str(c["direction"]),
                    "model_or_pair": f"{c['model_a']} vs {c['model_b']}",
                    "stratum": "all",
                    "n": primary_n,
                    "n_questions": int(sf_n8["n_questions"]),
                    "n_correct": "",
                    "n_wrong": "",
                    "estimate_pts": _fmt_num(c["estimate_pts"], 4),
                    "ci_low_pts": _fmt_num(c["ci_low_pts"], 4),
                    "ci_high_pts": _fmt_num(c["ci_high_pts"], 4),
                    "p_value": _fmt_num(c["p_value"], 6),
                    "holm_core_gap_m": exp["holm_core_gap_family"]["m"] if h_core else "",
                    "holm_core_gap_rank": h_core["rank"] if h_core else "",
                    "holm_core_gap_p_adj": _fmt_num(h_core["p_value_adj"], 6) if h_core else "",
                    "holm_core_gap_alpha": _fmt_num(h_core["holm_alpha"], 6) if h_core else "",
                    "holm_core_gap_ci_level": _fmt_num(h_core["holm_ci_level"], 6) if h_core else "",
                    "holm_core_gap_significant": bool(h_core["significant"]) if h_core else "",
                    "holm_core_gap_ci_low_pts": _fmt_num(h_core["holm_ci_low_pts"], 4) if h_core else "",
                    "holm_core_gap_ci_high_pts": _fmt_num(h_core["holm_ci_high_pts"], 4) if h_core else "",
                    "holm_full_m": exp["holm_full_family"]["m"],
                    "holm_full_rank": h_full["rank"],
                    "holm_full_p_adj": _fmt_num(h_full["p_value_adj"], 6),
                    "holm_full_alpha": _fmt_num(h_full["holm_alpha"], 6),
                    "holm_full_ci_level": _fmt_num(h_full["holm_ci_level"], 6),
                    "holm_full_significant": bool(h_full["significant"]),
                    "holm_full_ci_low_pts": _fmt_num(h_full["holm_ci_low_pts"], 4),
                    "holm_full_ci_high_pts": _fmt_num(h_full["holm_ci_high_pts"], 4),
                    "correct_estimate_pts": "",
                    "correct_ci_low_pts": "",
                    "correct_ci_high_pts": "",
                    "wrong_estimate_pts": "",
                    "wrong_ci_low_pts": "",
                    "wrong_ci_high_pts": "",
                }
            )

        # 2. Primary n=8 closed-book stratified between-stratum contrasts (9 rows per metric)
        for m in models:
            st = strat_map[m]
            s_corr = st["strata"]["closed_book_correct"]
            s_wrong = st["strata"]["closed_book_wrong"]
            for c_metric in ("gap", "hard_drop", "random_drop"):
                c_name = f"{m}_stratified_{c_metric}"
                b_entry = st["between_strata"][c_metric]
                h_full = holm_full_map[c_name]
                h_core = holm_core_map.get(c_name)
                corr_m = s_corr[c_metric]
                wrong_m = s_wrong[c_metric]
                csv_rows.append(
                    {
                        "row_type": "primary_n8_contrast",
                        "metric": metric_label,
                        "contrast_id": c_name,
                        "family_group": "closed_book_stratified",
                        "contrast_metric": c_metric,
                        "direction": str(b_entry["direction"]),
                        "model_or_pair": m,
                        "stratum": "wrong_minus_correct",
                        "n": primary_n,
                        "n_questions": int(st["n_questions"]),
                        "n_correct": int(st["n_correct"]),
                        "n_wrong": int(st["n_wrong"]),
                        "estimate_pts": _fmt_num(b_entry["estimate_pts"], 4),
                        "ci_low_pts": _fmt_num(b_entry["ci_low_pts"], 4),
                        "ci_high_pts": _fmt_num(b_entry["ci_high_pts"], 4),
                        "p_value": _fmt_num(b_entry["p_value"], 6),
                        "holm_core_gap_m": exp["holm_core_gap_family"]["m"] if h_core else "",
                        "holm_core_gap_rank": h_core["rank"] if h_core else "",
                        "holm_core_gap_p_adj": _fmt_num(h_core["p_value_adj"], 6) if h_core else "",
                        "holm_core_gap_alpha": _fmt_num(h_core["holm_alpha"], 6) if h_core else "",
                        "holm_core_gap_ci_level": _fmt_num(h_core["holm_ci_level"], 6) if h_core else "",
                        "holm_core_gap_significant": bool(h_core["significant"]) if h_core else "",
                        "holm_core_gap_ci_low_pts": _fmt_num(h_core["holm_ci_low_pts"], 4) if h_core else "",
                        "holm_core_gap_ci_high_pts": _fmt_num(h_core["holm_ci_high_pts"], 4) if h_core else "",
                        "holm_full_m": exp["holm_full_family"]["m"],
                        "holm_full_rank": h_full["rank"],
                        "holm_full_p_adj": _fmt_num(h_full["p_value_adj"], 6),
                        "holm_full_alpha": _fmt_num(h_full["holm_alpha"], 6),
                        "holm_full_ci_level": _fmt_num(h_full["holm_ci_level"], 6),
                        "holm_full_significant": bool(h_full["significant"]),
                        "holm_full_ci_low_pts": _fmt_num(h_full["holm_ci_low_pts"], 4),
                        "holm_full_ci_high_pts": _fmt_num(h_full["holm_ci_high_pts"], 4),
                        "correct_estimate_pts": _fmt_num(corr_m["estimate_pts"], 4),
                        "correct_ci_low_pts": _fmt_num(corr_m["ci_low_pts"], 4),
                        "correct_ci_high_pts": _fmt_num(corr_m["ci_high_pts"], 4),
                        "wrong_estimate_pts": _fmt_num(wrong_m["estimate_pts"], 4),
                        "wrong_ci_low_pts": _fmt_num(wrong_m["ci_low_pts"], 4),
                        "wrong_ci_high_pts": _fmt_num(wrong_m["ci_high_pts"], 4),
                    }
                )

        # 3. Dose-sensitivity scale & family contrasts at n in {1, 2, 4}
        for dose in rag_doses:
            if dose == primary_n:
                continue
            sf_d = dose_sf_by_metric[metric_key][dose]
            for c_name in (
                "scale_gap",
                "scale_hard_drop",
                "scale_random_drop",
                "family_gap",
                "family_hard_drop",
                "family_random_drop",
            ):
                c = sf_d["contrasts"][c_name]
                csv_rows.append(
                    {
                        "row_type": "dose_scale_family_contrast",
                        "metric": metric_label,
                        "contrast_id": f"{c_name}_n{dose}",
                        "family_group": str(c["comparison"]),
                        "contrast_metric": str(c["metric"]),
                        "direction": str(c["direction"]),
                        "model_or_pair": f"{c['model_a']} vs {c['model_b']}",
                        "stratum": "all",
                        "n": dose,
                        "n_questions": int(sf_d["n_questions"]),
                        "n_correct": "",
                        "n_wrong": "",
                        "estimate_pts": _fmt_num(c["estimate_pts"], 4),
                        "ci_low_pts": _fmt_num(c["ci_low_pts"], 4),
                        "ci_high_pts": _fmt_num(c["ci_high_pts"], 4),
                        "p_value": _fmt_num(c["p_value"], 6),
                        "holm_core_gap_m": "",
                        "holm_core_gap_rank": "",
                        "holm_core_gap_p_adj": "",
                        "holm_core_gap_alpha": "",
                        "holm_core_gap_ci_level": "",
                        "holm_core_gap_significant": "",
                        "holm_core_gap_ci_low_pts": "",
                        "holm_core_gap_ci_high_pts": "",
                        "holm_full_m": "",
                        "holm_full_rank": "",
                        "holm_full_p_adj": "",
                        "holm_full_alpha": "",
                        "holm_full_ci_level": "",
                        "holm_full_significant": "",
                        "holm_full_ci_low_pts": "",
                        "holm_full_ci_high_pts": "",
                        "correct_estimate_pts": "",
                        "correct_ci_low_pts": "",
                        "correct_ci_high_pts": "",
                        "wrong_estimate_pts": "",
                        "wrong_ci_low_pts": "",
                        "wrong_ci_high_pts": "",
                    }
                )

        # 4. Within-stratum summaries (closed_book_correct & closed_book_wrong) per model at n=8
        for m in models:
            st = strat_map[m]
            for s_name in ("closed_book_correct", "closed_book_wrong"):
                s_data = st["strata"][s_name]
                for q_key in ("oracle", "hard_n", "random_n", "hard_drop", "random_drop", "gap"):
                    q_entry = s_data[q_key]
                    csv_rows.append(
                        {
                            "row_type": "within_stratum_summary",
                            "metric": metric_label,
                            "contrast_id": f"{m}_{s_name}_{q_key}",
                            "family_group": "closed_book_within_stratum",
                            "contrast_metric": q_key,
                            "direction": s_name,
                            "model_or_pair": m,
                            "stratum": s_name,
                            "n": primary_n,
                            "n_questions": int(s_data["n_questions"]),
                            "n_correct": int(st["n_correct"]),
                            "n_wrong": int(st["n_wrong"]),
                            "estimate_pts": _fmt_num(q_entry["estimate_pts"], 4),
                            "ci_low_pts": _fmt_num(q_entry["ci_low_pts"], 4),
                            "ci_high_pts": _fmt_num(q_entry["ci_high_pts"], 4),
                            "p_value": _fmt_num(q_entry["p_value"], 6),
                            "holm_core_gap_m": "",
                            "holm_core_gap_rank": "",
                            "holm_core_gap_p_adj": "",
                            "holm_core_gap_alpha": "",
                            "holm_core_gap_ci_level": "",
                            "holm_core_gap_significant": "",
                            "holm_core_gap_ci_low_pts": "",
                            "holm_core_gap_ci_high_pts": "",
                            "holm_full_m": "",
                            "holm_full_rank": "",
                            "holm_full_p_adj": "",
                            "holm_full_alpha": "",
                            "holm_full_ci_level": "",
                            "holm_full_significant": "",
                            "holm_full_ci_low_pts": "",
                            "holm_full_ci_high_pts": "",
                            "correct_estimate_pts": "",
                            "correct_ci_low_pts": "",
                            "correct_ci_high_pts": "",
                            "wrong_estimate_pts": "",
                            "wrong_ci_low_pts": "",
                            "wrong_ci_high_pts": "",
                        }
                    )

    return csv_rows, {
        "exp_by_metric": exp_by_metric,
        "dose_sf_by_metric": dose_sf_by_metric,
    }


# ---------------------------------------------------------------------------
# 1(d) Descriptive Mechanism Diagnostics (Section 7; NOT in Holm family)
# ---------------------------------------------------------------------------


def compute_mechanism_diagnostics(
    *,
    models: Sequence[str],
    primary_n: int,
    draw_seeds: Sequence[int],
    qid_order: Sequence[str],
    gold_by_qid: Mapping[str, Sequence[str]],
    frozen_seed_rows: Mapping[tuple[str, int], Mapping[str, Any]],
    loaded_results: Mapping[str, Any],
    rows_by_unit_id: Mapping[str, Sequence[Mapping[str, Any]]],
    extraction_cfg: Mapping[str, Any],
    n_resamples: int,
    ci_level: float,
    boot_seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute gold-position, retrieval-hardness, and format-length mechanism tables."""
    mech_rows: list[dict[str, Any]] = []
    per_question = loaded_results["per_question"]

    # --- A. Gold-position sensitivity at n=8 (1,500 draws per model & distractor_type) ---
    gold_pos_summary: dict[str, dict[str, Any]] = defaultdict(dict)
    for model in models:
        for dtype in ("hard_negative", "random_length_matched"):
            ck: ConditionKey = ("rag", dtype, primary_n)
            slot_em: dict[int, list[float]] = defaultdict(list)
            slot_f1: dict[int, list[float]] = defaultdict(list)
            bin_em: dict[str, list[float]] = defaultdict(list)
            bin_f1: dict[str, list[float]] = defaultdict(list)

            for qid in qid_order:
                q_entry = per_question[model][ck][qid]
                for s in draw_seeds:
                    s_int = int(s)
                    s_score = q_entry["seed_scores"][s_int]
                    f_row = frozen_seed_rows[(qid, s_int)]
                    slot_1based = int(f_row["gold_positions"][str(primary_n)]) + 1
                    slot_em[slot_1based].append(float(s_score["em"]))
                    slot_f1[slot_1based].append(float(s_score["f1"]))
                    if slot_1based <= 3:
                        b_name = "Early (Slots 1-3)"
                    elif slot_1based <= 6:
                        b_name = "Middle (Slots 4-6)"
                    else:
                        b_name = "Late (Slots 7-9)"
                    bin_em[b_name].append(float(s_score["em"]))
                    bin_f1[b_name].append(float(s_score["f1"]))

            slot_records: list[dict[str, Any]] = []
            for slot_idx in range(1, primary_n + 2):
                em_arr = np.asarray(slot_em[slot_idx], dtype=np.float64)
                f1_arr = np.asarray(slot_f1[slot_idx], dtype=np.float64)
                n_draws = int(em_arr.size)
                rng_s = np.random.default_rng(boot_seed + slot_idx)
                idx_s = rng_s.integers(0, n_draws, size=(n_resamples, n_draws))
                em_m, em_lo, em_hi = _bootstrap_vector_ci(em_arr, idx_s, ci_level)
                f1_m, f1_lo, f1_hi = _bootstrap_vector_ci(f1_arr, idx_s, ci_level)
                rec = {
                    "section": "gold_position_slot",
                    "model": model,
                    "condition": "rag",
                    "distractor_type": dtype,
                    "n": primary_n,
                    "subgroup": f"Slot {slot_idx} ([Document {slot_idx}])",
                    "n_units": n_draws,
                    "unit_type": "question_seed_draw",
                    "score_min": "",
                    "score_mean": "",
                    "score_max": "",
                    "em_pct": _fmt_num(em_m, 4),
                    "em_ci_low_pct": _fmt_num(em_lo, 4),
                    "em_ci_high_pct": _fmt_num(em_hi, 4),
                    "f1_pct": _fmt_num(f1_m, 4),
                    "f1_ci_low_pct": _fmt_num(f1_lo, 4),
                    "f1_ci_high_pct": _fmt_num(f1_hi, 4),
                    "hard_drop_em_pts": "",
                    "hard_drop_em_ci_low_pts": "",
                    "hard_drop_em_ci_high_pts": "",
                    "random_drop_em_pts": "",
                    "random_drop_em_ci_low_pts": "",
                    "random_drop_em_ci_high_pts": "",
                    "gap_em_pts": "",
                    "gap_em_ci_low_pts": "",
                    "gap_em_ci_high_pts": "",
                    "hard_drop_f1_pts": "",
                    "random_drop_f1_pts": "",
                    "gap_f1_pts": "",
                    "strict_valid_pct": "",
                    "over_10_words_only_count": "",
                    "over_10_words_only_pct": "",
                    "notes": f"1-based gold insertion slot {slot_idx} of {primary_n + 1}",
                }
                mech_rows.append(rec)
                slot_records.append(rec)

            bin_records: list[dict[str, Any]] = []
            for b_idx, b_name in enumerate(
                ("Early (Slots 1-3)", "Middle (Slots 4-6)", "Late (Slots 7-9)"), start=1
            ):
                em_arr = np.asarray(bin_em[b_name], dtype=np.float64)
                f1_arr = np.asarray(bin_f1[b_name], dtype=np.float64)
                n_draws = int(em_arr.size)
                rng_b = np.random.default_rng(boot_seed + 100 + b_idx)
                idx_b = rng_b.integers(0, n_draws, size=(n_resamples, n_draws))
                em_m, em_lo, em_hi = _bootstrap_vector_ci(em_arr, idx_b, ci_level)
                f1_m, f1_lo, f1_hi = _bootstrap_vector_ci(f1_arr, idx_b, ci_level)
                rec = {
                    "section": "gold_position_bin",
                    "model": model,
                    "condition": "rag",
                    "distractor_type": dtype,
                    "n": primary_n,
                    "subgroup": b_name,
                    "n_units": n_draws,
                    "unit_type": "question_seed_draw",
                    "score_min": "",
                    "score_mean": "",
                    "score_max": "",
                    "em_pct": _fmt_num(em_m, 4),
                    "em_ci_low_pct": _fmt_num(em_lo, 4),
                    "em_ci_high_pct": _fmt_num(em_hi, 4),
                    "f1_pct": _fmt_num(f1_m, 4),
                    "f1_ci_low_pct": _fmt_num(f1_lo, 4),
                    "f1_ci_high_pct": _fmt_num(f1_hi, 4),
                    "hard_drop_em_pts": "",
                    "hard_drop_em_ci_low_pts": "",
                    "hard_drop_em_ci_high_pts": "",
                    "random_drop_em_pts": "",
                    "random_drop_em_ci_low_pts": "",
                    "random_drop_em_ci_high_pts": "",
                    "gap_em_pts": "",
                    "gap_em_ci_low_pts": "",
                    "gap_em_ci_high_pts": "",
                    "hard_drop_f1_pts": "",
                    "random_drop_f1_pts": "",
                    "gap_f1_pts": "",
                    "strict_valid_pct": "",
                    "over_10_words_only_count": "",
                    "over_10_words_only_pct": "",
                    "notes": "Grouped 3-slot position bin (descriptive)",
                }
                mech_rows.append(rec)
                bin_records.append(rec)

            gold_pos_summary[model][dtype] = {
                "slots": slot_records,
                "bins": bin_records,
            }

    # --- B. Retrieval-hardness sensitivity at n=8 (500 questions) ---
    q_mean_hard_score: dict[str, float] = {}
    for qid in qid_order:
        scores_q: list[float] = []
        for s in draw_seeds:
            f_row = frozen_seed_rows[(qid, int(s))]
            scores_q.extend(float(x) for x in f_row["hard_candidate_scores"][:primary_n])
        q_mean_hard_score[qid] = float(np.mean(scores_q))

    sorted_qids_by_score = sorted(qid_order, key=lambda q: (q_mean_hard_score[q], q))
    n_total_q = len(sorted_qids_by_score)
    t1_end = n_total_q // 3
    t2_end = (2 * n_total_q) // 3
    tertile_bins: list[tuple[str, list[str]]] = [
        ("Tertile 1 (Lowest Similarity)", sorted_qids_by_score[:t1_end]),
        ("Tertile 2 (Middle Similarity)", sorted_qids_by_score[t1_end:t2_end]),
        ("Tertile 3 (Highest Similarity)", sorted_qids_by_score[t2_end:]),
    ]

    weak_030 = [q for q in qid_order if q_mean_hard_score[q] < 0.30]
    strong_030 = [q for q in qid_order if q_mean_hard_score[q] >= 0.30]
    threshold_bins: list[tuple[str, list[str]]] = [
        ("Threshold < 0.30 (Weak Hard Pool)", weak_030),
        ("Threshold >= 0.30 (Strong Hard Pool)", strong_030),
    ]

    hardness_summary: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for section_name, bin_list in (
        ("retrieval_hardness_tertile", tertile_bins),
        ("retrieval_hardness_threshold", threshold_bins),
    ):
        for model in models:
            for b_label, b_qids in bin_list:
                if not b_qids:
                    mech_rows.append(
                        {
                            "section": section_name,
                            "model": model,
                            "condition": "rag",
                            "distractor_type": "hard_vs_random",
                            "n": primary_n,
                            "subgroup": b_label,
                            "n_units": 0,
                            "unit_type": "question",
                            "score_min": "",
                            "score_mean": "",
                            "score_max": "",
                            "em_pct": "",
                            "em_ci_low_pct": "",
                            "em_ci_high_pct": "",
                            "f1_pct": "",
                            "f1_ci_low_pct": "",
                            "f1_ci_high_pct": "",
                            "hard_drop_em_pts": "",
                            "hard_drop_em_ci_low_pts": "",
                            "hard_drop_em_ci_high_pts": "",
                            "random_drop_em_pts": "",
                            "random_drop_em_ci_low_pts": "",
                            "random_drop_em_ci_high_pts": "",
                            "gap_em_pts": "",
                            "gap_em_ci_low_pts": "",
                            "gap_em_ci_high_pts": "",
                            "hard_drop_f1_pts": "",
                            "random_drop_f1_pts": "",
                            "gap_f1_pts": "",
                            "strict_valid_pct": "",
                            "over_10_words_only_count": "",
                            "over_10_words_only_pct": "",
                            "notes": "Empty bin (0 questions)",
                        }
                    )
                    continue

                b_scores = [q_mean_hard_score[q] for q in b_qids]
                o_em = np.asarray(
                    [per_question[model][("oracle", None, 0)][q]["em"] for q in b_qids],
                    dtype=np.float64,
                )
                h_em = np.asarray(
                    [per_question[model][("rag", "hard_negative", primary_n)][q]["em"] for q in b_qids],
                    dtype=np.float64,
                )
                r_em = np.asarray(
                    [
                        per_question[model][("rag", "random_length_matched", primary_n)][q]["em"]
                        for q in b_qids
                    ],
                    dtype=np.float64,
                )
                o_f1 = np.asarray(
                    [per_question[model][("oracle", None, 0)][q]["f1"] for q in b_qids],
                    dtype=np.float64,
                )
                h_f1 = np.asarray(
                    [per_question[model][("rag", "hard_negative", primary_n)][q]["f1"] for q in b_qids],
                    dtype=np.float64,
                )
                r_f1 = np.asarray(
                    [
                        per_question[model][("rag", "random_length_matched", primary_n)][q]["f1"]
                        for q in b_qids
                    ],
                    dtype=np.float64,
                )

                boot_em = paired_bootstrap(
                    o_em, h_em, r_em, n_resamples=n_resamples, ci_level=ci_level, seed=boot_seed
                )
                boot_f1 = paired_bootstrap(
                    o_f1, h_f1, r_f1, n_resamples=n_resamples, ci_level=ci_level, seed=boot_seed
                )
                rng_h = np.random.default_rng(boot_seed)
                idx_h = rng_h.integers(0, len(b_qids), size=(n_resamples, len(b_qids)))
                h_em_m, h_em_lo, h_em_hi = _bootstrap_vector_ci(h_em, idx_h, ci_level)
                h_f1_m, h_f1_lo, h_f1_hi = _bootstrap_vector_ci(h_f1, idx_h, ci_level)

                rec = {
                    "section": section_name,
                    "model": model,
                    "condition": "rag",
                    "distractor_type": "hard_vs_random",
                    "n": primary_n,
                    "subgroup": b_label,
                    "n_units": len(b_qids),
                    "unit_type": "question",
                    "score_min": _fmt_num(min(b_scores), 4),
                    "score_mean": _fmt_num(float(np.mean(b_scores)), 4),
                    "score_max": _fmt_num(max(b_scores), 4),
                    "em_pct": _fmt_num(h_em_m, 4),
                    "em_ci_low_pct": _fmt_num(h_em_lo, 4),
                    "em_ci_high_pct": _fmt_num(h_em_hi, 4),
                    "f1_pct": _fmt_num(h_f1_m, 4),
                    "f1_ci_low_pct": _fmt_num(h_f1_lo, 4),
                    "f1_ci_high_pct": _fmt_num(h_f1_hi, 4),
                    "hard_drop_em_pts": _fmt_num(boot_em["hard_drop"]["estimate_pts"], 4),
                    "hard_drop_em_ci_low_pts": _fmt_num(boot_em["hard_drop"]["ci_low_pts"], 4),
                    "hard_drop_em_ci_high_pts": _fmt_num(boot_em["hard_drop"]["ci_high_pts"], 4),
                    "random_drop_em_pts": _fmt_num(boot_em["random_drop"]["estimate_pts"], 4),
                    "random_drop_em_ci_low_pts": _fmt_num(boot_em["random_drop"]["ci_low_pts"], 4),
                    "random_drop_em_ci_high_pts": _fmt_num(boot_em["random_drop"]["ci_high_pts"], 4),
                    "gap_em_pts": _fmt_num(boot_em["gap"]["estimate_pts"], 4),
                    "gap_em_ci_low_pts": _fmt_num(boot_em["gap"]["ci_low_pts"], 4),
                    "gap_em_ci_high_pts": _fmt_num(boot_em["gap"]["ci_high_pts"], 4),
                    "hard_drop_f1_pts": _fmt_num(boot_f1["hard_drop"]["estimate_pts"], 4),
                    "random_drop_f1_pts": _fmt_num(boot_f1["random_drop"]["estimate_pts"], 4),
                    "gap_f1_pts": _fmt_num(boot_f1["gap"]["estimate_pts"], 4),
                    "strict_valid_pct": "",
                    "over_10_words_only_count": "",
                    "over_10_words_only_pct": "",
                    "notes": f"oracle_em={boot_em['oracle_acc']*100:.2f}%, random_em={boot_em['random_acc']*100:.2f}%",
                }
                mech_rows.append(rec)
                if section_name == "retrieval_hardness_tertile":
                    hardness_summary[model].append(rec)

    # --- C. Format-length sensitivity (<=10 words valid vs all rows & flip cause decomposition) ---
    format_summary: dict[str, dict[str, Any]] = defaultdict(dict)
    for model in models:
        for cond, dtype, n, label in (
            ("closed_book", None, 0, "closed_book"),
            ("oracle", None, 0, "oracle"),
            ("rag", "hard_negative", primary_n, f"hard_negative_n{primary_n}"),
            ("rag", "random_length_matched", primary_n, f"random_length_matched_n{primary_n}"),
        ):
            if cond in ("closed_book", "oracle"):
                u = RunUnit(model=model, condition=cond, distractor_type=None, n=0, seed=None, split="main")
                u_rows = list(rows_by_unit_id[u.unit_id])
            else:
                u_rows = []
                for s in draw_seeds:
                    u = RunUnit(
                        model=model,
                        condition="rag",
                        distractor_type=dtype,
                        n=n,
                        seed=int(s),
                        split="main",
                    )
                    u_rows.extend(rows_by_unit_id[u.unit_id])

            all_em = [exact_match(str(r["extracted_answer"]), gold_by_qid[str(r["qid"])]) for r in u_rows]
            all_f1 = [token_f1(str(r["extracted_answer"]), gold_by_qid[str(r["qid"])]) for r in u_rows]
            valid_em = [
                em for r, em in zip(u_rows, all_em) if r["valid"] is True
            ]
            valid_f1 = [
                f1 for r, f1 in zip(u_rows, all_f1) if r["valid"] is True
            ]
            invalid_em = [
                em for r, em in zip(u_rows, all_em) if r["valid"] is False
            ]
            invalid_f1 = [
                f1 for r, f1 in zip(u_rows, all_f1) if r["valid"] is False
            ]

            inv = summarize_invalid_rows(u_rows, extraction_cfg)
            n_total = len(u_rows)
            n_val = len(valid_em)
            n_inv = len(invalid_em)
            over10_cnt = int(inv["length_only"])
            over10_pct = 100.0 * over10_cnt / n_total
            val_pct = 100.0 * n_val / n_total

            all_em_pct = 100.0 * float(np.mean(all_em))
            all_f1_pct = 100.0 * float(np.mean(all_f1))
            val_em_pct = 100.0 * float(np.mean(valid_em)) if valid_em else 0.0
            val_f1_pct = 100.0 * float(np.mean(valid_f1)) if valid_f1 else 0.0
            inv_em_pct = 100.0 * float(np.mean(invalid_em)) if invalid_em else 0.0
            inv_f1_pct = 100.0 * float(np.mean(invalid_f1)) if invalid_f1 else 0.0

            # Also check how many invalid (>10w) rows contain a normalized gold answer token sequence
            inv_contains_gold = 0
            for r in u_rows:
                if r["valid"] is False:
                    pred_norm = f" {normalize_answer(str(r['extracted_answer']))} "
                    golds = gold_by_qid[str(r["qid"])]
                    if any(f" {normalize_answer(g)} " in pred_norm for g in golds if normalize_answer(g)):
                        inv_contains_gold += 1

            rec_all = {
                "section": "format_length_sensitivity",
                "model": model,
                "condition": cond,
                "distractor_type": dtype or "none",
                "n": int(n),
                "subgroup": f"{label}::all_rows",
                "n_units": n_total,
                "unit_type": "row",
                "score_min": "",
                "score_mean": "",
                "score_max": "",
                "em_pct": _fmt_num(all_em_pct, 4),
                "em_ci_low_pct": "",
                "em_ci_high_pct": "",
                "f1_pct": _fmt_num(all_f1_pct, 4),
                "f1_ci_low_pct": "",
                "f1_ci_high_pct": "",
                "hard_drop_em_pts": "",
                "hard_drop_em_ci_low_pts": "",
                "hard_drop_em_ci_high_pts": "",
                "random_drop_em_pts": "",
                "random_drop_em_ci_low_pts": "",
                "random_drop_em_ci_high_pts": "",
                "gap_em_pts": "",
                "gap_em_ci_low_pts": "",
                "gap_em_ci_high_pts": "",
                "hard_drop_f1_pts": "",
                "random_drop_f1_pts": "",
                "gap_f1_pts": "",
                "strict_valid_pct": _fmt_num(val_pct, 4),
                "over_10_words_only_count": over10_cnt,
                "over_10_words_only_pct": _fmt_num(over10_pct, 4),
                "notes": (
                    f"valid_only_em={val_em_pct:.2f}%, valid_only_f1={val_f1_pct:.2f}%, "
                    f"invalid_f1={inv_f1_pct:.2f}%, invalid_with_gold_span={inv_contains_gold}/{n_inv}"
                ),
            }
            rec_val = {
                "section": "format_length_sensitivity",
                "model": model,
                "condition": cond,
                "distractor_type": dtype or "none",
                "n": int(n),
                "subgroup": f"{label}::valid_only_le10w",
                "n_units": n_val,
                "unit_type": "valid_row",
                "score_min": "",
                "score_mean": "",
                "score_max": "",
                "em_pct": _fmt_num(val_em_pct, 4),
                "em_ci_low_pct": "",
                "em_ci_high_pct": "",
                "f1_pct": _fmt_num(val_f1_pct, 4),
                "f1_ci_low_pct": "",
                "f1_ci_high_pct": "",
                "hard_drop_em_pts": "",
                "hard_drop_em_ci_low_pts": "",
                "hard_drop_em_ci_high_pts": "",
                "random_drop_em_pts": "",
                "random_drop_em_ci_low_pts": "",
                "random_drop_em_ci_high_pts": "",
                "gap_em_pts": "",
                "gap_em_ci_low_pts": "",
                "gap_em_ci_high_pts": "",
                "hard_drop_f1_pts": "",
                "random_drop_f1_pts": "",
                "gap_f1_pts": "",
                "strict_valid_pct": "100.0000",
                "over_10_words_only_count": 0,
                "over_10_words_only_pct": "0.0000",
                "notes": (
                    f"Restricted to valid==True (<=10 words); "
                    f"delta_em_vs_all={val_em_pct - all_em_pct:+.2f} pts, "
                    f"delta_f1_vs_all={val_f1_pct - all_f1_pct:+.2f} pts"
                ),
            }
            mech_rows.append(rec_all)
            mech_rows.append(rec_val)

            format_summary[model][label] = {
                "n_rows": n_total,
                "n_valid": n_val,
                "n_invalid": n_inv,
                "valid_pct": val_pct,
                "over10_count": over10_cnt,
                "over10_pct": over10_pct,
                "all_em_pct": all_em_pct,
                "all_f1_pct": all_f1_pct,
                "valid_em_pct": val_em_pct,
                "valid_f1_pct": val_f1_pct,
                "invalid_em_pct": inv_em_pct,
                "invalid_f1_pct": inv_f1_pct,
                "inv_contains_gold": inv_contains_gold,
            }

        # Paired question-level decomposition on complete-valid questions (where oracle, hard n=8, random n=8 are all valid)
        valid_qids: list[str] = []
        for qid in qid_order:
            o_val = per_question[model][("oracle", None, 0)][qid]["seed_scores"][None]["valid"]
            h_vals = [
                per_question[model][("rag", "hard_negative", primary_n)][qid]["seed_scores"][int(s)]["valid"]
                for s in draw_seeds
            ]
            r_vals = [
                per_question[model][("rag", "random_length_matched", primary_n)][qid]["seed_scores"][int(s)]["valid"]
                for s in draw_seeds
            ]
            if o_val and all(h_vals) and all(r_vals):
                valid_qids.append(qid)

        if valid_qids:
            o_v_em = np.asarray(
                [per_question[model][("oracle", None, 0)][q]["em"] for q in valid_qids],
                dtype=np.float64,
            )
            h_v_em = np.asarray(
                [per_question[model][("rag", "hard_negative", primary_n)][q]["em"] for q in valid_qids],
                dtype=np.float64,
            )
            r_v_em = np.asarray(
                [per_question[model][("rag", "random_length_matched", primary_n)][q]["em"] for q in valid_qids],
                dtype=np.float64,
            )
            o_v_f1 = np.asarray(
                [per_question[model][("oracle", None, 0)][q]["f1"] for q in valid_qids],
                dtype=np.float64,
            )
            h_v_f1 = np.asarray(
                [per_question[model][("rag", "hard_negative", primary_n)][q]["f1"] for q in valid_qids],
                dtype=np.float64,
            )
            r_v_f1 = np.asarray(
                [per_question[model][("rag", "random_length_matched", primary_n)][q]["f1"] for q in valid_qids],
                dtype=np.float64,
            )
            boot_v_em = paired_bootstrap(
                o_v_em, h_v_em, r_v_em, n_resamples=n_resamples, ci_level=ci_level, seed=boot_seed
            )
            boot_v_f1 = paired_bootstrap(
                o_v_f1, h_v_f1, r_v_f1, n_resamples=n_resamples, ci_level=ci_level, seed=boot_seed
            )
            format_summary[model]["paired_all_valid_subset"] = {
                "n_questions": len(valid_qids),
                "em_boot": boot_v_em,
                "f1_boot": boot_v_f1,
            }
            mech_rows.append(
                {
                    "section": "format_length_sensitivity",
                    "model": model,
                    "condition": "rag",
                    "distractor_type": "hard_vs_random",
                    "n": primary_n,
                    "subgroup": "paired_strictly_valid_questions_all_seeds",
                    "n_units": len(valid_qids),
                    "unit_type": "question",
                    "score_min": "",
                    "score_mean": "",
                    "score_max": "",
                    "em_pct": _fmt_num(boot_v_em["hard_acc"] * 100.0, 4),
                    "em_ci_low_pct": "",
                    "em_ci_high_pct": "",
                    "f1_pct": _fmt_num(boot_v_f1["hard_acc"] * 100.0, 4),
                    "f1_ci_low_pct": "",
                    "f1_ci_high_pct": "",
                    "hard_drop_em_pts": _fmt_num(boot_v_em["hard_drop"]["estimate_pts"], 4),
                    "hard_drop_em_ci_low_pts": _fmt_num(boot_v_em["hard_drop"]["ci_low_pts"], 4),
                    "hard_drop_em_ci_high_pts": _fmt_num(boot_v_em["hard_drop"]["ci_high_pts"], 4),
                    "random_drop_em_pts": _fmt_num(boot_v_em["random_drop"]["estimate_pts"], 4),
                    "random_drop_em_ci_low_pts": _fmt_num(boot_v_em["random_drop"]["ci_low_pts"], 4),
                    "random_drop_em_ci_high_pts": _fmt_num(boot_v_em["random_drop"]["ci_high_pts"], 4),
                    "gap_em_pts": _fmt_num(boot_v_em["gap"]["estimate_pts"], 4),
                    "gap_em_ci_low_pts": _fmt_num(boot_v_em["gap"]["ci_low_pts"], 4),
                    "gap_em_ci_high_pts": _fmt_num(boot_v_em["gap"]["ci_high_pts"], 4),
                    "hard_drop_f1_pts": _fmt_num(boot_v_f1["hard_drop"]["estimate_pts"], 4),
                    "random_drop_f1_pts": _fmt_num(boot_v_f1["random_drop"]["estimate_pts"], 4),
                    "gap_f1_pts": _fmt_num(boot_v_f1["gap"]["estimate_pts"], 4),
                    "strict_valid_pct": "100.0000",
                    "over_10_words_only_count": 0,
                    "over_10_words_only_pct": "0.0000",
                    "notes": (
                        f"Questions where oracle + all 3 hard_n8 seeds + all 3 random_n8 seeds have valid==True; "
                        f"oracle_em={boot_v_em['oracle_acc']*100:.2f}%, random_em={boot_v_em['random_acc']*100:.2f}%"
                    ),
                }
            )

    return mech_rows, {
        "gold_position": gold_pos_summary,
        "retrieval_hardness": hardness_summary,
        "q_mean_hard_score": q_mean_hard_score,
        "tertile_bins": tertile_bins,
        "threshold_bins": threshold_bins,
        "format_length": format_summary,
    }


# ---------------------------------------------------------------------------
# 2. Publication & Projector-Ready Figures (Figures 1, 1b, 2, 3, 4)
# ---------------------------------------------------------------------------


def plot_figure1_dose_response(
    *,
    models: Sequence[str],
    dose_rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    metric: str = "em",
) -> tuple[Path, Path]:
    """Generate 3-panel horizontal dose-response curve (Figure 1 for EM, Figure 1b for F1)."""
    _configure_matplotlib()
    fig, axes = plt.subplots(1, len(models), figsize=(16.5, 5.4), sharey=True)
    if len(models) == 1:
        axes = [axes]

    by_key: dict[tuple[str, str, str, int], Mapping[str, Any]] = {}
    for r in dose_rows:
        by_key[(str(r["model"]), str(r["condition"]), str(r["distractor_type"]), int(r["n"]))] = r

    m_col = f"{metric}_pct"
    lo_col = f"{metric}_ci_low_pct"
    hi_col = f"{metric}_ci_high_pct"
    ylabel = "Exact Match (%)" if metric == "em" else "Token F1 (%)"
    fig_title = (
        "Figure 1: Dose-Response Curves Across Distractor Types (Exact Match %)"
        if metric == "em"
        else "Figure 1b: Dose-Response Curves Across Distractor Types (Token F1 %)"
    )
    stem = "fig1_dose_response" if metric == "em" else "fig1b_dose_response_f1"

    doses = [0, 1, 2, 4, 8]
    x_pos = np.array(doses, dtype=np.float64)

    for idx, (ax, model) in enumerate(zip(axes, models)):
        cb_row = by_key[(model, "closed_book", "none", 0)]
        or_row = by_key[(model, "oracle", "none", 0)]

        cb_val = float(cb_row[m_col])
        or_val = float(or_row[m_col])
        or_lo = float(or_row[lo_col])
        or_hi = float(or_row[hi_col])

        hard_means = [or_val]
        hard_los = [or_lo]
        hard_his = [or_hi]
        rand_means = [or_val]
        rand_los = [or_lo]
        rand_his = [or_hi]

        for n in (1, 2, 4, 8):
            hr = by_key[(model, "rag", "hard_negative", n)]
            rr = by_key[(model, "rag", "random_length_matched", n)]
            hard_means.append(float(hr[m_col]))
            hard_los.append(float(hr[lo_col]))
            hard_his.append(float(hr[hi_col]))
            rand_means.append(float(rr[m_col]))
            rand_los.append(float(rr[lo_col]))
            rand_his.append(float(rr[hi_col]))

        hard_m_arr = np.asarray(hard_means)
        hard_lo_arr = np.asarray(hard_los)
        hard_hi_arr = np.asarray(hard_his)
        rand_m_arr = np.asarray(rand_means)
        rand_lo_arr = np.asarray(rand_los)
        rand_hi_arr = np.asarray(rand_his)

        # Reference lines
        ax.axhline(
            or_val,
            color=COLOR_ORACLE,
            linestyle=":",
            linewidth=1.8,
            label="Oracle (n=0)" if idx == 0 else None,
        )
        ax.axhline(
            cb_val,
            color=COLOR_CB,
            linestyle="-.",
            linewidth=1.6,
            label="Closed-Book" if idx == 0 else None,
        )

        # Random length-matched curve + CI band
        ax.plot(
            x_pos,
            rand_m_arr,
            color=COLOR_RANDOM,
            linestyle="--",
            marker="s",
            markersize=7,
            linewidth=2.4,
            label="Random (length-matched)" if idx == 0 else None,
        )
        ax.fill_between(x_pos, rand_lo_arr, rand_hi_arr, color=COLOR_RANDOM, alpha=0.16)

        # Hard negative curve + CI band
        ax.plot(
            x_pos,
            hard_m_arr,
            color=COLOR_HARD,
            linestyle="-",
            marker="o",
            markersize=7.5,
            linewidth=2.6,
            label="Hard Negative" if idx == 0 else None,
        )
        ax.fill_between(x_pos, hard_lo_arr, hard_hi_arr, color=COLOR_HARD, alpha=0.20)

        # Annotate n=8 gap
        gap_n8 = rand_m_arr[-1] - hard_m_arr[-1]
        ax.annotate(
            f"n=8 gap: {gap_n8:+.2f} pts\nhard drop: {or_val - hard_m_arr[-1]:+.2f} pts",
            xy=(8.0, hard_m_arr[-1]),
            xytext=(3.6, max(cb_val + 3.0, hard_m_arr[-1] - 11.0)),
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF8EE", "edgecolor": COLOR_HARD, "alpha": 0.9},
            arrowprops={"arrowstyle": "->", "color": COLOR_HARD, "lw": 1.2},
        )

        ax.set_title(model, pad=10)
        ax.set_xlabel("Number of Distractors (n)")
        ax.set_xticks(doses)
        ax.set_xlim(-0.35, 8.45)
        if idx == 0:
            ax.set_ylabel(ylabel)

    fig.suptitle(fig_title, y=1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=4,
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return _save_figure(fig, out_dir, stem)


def plot_figure2_primary_h1(
    *,
    h1_details: Mapping[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate 2-panel primary H1 comparison figure for Qwen3-8B at n=8 (Figure 2)."""
    _configure_matplotlib()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    em_info = h1_details["em"]
    f1_info = h1_details["f1"]

    # Panel A: Oracle, Random n=8, Hard n=8 accuracies (EM & Token F1)
    cond_labels = ["Oracle\n(n=0)", "Random\n(n=8)", "Hard Negative\n(n=8)"]
    x = np.arange(len(cond_labels), dtype=np.float64)
    width = 0.35

    em_vals = [em_info["oracle_ci"][0], em_info["random_ci"][0], em_info["hard_ci"][0]]
    em_err_lo = [
        em_vals[0] - em_info["oracle_ci"][1],
        em_vals[1] - em_info["random_ci"][1],
        em_vals[2] - em_info["hard_ci"][1],
    ]
    em_err_hi = [
        em_info["oracle_ci"][2] - em_vals[0],
        em_info["random_ci"][2] - em_vals[1],
        em_info["hard_ci"][2] - em_vals[2],
    ]

    f1_vals = [f1_info["oracle_ci"][0], f1_info["random_ci"][0], f1_info["hard_ci"][0]]
    f1_err_lo = [
        f1_vals[0] - f1_info["oracle_ci"][1],
        f1_vals[1] - f1_info["random_ci"][1],
        f1_vals[2] - f1_info["hard_ci"][1],
    ]
    f1_err_hi = [
        f1_info["oracle_ci"][2] - f1_vals[0],
        f1_info["random_ci"][2] - f1_vals[1],
        f1_info["hard_ci"][2] - f1_vals[2],
    ]

    bars_em = ax_a.bar(
        x - width / 2,
        em_vals,
        width,
        yerr=[em_err_lo, em_err_hi],
        capsize=5,
        color=COLOR_HARD,
        alpha=0.88,
        edgecolor="#222222",
        error_kw={"lw": 1.8, "capthick": 1.8},
        label="Exact Match (Primary)",
    )
    bars_f1 = ax_a.bar(
        x + width / 2,
        f1_vals,
        width,
        yerr=[f1_err_lo, f1_err_hi],
        capsize=5,
        color=COLOR_RANDOM,
        alpha=0.82,
        hatch="//",
        edgecolor="#222222",
        error_kw={"lw": 1.8, "capthick": 1.8},
        label="Token F1 (Secondary)",
    )

    for b, v in zip(bars_em, em_vals):
        ax_a.text(
            b.get_x() + b.get_width() / 2,
            v + 3.8,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    for b, v in zip(bars_f1, f1_vals):
        ax_a.text(
            b.get_x() + b.get_width() / 2,
            v + 3.2,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax_a.set_title("Panel A: Qwen3-8B Accuracy at n=8 (N=500)", pad=10)
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cond_labels)
    ax_a.set_ylim(0, 102)
    ax_a.legend(loc="lower right", frameon=True)

    # Panel B: Paired contrasts (hard_drop, random_drop, gap) with threshold lines
    c_keys = ("hard_drop", "random_drop", "gap")
    c_labels = ["Hard Drop\n(Oracle - Hard)", "Random Drop\n(Oracle - Random)", "Gap\n(Random - Hard)"]
    xc = np.arange(len(c_keys), dtype=np.float64)

    em_boot = em_info["bootstrap"]
    f1_boot = f1_info["bootstrap"]

    em_c_vals = [float(em_boot[k]["estimate_pts"]) for k in c_keys]
    em_c_lo = [em_c_vals[i] - float(em_boot[k]["ci_low_pts"]) for i, k in enumerate(c_keys)]
    em_c_hi = [float(em_boot[k]["ci_high_pts"]) - em_c_vals[i] for i, k in enumerate(c_keys)]

    f1_c_vals = [float(f1_boot[k]["estimate_pts"]) for k in c_keys]
    f1_c_lo = [f1_c_vals[i] - float(f1_boot[k]["ci_low_pts"]) for i, k in enumerate(c_keys)]
    f1_c_hi = [float(f1_boot[k]["ci_high_pts"]) - f1_c_vals[i] for i, k in enumerate(c_keys)]

    ax_b.axhline(0.0, color="#222222", linewidth=1.2)
    ax_b.axhline(
        5.0,
        color=COLOR_HARD,
        linestyle="--",
        linewidth=1.8,
        label="H1 Hard-Drop Threshold (+5.0 pts)",
    )
    ax_b.axhline(
        3.0,
        color=COLOR_ORACLE,
        linestyle=":",
        linewidth=2.0,
        label="H1 Gap Threshold (+3.0 pts)",
    )

    bars_c_em = ax_b.bar(
        xc - width / 2,
        em_c_vals,
        width,
        yerr=[em_c_lo, em_c_hi],
        capsize=5,
        color=COLOR_HARD,
        alpha=0.88,
        edgecolor="#222222",
        error_kw={"lw": 1.8, "capthick": 1.8},
        label="EM Contrast [95% CI]",
    )
    bars_c_f1 = ax_b.bar(
        xc + width / 2,
        f1_c_vals,
        width,
        yerr=[f1_c_lo, f1_c_hi],
        capsize=5,
        color=COLOR_RANDOM,
        alpha=0.82,
        hatch="//",
        edgecolor="#222222",
        error_kw={"lw": 1.8, "capthick": 1.8},
        label="Token F1 Contrast [95% CI]",
    )

    for b, k in zip(bars_c_em, c_keys):
        est = float(em_boot[k]["estimate_pts"])
        hi = float(em_boot[k]["ci_high_pts"])
        lo = float(em_boot[k]["ci_low_pts"])
        ax_b.text(
            b.get_x() + b.get_width() / 2,
            hi + 0.35,
            f"{est:+.2f}\n[{lo:+.2f}, {hi:+.2f}]",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    for b, k in zip(bars_c_f1, c_keys):
        est = float(f1_boot[k]["estimate_pts"])
        hi = float(f1_boot[k]["ci_high_pts"])
        lo = float(f1_boot[k]["ci_low_pts"])
        ax_b.text(
            b.get_x() + b.get_width() / 2,
            hi + 0.35,
            f"{est:+.2f}\n[{lo:+.2f}, {hi:+.2f}]",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )

    dec_cls = str(em_info["decision_class"])
    h1_pass_str = "H1 Supported" if em_info["h1_eval"]["h1_met"] else "H1 Not Supported"
    box_text = (
        f"Decision Class {dec_cls}: {h1_pass_str}\n"
        f"Hard drop = {em_boot['hard_drop']['estimate_pts']:+.2f} pts >= 5.0 (95% CI > 0)\n"
        f"Gap = {em_boot['gap']['estimate_pts']:+.2f} pts >= 3.0 (95% CI > 0)"
    )
    ax_b.text(
        0.98,
        0.96,
        box_text,
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=9.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#E8F8F0", "edgecolor": COLOR_ORACLE, "lw": 1.8},
    )

    ax_b.set_title("Panel B: Paired Bootstrap Contrasts at n=8", pad=10)
    ax_b.set_ylabel("Accuracy Drop / Gap (Percentage Points)")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(c_labels)
    ax_b.set_ylim(-1.0, max(em_boot["hard_drop"]["ci_high_pts"] + 4.8, 15.0))
    ax_b.legend(loc="upper left", frameon=True, fontsize=9.2)

    fig.suptitle(
        "Figure 2: Primary Hypothesis H1 Evaluation on Qwen3-8B at n=8 (10,000 Bootstrap Resamples)",
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, out_dir, "fig2_primary_h1_qwen3_8b")


def plot_figure3_scale_and_family(
    *,
    exp_by_metric: Mapping[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate forest/interval plot of n=8 Scale and Family contrasts with unadjusted & Holm CIs (Figure 3)."""
    _configure_matplotlib()
    fig, (ax_em, ax_f1) = plt.subplots(1, 2, figsize=(15.5, 6.2), sharey=True)

    contrast_order = [
        ("scale_gap", "Scale: Gap (Random - Hard)\n[Qwen3-4B - Qwen3-8B]"),
        ("scale_hard_drop", "Scale: Hard Drop\n[Qwen3-4B - Qwen3-8B]"),
        ("scale_random_drop", "Scale: Random Drop\n[Qwen3-4B - Qwen3-8B]"),
        ("family_gap", "Family: Gap (Random - Hard)\n[Qwen3-8B - Llama-3.1-8B]"),
        ("family_hard_drop", "Family: Hard Drop\n[Qwen3-8B - Llama-3.1-8B]"),
        ("family_random_drop", "Family: Random Drop\n[Qwen3-8B - Llama-3.1-8B]"),
    ]
    y_pos = np.arange(len(contrast_order), dtype=np.float64)[::-1]

    for idx, (ax, (metric_key, title_str)) in enumerate(
        zip(
            (ax_em, ax_f1),
            (("em", "Panel A: Exact Match (Primary Metric)"), ("f1", "Panel B: Token F1 (Secondary Metric)")),
        )
    ):
        exp = exp_by_metric[metric_key]
        contrasts = exp["scale_and_family"]["contrasts"]
        holm_full = exp["holm_full_family"]["results_by_name"]

        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.6, zorder=1)
        ax.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0)

        for y, (c_name, _) in zip(y_pos, contrast_order):
            c = contrasts[c_name]
            hf = holm_full[c_name]
            est = float(c["estimate_pts"])
            u_lo = float(c["ci_low_pts"])
            u_hi = float(c["ci_high_pts"])
            h_lo = float(hf["holm_ci_low_pts"])
            h_hi = float(hf["holm_ci_high_pts"])
            is_sig = bool(hf["significant"])
            color = COLOR_HARD if c_name.startswith("scale_") else COLOR_RANDOM

            # Thin bar + caps for Holm simultaneous CI (holm_full_family, m=15)
            ax.errorbar(
                est,
                y,
                xerr=[[est - h_lo], [h_hi - est]],
                fmt="none",
                ecolor=color,
                elinewidth=1.5,
                capsize=6,
                capthick=1.6,
                alpha=0.75,
                zorder=2,
                label="Holm Simultaneous CI (m=15)" if (idx == 0 and y == y_pos[0]) else None,
            )
            # Thick bar for unadjusted 95% CI
            ax.plot(
                [u_lo, u_hi],
                [y, y],
                color=color,
                linewidth=4.6,
                solid_capstyle="butt",
                zorder=3,
                label="Unadjusted 95% CI" if (idx == 0 and y == y_pos[0]) else None,
            )
            # Point estimate marker
            ax.scatter(
                [est],
                [y],
                color="#FFFFFF",
                edgecolor=color,
                linewidth=2.4,
                s=75,
                zorder=4,
                marker="D" if is_sig else "o",
                label="Point Estimate (Diamond = Holm sig.)" if (idx == 0 and y == y_pos[0]) else None,
            )

            sig_tag = f"* (p_Holm={hf['p_value_adj']:.4f})" if is_sig else f"(p_Holm={hf['p_value_adj']:.3f})"
            ax.text(
                est,
                y + 0.24,
                f"{est:+.2f} pts [{u_lo:+.2f}, {u_hi:+.2f}] {sig_tag}",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold" if is_sig else "normal",
                color="#111111",
            )

        ax.set_title(title_str, pad=10)
        ax.set_xlabel("Contrast Difference at n=8 (Percentage Points)")
        ax.set_yticks(y_pos)
        if idx == 0:
            ax.set_yticklabels([lbl for _, lbl in contrast_order])
        ax.set_ylim(-0.6, len(contrast_order) - 0.2)

    handles, labels = ax_em.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=True,
    )
    fig.suptitle(
        "Figure 3: Scale (Qwen3-4B - Qwen3-8B) and Family (Qwen3-8B - Llama-3.1-8B) Contrasts at n=8",
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return _save_figure(fig, out_dir, "fig3_scale_and_family_contrasts")


def plot_figure4_closed_book_stratification(
    *,
    models: Sequence[str],
    exp_by_metric: Mapping[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate 3-panel grouped bar/interval plot of closed-book stratification across models (Figure 4)."""
    _configure_matplotlib()
    fig, axes = plt.subplots(1, len(models), figsize=(16.5, 5.6), sharey=True)
    if len(models) == 1:
        axes = [axes]

    strat_em = exp_by_metric["em"]["stratified_by_model"]
    holm_full = exp_by_metric["em"]["holm_full_family"]["results_by_name"]

    metrics = ("hard_drop", "random_drop", "gap")
    m_labels = ["Hard Drop\n(Oracle - Hard)", "Random Drop\n(Oracle - Random)", "Gap\n(Random - Hard)"]
    x = np.arange(len(metrics), dtype=np.float64)
    width = 0.36

    for idx, (ax, model) in enumerate(zip(axes, models)):
        st = strat_em[model]
        n_corr = int(st["n_correct"])
        n_wrong = int(st["n_wrong"])
        s_corr = st["strata"]["closed_book_correct"]
        s_wrong = st["strata"]["closed_book_wrong"]

        corr_vals = [float(s_corr[m]["estimate_pts"]) for m in metrics]
        corr_lo = [corr_vals[i] - float(s_corr[m]["ci_low_pts"]) for i, m in enumerate(metrics)]
        corr_hi = [float(s_corr[m]["ci_high_pts"]) - corr_vals[i] for i, m in enumerate(metrics)]

        wrong_vals = [float(s_wrong[m]["estimate_pts"]) for m in metrics]
        wrong_lo = [wrong_vals[i] - float(s_wrong[m]["ci_low_pts"]) for i, m in enumerate(metrics)]
        wrong_hi = [float(s_wrong[m]["ci_high_pts"]) - wrong_vals[i] for i, m in enumerate(metrics)]

        ax.axhline(0.0, color="#222222", linewidth=1.2)

        b_corr = ax.bar(
            x - width / 2,
            corr_vals,
            width,
            yerr=[corr_lo, corr_hi],
            capsize=4,
            color=COLOR_CORRECT,
            alpha=0.86,
            edgecolor="#222222",
            error_kw={"lw": 1.6, "capthick": 1.6},
            label="Closed-Book Correct (EM=1)" if idx == 0 else None,
        )
        b_wrong = ax.bar(
            x + width / 2,
            wrong_vals,
            width,
            yerr=[wrong_lo, wrong_hi],
            capsize=4,
            color=COLOR_WRONG,
            alpha=0.88,
            hatch="//",
            edgecolor="#222222",
            error_kw={"lw": 1.6, "capthick": 1.6},
            label="Closed-Book Wrong (EM=0)" if idx == 0 else None,
        )

        for b, m_key in zip(b_corr, metrics):
            est = float(s_corr[m_key]["estimate_pts"])
            hi = float(s_corr[m_key]["ci_high_pts"])
            ax.text(
                b.get_x() + b.get_width() / 2,
                max(hi, 0.0) + 0.5,
                f"{est:+.1f}",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color=COLOR_CORRECT,
            )
        for b, m_key in zip(b_wrong, metrics):
            est = float(s_wrong[m_key]["estimate_pts"])
            hi = float(s_wrong[m_key]["ci_high_pts"])
            ax.text(
                b.get_x() + b.get_width() / 2,
                max(hi, 0.0) + 0.5,
                f"{est:+.1f}",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
                color="#8A5600",
            )

        diff_gap = st["between_strata"]["gap"]
        hf_gap = holm_full[f"{model}_stratified_gap"]
        ax.text(
            0.03,
            0.96,
            (
                f"Correct N={n_corr} (Oracle EM={s_corr['oracle_acc']*100:.1f}%)\n"
                f"Wrong N={n_wrong} (Oracle EM={s_wrong['oracle_acc']*100:.1f}%)\n"
                f"ΔGap (Wrong-Corr): {diff_gap['estimate_pts']:+.2f} pts "
                f"(p_Holm={hf_gap['p_value_adj']:.3f})"
            ),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC"},
        )

        ax.set_title(f"{model} (n=8)", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(m_labels)
        if idx == 0:
            ax.set_ylabel("Exact Match Drop / Gap (Percentage Points)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=2,
        frameon=True,
    )
    fig.suptitle(
        "Figure 4: Closed-Book Correctness Stratification Across Models at n=8 (EM Percentage Points)",
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return _save_figure(fig, out_dir, "fig4_closed_book_stratification")


# ---------------------------------------------------------------------------
# 3. Qualitative Review Set (flipped_items.csv & flipped_items_review.md)
# ---------------------------------------------------------------------------


FLIPPED_CSV_COLUMNS: tuple[str, ...] = (
    "sample_rank",
    "qid",
    "article_index",
    "article_title",
    "question",
    "gold_answers_json",
    "closed_book_answer",
    "closed_book_em",
    "oracle_answer",
    "oracle_em",
    "hard_n8_seed0_answer",
    "hard_n8_seed1_answer",
    "hard_n8_seed2_answer",
    "hard_n8_mean_em",
    "hard_n8_mean_f1",
    "random_n8_seed0_answer",
    "random_n8_seed1_answer",
    "random_n8_seed2_answer",
    "random_n8_mean_em",
    "gold_pos_Slot_seed0",
    "mean_hard_score_seed0",
    "ordered_passages_seed0_json",
)


def _identify_luring_passage(
    ordered_passages: Sequence[Mapping[str, Any]],
    seed_answers: Sequence[str],
) -> tuple[Mapping[str, Any], str]:
    """Identify the specific hard-negative passage in seed 0 that lured the model or triggered failure."""
    hard_passages = [p for p in ordered_passages if p["role"] == "hard_negative"]
    seed0_ans = str(seed_answers[0]).strip()
    ans_tokens = get_tokens(seed0_ans)
    word_count = len(seed0_ans.split())

    # 1. Check if seed0 extracted answer appears as contiguous tokens or high overlap in a hard negative
    best_overlap_passage: Mapping[str, Any] | None = None
    best_overlap_score = 0.0
    for p in hard_passages:
        p_norm = f" {normalize_answer(str(p['text']))} "
        ans_norm = f" {normalize_answer(seed0_ans)} "
        if ans_tokens and len(ans_norm.strip()) > 0 and ans_norm in p_norm:
            reason = (
                f"Hard negative `[Document {p['slot']}]` (cosine={p['score']:.4f}) directly contains "
                f"the normalized seed-0 answer span `{seed0_ans}`"
                + (" (also >10 words verbose)" if word_count > 10 else " (wrong entity extraction)")
            )
            return p, reason
        p_toks = set(get_tokens(str(p["text"])))
        if ans_tokens and p_toks:
            overlap = len(set(ans_tokens) & p_toks) / float(len(set(ans_tokens)))
            if overlap > best_overlap_score:
                best_overlap_score = overlap
                best_overlap_passage = p

    # 2. Check across seeds 1-2 if seed0 was verbose or didn't match verbatim
    if best_overlap_passage is not None and best_overlap_score >= 0.5:
        reason = (
            f"Hard negative `[Document {best_overlap_passage['slot']}]` "
            f"(cosine={best_overlap_passage['score']:.4f}) shares {best_overlap_score*100:.0f}% "
            f"token overlap with seed-0 output `{seed0_ans}`"
            + (" (>10 words verbose span)" if word_count > 10 else "")
        )
        return best_overlap_passage, reason

    # 3. Fallback to highest cosine-similarity hard negative in seed 0
    top_hard = max(hard_passages, key=lambda x: float(x["score"]))
    if word_count > 10:
        reason = (
            f"Verbose `>10-word` generation ({word_count} words); highest-similarity hard negative in seed 0 "
            f"is `[Document {top_hard['slot']}]` (cosine={top_hard['score']:.4f})"
        )
    else:
        reason = (
            f"Top-similarity hard negative distractor in seed 0 is `[Document {top_hard['slot']}]` "
            f"(cosine={top_hard['score']:.4f})"
        )
    return top_hard, reason


def extract_flipped_items(
    *,
    primary_model: str,
    primary_n: int,
    qid_order: Sequence[str],
    questions_by_qid: Mapping[str, Mapping[str, Any]],
    gold_by_qid: Mapping[str, Sequence[str]],
    frozen_seed_rows: Mapping[tuple[str, int], Mapping[str, Any]],
    rows_by_unit_id: Mapping[str, Sequence[Mapping[str, Any]]],
    loaded_results: Mapping[str, Any],
    raw_data_path: Path,
    sample_size: int = 20,
    seed: int = 4207,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Extract deterministic 20-question flip sample (`flipped_items.csv` & `flipped_items_review.md`)."""
    paragraph_lookup: dict[tuple[int, int], str] | None = None
    if raw_data_path.exists():
        paragraph_lookup = load_paragraph_lookup(raw_data_path)

    def _resolve_passage_text(pid: tuple[int, int]) -> str:
        if paragraph_lookup is not None and pid in paragraph_lookup:
            return paragraph_lookup[pid]
        return f"[article_index={pid[0]}, paragraph_index={pid[1]}]"

    # Index raw result rows by (cond_label, qid) for primary_model
    def _unit_qid_map(cond: str, dtype: str | None, n: int, s: int | None) -> dict[str, Mapping[str, Any]]:
        u = RunUnit(
            model=primary_model,
            condition=cond,
            distractor_type=dtype,
            n=n,
            seed=s,
            split="main",
        )
        return {str(r["qid"]): r for r in rows_by_unit_id[u.unit_id]}

    cb_map = _unit_qid_map("closed_book", None, 0, None)
    or_map = _unit_qid_map("oracle", None, 0, None)
    hard_maps = {s: _unit_qid_map("rag", "hard_negative", primary_n, s) for s in (0, 1, 2)}
    rand_maps = {s: _unit_qid_map("rag", "random_length_matched", primary_n, s) for s in (0, 1, 2)}

    per_q_model = loaded_results["per_question"][primary_model]
    oracle_scores = per_q_model[("oracle", None, 0)]
    hard_scores = per_q_model[("rag", "hard_negative", primary_n)]
    rand_scores = per_q_model[("rag", "random_length_matched", primary_n)]
    cb_scores = per_q_model[("closed_book", None, 0)]

    strict_zero_pool: list[str] = []
    partial_one_third_pool: list[str] = []
    any_flip_pool: list[str] = []
    n_oracle_correct = 0

    for qid in qid_order:
        o_em = float(oracle_scores[qid]["em"])
        h_em = float(hard_scores[qid]["em"])
        if math.isclose(o_em, 1.0, abs_tol=1e-9):
            n_oracle_correct += 1
            if h_em < 1.0 - 1e-9:
                any_flip_pool.append(qid)
            if math.isclose(h_em, 0.0, abs_tol=1e-9):
                strict_zero_pool.append(qid)
            elif math.isclose(h_em, 1.0 / 3.0, abs_tol=1e-6):
                partial_one_third_pool.append(qid)

    rng = np.random.default_rng(seed)
    target_k = min(sample_size, len(strict_zero_pool) + len(partial_one_third_pool))
    if len(strict_zero_pool) >= target_k:
        chosen_idx = rng.choice(len(strict_zero_pool), size=target_k, replace=False)
        sampled_qids = [strict_zero_pool[int(i)] for i in chosen_idx]
        used_fallback = False
    else:
        sampled_qids = list(strict_zero_pool)
        rem = target_k - len(sampled_qids)
        if rem > 0 and partial_one_third_pool:
            chosen_idx = rng.choice(len(partial_one_third_pool), size=rem, replace=False)
            sampled_qids.extend(partial_one_third_pool[int(i)] for i in chosen_idx)
        used_fallback = True

    csv_rows: list[dict[str, Any]] = []
    review_details: list[dict[str, Any]] = []

    for rank, qid in enumerate(sampled_qids, start=1):
        q_meta = questions_by_qid[qid]
        golds = list(gold_by_qid[qid])
        f_seed0 = frozen_seed_rows[(qid, 0)]

        gold_pos_0based = int(f_seed0["gold_positions"][str(primary_n)])
        gold_slot_1based = gold_pos_0based + 1
        hard_scores_seed0 = [float(x) for x in f_seed0["hard_candidate_scores"][:primary_n]]
        mean_hard_seed0 = float(np.mean(hard_scores_seed0))

        ordered_pids = assemble_rag_passage_ids(f_seed0, "rag", "hard_negative", primary_n)
        gold_pid_tuple = (int(f_seed0["gold_paragraph_id"][0]), int(f_seed0["gold_paragraph_id"][1]))
        hard_pid_to_score = {
            (int(pid[0]), int(pid[1])): float(sc)
            for pid, sc in zip(
                f_seed0["hard_paragraph_ids"][:primary_n],
                hard_scores_seed0,
            )
        }
        ordered_passages_seed0: list[dict[str, Any]] = []
        for slot_i, pid_t in enumerate(ordered_pids, start=1):
            is_gold = pid_t == gold_pid_tuple
            p_score = float(f_seed0.get("gold_score", 1.0)) if is_gold else hard_pid_to_score[pid_t]
            ordered_passages_seed0.append(
                {
                    "slot": slot_i,
                    "role": "gold" if is_gold else "hard_negative",
                    "paragraph_id": [pid_t[0], pid_t[1]],
                    "score": round(p_score, 6),
                    "text": _resolve_passage_text(pid_t),
                }
            )

        cb_ans = str(cb_map[qid]["extracted_answer"])
        or_ans = str(or_map[qid]["extracted_answer"])
        h_ans = [str(hard_maps[s][qid]["extracted_answer"]) for s in (0, 1, 2)]
        r_ans = [str(rand_maps[s][qid]["extracted_answer"]) for s in (0, 1, 2)]

        cb_em_val = int(round(float(cb_scores[qid]["em"])))
        or_em_val = int(round(float(oracle_scores[qid]["em"])))
        h_mean_em = float(hard_scores[qid]["em"])
        h_mean_f1 = float(hard_scores[qid]["f1"])
        r_mean_em = float(rand_scores[qid]["em"])
        r_mean_f1 = float(rand_scores[qid]["f1"])

        row_dict = {
            "sample_rank": rank,
            "qid": qid,
            "article_index": int(q_meta["article_index"]),
            "article_title": str(q_meta["article_title"]),
            "question": str(q_meta["question_text"]),
            "gold_answers_json": json.dumps(golds, ensure_ascii=False),
            "closed_book_answer": cb_ans,
            "closed_book_em": cb_em_val,
            "oracle_answer": or_ans,
            "oracle_em": or_em_val,
            "hard_n8_seed0_answer": h_ans[0],
            "hard_n8_seed1_answer": h_ans[1],
            "hard_n8_seed2_answer": h_ans[2],
            "hard_n8_mean_em": _fmt_num(h_mean_em, 4),
            "hard_n8_mean_f1": _fmt_num(h_mean_f1, 4),
            "random_n8_seed0_answer": r_ans[0],
            "random_n8_seed1_answer": r_ans[1],
            "random_n8_seed2_answer": r_ans[2],
            "random_n8_mean_em": _fmt_num(r_mean_em, 4),
            "gold_pos_Slot_seed0": gold_slot_1based,
            "mean_hard_score_seed0": _fmt_num(mean_hard_seed0, 6),
            "ordered_passages_seed0_json": json.dumps(ordered_passages_seed0, ensure_ascii=False),
        }
        csv_rows.append(row_dict)

        luring_p, lure_reason = _identify_luring_passage(ordered_passages_seed0, h_ans)
        gold_p = next(p for p in ordered_passages_seed0 if p["role"] == "gold")
        review_details.append(
            {
                **row_dict,
                "golds": golds,
                "cb_valid": bool(cb_map[qid]["valid"]),
                "or_valid": bool(or_map[qid]["valid"]),
                "h_valid": [bool(hard_maps[s][qid]["valid"]) for s in (0, 1, 2)],
                "r_valid": [bool(rand_maps[s][qid]["valid"]) for s in (0, 1, 2)],
                "h_f1_seeds": [
                    float(hard_scores[qid]["seed_scores"][s]["f1"]) for s in (0, 1, 2)
                ],
                "r_em_seeds": [
                    int(round(float(rand_scores[qid]["seed_scores"][s]["em"]))) for s in (0, 1, 2)
                ],
                "r_mean_f1": r_mean_f1,
                "gold_passage": gold_p,
                "luring_passage": luring_p,
                "lure_reason": lure_reason,
            }
        )

    # Render flipped_items_review.md
    md_lines: list[str] = []
    add = md_lines.append
    add("# Qualitative Failure Review: 20 Sampled Oracle-to-Hard (n=8) Flipped Questions")
    add("")
    add(
        f"- **Primary Model:** `{primary_model}` | **Split:** `main` (`N={len(qid_order)}` questions) | **Dose:** `n={primary_n}`"
    )
    add(f"- **Oracle Correct Questions (`oracle_em == 1`):** `{n_oracle_correct}/{len(qid_order)}` (`{100.0*n_oracle_correct/len(qid_order):.2f}%`)")
    add(
        f"- **Strict 3-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em == 0.0`):** "
        f"`{len(strict_zero_pool)}` questions (`{100.0*len(strict_zero_pool)/len(qid_order):.2f}%` of all questions, "
        f"`{100.0*len(strict_zero_pool)/max(1, n_oracle_correct):.2f}%` of oracle-correct)"
    )
    add(
        f"- **Any-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em < 1.0`):** "
        f"`{len(any_flip_pool)}` questions (including `{len(partial_one_third_pool)}` with `hard_n8_mean_em == 1/3`)"
    )
    add(
        f"- **Sampling Rule:** Deterministic sample of `{len(sampled_qids)}` questions without replacement "
        f"using `np.random.default_rng({seed})` from the strict `1.0 -> 0.0` pool "
        f"(`used_fallback={used_fallback}`)."
    )
    add("")
    add("## Summary Table of 20 Sampled Flipped Items")
    add("")
    add(
        "| Rank | QID | Article |CB EM | Oracle Answer | Hard n=8 (Seed 0 / Seed 1 / Seed 2) | Hard Mean F1 | Rand Mean EM | Seed0 Gold Slot | Seed0 Mean Hard Cos |"
    )
    add("|---:|---|---|---:|---|---|---:|---:|---:|---:|")
    for item in review_details:
        h_joined = " / ".join(
            f"`{a}`" + ("" if v else " *(>10w)*")
            for a, v in zip(
                (item["hard_n8_seed0_answer"], item["hard_n8_seed1_answer"], item["hard_n8_seed2_answer"]),
                item["h_valid"],
            )
        )
        add(
            f"| {item['sample_rank']} | `{item['qid']}` | {item['article_title']} | "
            f"{item['closed_book_em']} | `{item['oracle_answer']}` | {h_joined} | "
            f"{float(item['hard_n8_mean_f1'])*100:.1f}% | {float(item['random_n8_mean_em'])*100:.1f}% | "
            f"`[Document {item['gold_pos_Slot_seed0']}]` | {float(item['mean_hard_score_seed0']):.4f} |"
        )
    add("")
    add("---")
    add("")
    add("## Detailed Item-by-Item Inspection (Ranks 1–20)")
    add("")

    for item in review_details:
        gp = item["gold_passage"]
        lp = item["luring_passage"]
        unique_golds = list(dict.fromkeys(item["golds"]))
        add(f"### Rank {item['sample_rank']}: `{item['qid']}` — *{item['article_title']}* (Article {item['article_index']})")
        add("")
        add(f"- **Question:** {item['question']}")
        add(f"- **Gold Answers:** {', '.join(f'`{g}`' for g in unique_golds)}")
        add(
            f"- **Seed 0 Context Layout:** Gold at `[Document {item['gold_pos_Slot_seed0']}]` "
            f"(gold cosine={gp['score']:.4f}, mean hard-negative cosine={float(item['mean_hard_score_seed0']):.4f})"
        )
        add(f"- **Failure Mechanism Note:** {item['lure_reason']}")
        add("")
        add("| Condition | Prediction (`extracted_answer`) | Strict Valid (`<=10w`) | EM | Token F1 |")
        add("|---|---|:---:|---:|---:|")
        add(
            f"| `closed_book` | `{item['closed_book_answer']}` | {'YES' if item['cb_valid'] else 'NO'} "
            f"| {item['closed_book_em']} | — |"
        )
        add(
            f"| `oracle (n=0)` | `{item['oracle_answer']}` | {'YES' if item['or_valid'] else 'NO'} "
            f"| {item['oracle_em']} | 1.00 |"
        )
        for s_idx, ans_key in enumerate(
            ("hard_n8_seed0_answer", "hard_n8_seed1_answer", "hard_n8_seed2_answer")
        ):
            add(
                f"| `hard_negative n=8 (seed {s_idx})` | `{item[ans_key]}` | "
                f"{'YES' if item['h_valid'][s_idx] else 'NO'} | 0 | {item['h_f1_seeds'][s_idx]:.2f} |"
            )
        for s_idx, ans_key in enumerate(
            ("random_n8_seed0_answer", "random_n8_seed1_answer", "random_n8_seed2_answer")
        ):
            add(
                f"| `random_length_matched n=8 (seed {s_idx})` | `{item[ans_key]}` | "
                f"{'YES' if item['r_valid'][s_idx] else 'NO'} | {item['r_em_seeds'][s_idx]} | — |"
            )
        add("")
        add(
            f"**Gold Passage (`[Document {gp['slot']}]`, paragraph `{gp['paragraph_id']}`, cosine={gp['score']:.4f}):**"
        )
        add(f"> {gp['text']}")
        add("")
        add(
            f"**Key Hard-Negative Distractor (`[Document {lp['slot']}]`, paragraph `{lp['paragraph_id']}`, cosine={lp['score']:.4f}):**"
        )
        add(f"> {lp['text']}")
        add("")

    flip_stats = {
        "n_oracle_correct": n_oracle_correct,
        "n_strict_zero_flips": len(strict_zero_pool),
        "n_partial_one_third_flips": len(partial_one_third_pool),
        "n_any_flips": len(any_flip_pool),
        "n_sampled": len(sampled_qids),
        "used_fallback": used_fallback,
        "sampled_qids": sampled_qids,
    }
    return csv_rows, "\n".join(md_lines) + "\n", flip_stats


# ---------------------------------------------------------------------------
# 4. Comprehensive Markdown Analysis Report (`analysis_report.md`)
# ---------------------------------------------------------------------------


def render_analysis_report(
    *,
    models: Sequence[str],
    primary_model: str,
    primary_n: int,
    n_questions: int,
    n_resamples: int,
    boot_seed: int,
    hashes: Mapping[str, str],
    dose_rows: Sequence[Mapping[str, Any]],
    h1_details: Mapping[str, Any],
    exploratory_meta: Mapping[str, Any],
    mechanism_meta: Mapping[str, Any],
    flip_stats: Mapping[str, Any],
) -> str:
    """Render `results/analysis/analysis_report.md` from computed tables."""
    lines: list[str] = []
    add = lines.append

    em_h1 = h1_details["em"]
    f1_h1 = h1_details["f1"]
    em_boot = em_h1["bootstrap"]
    f1_boot = f1_h1["bootstrap"]

    add("# DSAI4207 RAG Irrelevant-Context Study — Final Statistical Analysis Report (P9)")
    add("")
    add(
        f"- **Split:** `main` (`N={n_questions}` stratified SQuAD 2.0 questions, `3` independent distractor seeds `{[0, 1, 2]}`, `78` units = `39,000` generations)"
    )
    add(
        f"- **Models:** `{', '.join(models)}` (4-bit MLX quantization, greedy decoding, `max_new_tokens=32`)"
    )
    add(
        f"- **Bootstrap Specification:** `{n_resamples}` question-level paired resamples, 95% percentile CIs, RNG master seed `{boot_seed}`, Holm-Bonferroni step-down correction (`alpha=0.05`) for exploratory contrasts."
    )
    add(f"- **Provenance Hashes:** `config_hash={hashes['config_hash']}`, `prereg_hash={hashes['prereg_hash']}`, `manifest_hash={hashes['manifest_hash']}`")
    add("")
    add("## 1. Primary Hypothesis H1 Verdict (`Qwen3-8B` at `n=8`)")
    add("")
    add(f"- **H1 Supported (Primary EM):** **`{'YES' if em_h1['h1_eval']['h1_met'] else 'NO'}`**")
    add(f"- **Decision Table Class:** **`{em_h1['decision_class']}`** — {em_h1['verdict_message']}")
    add(
        f"- **Hard-Negative Drop Criterion (`>= 5.00 pts` and 95% CI > 0):** "
        f"`{'PASS' if em_h1['h1_eval']['hard_criterion_met'] else 'FAIL'}` "
        f"(`{em_boot['hard_drop']['estimate_pts']:+.2f} pts`, 95% CI `[{em_boot['hard_drop']['ci_low_pts']:+.2f}, {em_boot['hard_drop']['ci_high_pts']:+.2f}]`, "
        f"`p = {em_boot['hard_drop']['p_value']:.4f}`)"
    )
    add(
        f"- **Hard-vs-Random Gap Criterion (`>= 3.00 pts` and 95% CI > 0):** "
        f"`{'PASS' if em_h1['h1_eval']['gap_criterion_met'] else 'FAIL'}` "
        f"(`{em_boot['gap']['estimate_pts']:+.2f} pts`, 95% CI `[{em_boot['gap']['ci_low_pts']:+.2f}, {em_boot['gap']['ci_high_pts']:+.2f}]`, "
        f"`p = {em_boot['gap']['p_value']:.4f}`)"
    )
    add("")
    add("| Metric | Role | Oracle % [95% CI] | Hard n=8 % [95% CI] | Random n=8 % [95% CI] | Hard Drop (pts) [95% CI] | Random Drop (pts) [95% CI] | Gap (Random - Hard) [95% CI] | Decision Class |")
    add("|---|---|---:|---:|---:|---:|---:|---:|:---:|")
    for m_label, role_str, info in (
        ("Exact Match", "Primary", em_h1),
        ("Token F1", "Secondary", f1_h1),
    ):
        b = info["bootstrap"]
        o_m, o_lo, o_hi = info["oracle_ci"]
        h_m, h_lo, h_hi = info["hard_ci"]
        r_m, r_lo, r_hi = info["random_ci"]
        add(
            f"| {m_label} | {role_str} | {o_m:.2f} [{o_lo:.2f}, {o_hi:.2f}] | "
            f"{h_m:.2f} [{h_lo:.2f}, {h_hi:.2f}] | {r_m:.2f} [{r_lo:.2f}, {r_hi:.2f}] | "
            f"{b['hard_drop']['estimate_pts']:+.2f} [{b['hard_drop']['ci_low_pts']:+.2f}, {b['hard_drop']['ci_high_pts']:+.2f}] (p={b['hard_drop']['p_value']:.4f}) | "
            f"{b['random_drop']['estimate_pts']:+.2f} [{b['random_drop']['ci_low_pts']:+.2f}, {b['random_drop']['ci_high_pts']:+.2f}] (p={b['random_drop']['p_value']:.4f}) | "
            f"{b['gap']['estimate_pts']:+.2f} [{b['gap']['ci_low_pts']:+.2f}, {b['gap']['ci_high_pts']:+.2f}] (p={b['gap']['p_value']:.4f}) | "
            f"`{info['decision_class']}` |"
        )
    add("")
    add("## 2. Full Dose-Response Summary Across Models and Distractor Doses (`n in {0, 1, 2, 4, 8}`)")
    add("")
    add(
        "| Model | Condition | Distractor Type | n | Seeds | EM % [95% CI] | Token F1 % [95% CI] | Drop vs Oracle EM [95% CI] | Gap (Rand - Hard) EM [95% CI] | Strict Valid % | Struct Valid % | >10w Only (%) | Qwen3 Toks (Mean / Med) | Llama3 Toks (Mean / Med) |"
    )
    add("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in dose_rows:
        em_str = f"{float(r['em_pct']):.2f} [{float(r['em_ci_low_pct']):.2f}, {float(r['em_ci_high_pct']):.2f}]"
        f1_str = f"{float(r['f1_pct']):.2f} [{float(r['f1_ci_low_pct']):.2f}, {float(r['f1_ci_high_pct']):.2f}]"
        if r["condition"] == "rag":
            drop_str = (
                f"{float(r['drop_vs_oracle_em_pts']):+.2f} "
                f"[{float(r['drop_vs_oracle_em_ci_low_pts']):+.2f}, {float(r['drop_vs_oracle_em_ci_high_pts']):+.2f}] "
                f"(p={float(r['drop_vs_oracle_em_p_value']):.4f})"
            )
            gap_str = (
                f"{float(r['gap_em_pts']):+.2f} "
                f"[{float(r['gap_em_ci_low_pts']):+.2f}, {float(r['gap_em_ci_high_pts']):+.2f}] "
                f"(p={float(r['gap_em_p_value']):.4f})"
            )
        else:
            drop_str = "—"
            gap_str = "—"
        over10_str = f"{r['over_10_words_only_count']} ({float(r['over_10_words_only_pct']):.2f}%)"
        q_tok_str = f"{float(r['qwen3_ctx_tokens_mean']):.1f} / {float(r['qwen3_ctx_tokens_median']):.1f}"
        l_tok_str = f"{float(r['llama3_ctx_tokens_mean']):.1f} / {float(r['llama3_ctx_tokens_median']):.1f}"
        add(
            f"| `{r['model']}` | `{r['condition']}` | `{r['distractor_type']}` | {r['n']} | {r['n_seeds']} | "
            f"{em_str} | {f1_str} | {drop_str} | {gap_str} | "
            f"{float(r['strict_valid_pct']):.2f}% | {float(r['struct_valid_pct']):.2f}% | {over10_str} | "
            f"{q_tok_str} | {l_tok_str} |"
        )
    add("")
    add("## 3. Exploratory Contrasts at `n=8` with Holm-Bonferroni Correction")
    add("")
    add(
        "Pre-registered exploratory families at `n=8` (`alpha = 0.05`): "
        "**Core Gap Family (`holm_core_gap_family`, `m=5`)** and **Full Exploratory Family (`holm_full_family`, `m=15`)**."
    )
    add("")
    for metric_key, metric_title in (("em", "Exact Match (Primary Metric)"), ("f1", "Token F1 (Secondary Metric)")):
        exp = exploratory_meta["exp_by_metric"][metric_key]
        h_core = exp["holm_core_gap_family"]["results_by_name"]
        h_full = exp["holm_full_family"]["results_by_name"]
        sf_c = exp["scale_and_family"]["contrasts"]
        strat_m = exp["stratified_by_model"]

        add(f"### 3.{1 if metric_key == 'em' else 2} {metric_title} — `n=8` Exploratory Family (`m=15` Full / `m=5` Core Gap)")
        add("")
        add(
            "| Contrast ID | Direction | Estimate (pts) | Unadjusted 95% CI | Raw p | Core Gap Rank (`m=5`) | Core Gap `p_adj` | Core Gap Sig | Full Rank (`m=15`) | Full `p_adj` | Full Sig | Full Holm Simultaneous CI |"
        )
        add("|---|---|---:|---|---:|---:|---:|:---:|---:|---:|:---:|---|")
        all_names = [
            "scale_gap",
            "scale_hard_drop",
            "scale_random_drop",
            "family_gap",
            "family_hard_drop",
            "family_random_drop",
        ]
        for m in models:
            for cm in ("gap", "hard_drop", "random_drop"):
                all_names.append(f"{m}_stratified_{cm}")

        for c_name in all_names:
            hf = h_full[c_name]
            hc = h_core.get(c_name)
            if c_name in sf_c:
                c_obj = sf_c[c_name]
            else:
                m_match = next(m for m in models if c_name.startswith(f"{m}_stratified_"))
                cm_key = c_name.replace(f"{m_match}_stratified_", "")
                c_obj = strat_m[m_match]["between_strata"][cm_key]

            core_rank = str(hc["rank"]) if hc else "—"
            core_p = f"{hc['p_value_adj']:.4f}" if hc else "—"
            core_sig = ("**YES**" if hc["significant"] else "NO") if hc else "—"
            full_sig = "**YES**" if hf["significant"] else "NO"
            add(
                f"| `{c_name}` | `{c_obj['direction']}` | {c_obj['estimate_pts']:+.2f} | "
                f"[{c_obj['ci_low_pts']:+.2f}, {c_obj['ci_high_pts']:+.2f}] | {c_obj['p_value']:.4f} | "
                f"{core_rank} | {core_p} | {core_sig} | "
                f"{hf['rank']} | {hf['p_value_adj']:.4f} | {full_sig} | "
                f"[{hf['holm_ci_low_pts']:+.2f}, {hf['holm_ci_high_pts']:+.2f}] ({hf['holm_ci_level']*100:.2f}%) |"
            )
        add("")

    add("### 3.3 Scale and Family Contrasts Across All Doses (`n in {1, 2, 4, 8}`, EM)")
    add("")
    add("| Dose `n` | Contrast | Direction | Estimate (pts) | 95% CI | Raw p |")
    add("|---:|---|---|---:|---|---:|")
    for dose in sorted(exploratory_meta["dose_sf_by_metric"]["em"].keys()):
        sf_d = exploratory_meta["dose_sf_by_metric"]["em"][dose]["contrasts"]
        for c_name in (
            "scale_gap",
            "scale_hard_drop",
            "scale_random_drop",
            "family_gap",
            "family_hard_drop",
            "family_random_drop",
        ):
            c = sf_d[c_name]
            add(
                f"| {dose} | `{c_name}` | `{c['direction']}` | {c['estimate_pts']:+.2f} | "
                f"[{c['ci_low_pts']:+.2f}, {c['ci_high_pts']:+.2f}] | {c['p_value']:.4f} |"
            )
    add("")

    add("### 3.4 Closed-Book Correctness Stratification Within-Stratum Breakdown (`n=8`, EM & F1)")
    add("")
    add(
        "| Model | Stratum (Closed-Book EM) | N | Oracle EM % | Hard n=8 EM % | Random n=8 EM % | Hard Drop EM [95% CI] | Random Drop EM [95% CI] | Gap EM [95% CI] | Gap F1 [95% CI] |"
    )
    add("|---|---|---:|---:|---:|---:|---|---|---|---:|")
    strat_em = exploratory_meta["exp_by_metric"]["em"]["stratified_by_model"]
    strat_f1 = exploratory_meta["exp_by_metric"]["f1"]["stratified_by_model"]
    for m in models:
        for s_key, s_label in (
            ("closed_book_correct", "Correct (`EM=1`)"),
            ("closed_book_wrong", "Wrong (`EM=0`)"),
        ):
            se = strat_em[m]["strata"][s_key]
            sf = strat_f1[m]["strata"][s_key]
            add(
                f"| `{m}` | {s_label} | {se['n_questions']} | "
                f"{se['oracle']['estimate_pts']:.2f}% | {se['hard_n']['estimate_pts']:.2f}% | "
                f"{se['random_n']['estimate_pts']:.2f}% | "
                f"{se['hard_drop']['estimate_pts']:+.2f} [{se['hard_drop']['ci_low_pts']:+.2f}, {se['hard_drop']['ci_high_pts']:+.2f}] | "
                f"{se['random_drop']['estimate_pts']:+.2f} [{se['random_drop']['ci_low_pts']:+.2f}, {se['random_drop']['ci_high_pts']:+.2f}] | "
                f"{se['gap']['estimate_pts']:+.2f} [{se['gap']['ci_low_pts']:+.2f}, {se['gap']['ci_high_pts']:+.2f}] | "
                f"{sf['gap']['estimate_pts']:+.2f} [{sf['gap']['ci_low_pts']:+.2f}, {sf['gap']['ci_high_pts']:+.2f}] |"
            )
    add("")

    add("## 4. Descriptive Mechanism Diagnostics (Section 7; Excluded from Holm Family)")
    add("")
    add("### 4.1 Gold-Position Sensitivity at `n=8` (Testing Liu et al. 2024 'Lost in the Middle')")
    add("")
    add(
        "| Model | Distractor Type | Early (Slots 1–3) EM / F1 | Middle (Slots 4–6) EM / F1 | Late (Slots 7–9) EM / F1 | Middle - Edge EM (pts) |"
    )
    add("|---|---|---|---|---|---:|")
    gp_meta = mechanism_meta["gold_position"]
    for m in models:
        for dtype in ("hard_negative", "random_length_matched"):
            bins = {b["subgroup"]: b for b in gp_meta[m][dtype]["bins"]}
            e_b = bins["Early (Slots 1-3)"]
            m_b = bins["Middle (Slots 4-6)"]
            l_b = bins["Late (Slots 7-9)"]
            mid_minus_edge = float(m_b["em_pct"]) - 0.5 * (float(e_b["em_pct"]) + float(l_b["em_pct"]))
            add(
                f"| `{m}` | `{dtype}` | "
                f"{float(e_b['em_pct']):.2f}% / {float(e_b['f1_pct']):.2f}% (n={e_b['n_units']}) | "
                f"{float(m_b['em_pct']):.2f}% / {float(m_b['f1_pct']):.2f}% (n={m_b['n_units']}) | "
                f"{float(l_b['em_pct']):.2f}% / {float(l_b['f1_pct']):.2f}% (n={l_b['n_units']}) | "
                f"{mid_minus_edge:+.2f} |"
            )
    add("")

    add("### 4.2 Retrieval-Hardness Sensitivity at `n=8` (Mean Sampled Hard-Negative Cosine Similarity)")
    add("")
    add(
        "| Model | Similarity Tertile | Questions | Cosine Range (Mean) | Hard Drop EM [95% CI] | Random Drop EM [95% CI] | Gap EM [95% CI] | Gap F1 |"
    )
    add("|---|---|---:|---|---|---|---|---:|")
    for m in models:
        for rec in mechanism_meta["retrieval_hardness"][m]:
            add(
                f"| `{m}` | {rec['subgroup']} | {rec['n_units']} | "
                f"[{rec['score_min']}, {rec['score_max']}] ({rec['score_mean']}) | "
                f"{float(rec['hard_drop_em_pts']):+.2f} [{float(rec['hard_drop_em_ci_low_pts']):+.2f}, {float(rec['hard_drop_em_ci_high_pts']):+.2f}] | "
                f"{float(rec['random_drop_em_pts']):+.2f} [{float(rec['random_drop_em_ci_low_pts']):+.2f}, {float(rec['random_drop_em_ci_high_pts']):+.2f}] | "
                f"{float(rec['gap_em_pts']):+.2f} [{float(rec['gap_em_ci_low_pts']):+.2f}, {float(rec['gap_em_ci_high_pts']):+.2f}] | "
                f"{float(rec['gap_f1_pts']):+.2f} |"
            )
    add("")

    add("### 4.3 Format-Length Sensitivity (`<=10 words` Strict Valid vs. `>10 words` Verbose Spans)")
    add("")
    add(
        "| Model | Condition (`n=8` / Baseline) | Strict Valid % (`<=10w`) | `>10w Only` Rows (%) | All-Rows EM / F1 (%) | Valid-Only (`<=10w`) EM / F1 (%) | Invalid (`>10w`) F1 (%) | Invalid Rows Containing Gold Span |"
    )
    add("|---|---|---:|---:|---|---|---:|---:|")
    fmt_meta = mechanism_meta["format_length"]
    for m in models:
        for lbl in (
            "closed_book",
            "oracle",
            f"hard_negative_n{primary_n}",
            f"random_length_matched_n{primary_n}",
        ):
            fs = fmt_meta[m][lbl]
            add(
                f"| `{m}` | `{lbl}` | {fs['valid_pct']:.2f}% | "
                f"{fs['over10_count']}/{fs['n_rows']} ({fs['over10_pct']:.2f}%) | "
                f"{fs['all_em_pct']:.2f}% / {fs['all_f1_pct']:.2f}% | "
                f"{fs['valid_em_pct']:.2f}% / {fs['valid_f1_pct']:.2f}% | "
                f"{fs['invalid_f1_pct']:.2f}% | "
                f"{fs['inv_contains_gold']}/{fs['n_invalid']} |"
            )
    add("")
    add("#### Paired Drop on Strictly-Valid Question Subset (`valid == True` Across Oracle + All 3 Seeds of Hard & Random `n=8`)")
    add("")
    add("| Model | Strictly-Valid Questions (`N`) | Oracle EM % | Hard n=8 EM % | Random n=8 EM % | Hard Drop EM [95% CI] | Random Drop EM [95% CI] | Gap EM [95% CI] |")
    add("|---|---:|---:|---:|---:|---|---|---|")
    for m in models:
        sub = fmt_meta[m].get("paired_all_valid_subset")
        if sub:
            b = sub["em_boot"]
            add(
                f"| `{m}` | {sub['n_questions']}/500 | {b['oracle_acc']*100:.2f}% | "
                f"{b['hard_acc']*100:.2f}% | {b['random_acc']*100:.2f}% | "
                f"{b['hard_drop']['estimate_pts']:+.2f} [{b['hard_drop']['ci_low_pts']:+.2f}, {b['hard_drop']['ci_high_pts']:+.2f}] | "
                f"{b['random_drop']['estimate_pts']:+.2f} [{b['random_drop']['ci_low_pts']:+.2f}, {b['random_drop']['ci_high_pts']:+.2f}] | "
                f"{b['gap']['estimate_pts']:+.2f} [{b['gap']['ci_low_pts']:+.2f}, {b['gap']['ci_high_pts']:+.2f}] |"
            )
    add("")

    add("## 5. Qualitative Flip Pool Summary (`Qwen3-8B` Oracle -> Hard Negative `n=8`)")
    add("")
    add(f"- **Oracle-Correct Questions (`oracle_em == 1`):** `{flip_stats['n_oracle_correct']}/500` (`{flip_stats['n_oracle_correct']/5.0:.2f}%`)")
    add(f"- **Strict All-3-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em == 0.0`):** `{flip_stats['n_strict_zero_flips']}` questions")
    add(f"- **Any-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em < 1.0`):** `{flip_stats['n_any_flips']}` questions")
    add(f"- **Sampled Review Set (`results/analysis/flipped_items.csv` & `flipped_items_review.md`):** `{flip_stats['n_sampled']}` questions sampled deterministically with `np.random.default_rng({boot_seed})`.")
    add("")
    add("Generated by `scripts/run_analysis.py`. All numbers are read directly from `results/*.jsonl` and `data/frozen/`.")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def run_analysis(
    *,
    repo_root: Path = REPO_ROOT,
    results_dir: Path | None = None,
    output_dir: Path | None = None,
    prereg_path: Path | None = None,
    raw_data_path: Path | None = None,
    n_resamples: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Execute full P9 analysis pipeline and write all CSVs, Markdown reports, and Figures 1-4."""
    p_repo = repo_root.resolve()
    p_results = (results_dir if results_dir is not None else (p_repo / "results")).resolve()
    p_out = (output_dir if output_dir is not None else (p_results / "analysis")).resolve()
    p_prereg = (prereg_path if prereg_path is not None else (p_repo / "configs" / "prereg.yaml")).resolve()
    p_raw = (
        raw_data_path
        if raw_data_path is not None
        else (p_repo / "data" / "raw" / "dev-v2.0.json")
    ).resolve()
    p_frozen = p_repo / "data" / "frozen"

    prereg = load_prereg(p_prereg)
    ext_cfg_path = p_repo / "configs" / "extraction_v1.yaml"
    extraction_cfg = load_extraction_config(ext_cfg_path) if ext_cfg_path.exists() else {}

    boot_resamples = (
        int(n_resamples)
        if n_resamples is not None
        else int(prereg["statistics"]["bootstrap_resamples"])
    )
    boot_seed = int(seed) if seed is not None else int(prereg["rng"]["master_seed"])
    ci_level = float(prereg["thresholds"]["ci_level"])
    primary_model = str(prereg["primary_model"])
    primary_n = int(prereg["primary_comparison"]["n"])
    draw_seeds = [int(s) for s in prereg["rng"]["draw_seeds"]]
    n_levels = [int(n) for n in prereg["design"]["n_levels"]]
    prereg_models = [str(m) for m in prereg["models"]]
    models = [m for m in CANONICAL_MODELS if m in prereg_models] + [
        m for m in prereg_models if m not in CANONICAL_MODELS
    ]

    hashes = compute_study_hashes(repo_root=p_repo, prereg_path=p_prereg, split="main")
    frozen_meta = load_frozen_main_metadata(p_frozen, draw_seeds=draw_seeds)
    qid_order = frozen_meta["qid_order"]
    gold_by_qid = frozen_meta["gold_by_qid"]

    units = build_main_grid_units(prereg)
    rows_by_unit_id = load_and_validate_main_unit_rows(
        p_results,
        units=units,
        gold_by_qid=gold_by_qid,
        expected_hashes=hashes,
        repo_root=p_repo,
    )

    loaded = load_and_score_results(
        p_results,
        split="main",
        gold_path=frozen_meta["main_json_path"],
        repo_root=p_repo,
        allow_stub=False,
        models=models,
    )
    aligned_em = align_conditions_by_qid(loaded, models=models, metric="em")
    aligned_f1 = align_conditions_by_qid(loaded, models=models, metric="f1")
    if aligned_em["n_questions"] != len(qid_order) or aligned_em["dropped_qids"]:
        raise AnalysisError(
            f"Expected all {len(qid_order)} questions aligned across 78 units, "
            f"got {aligned_em['n_questions']} (dropped={aligned_em['dropped_qids']})"
        )

    token_summary = summarize_context_tokens(
        split="main",
        repo_root=p_repo,
        inputs_dir=p_frozen,
        seeds=draw_seeds,
        n_levels=n_levels,
    )

    # 1(a) Dose-response summary
    dose_rows, paired_cache = compute_dose_response_table(
        models=models,
        n_levels=n_levels,
        draw_seeds=draw_seeds,
        aligned_em=aligned_em,
        aligned_f1=aligned_f1,
        rows_by_unit_id=rows_by_unit_id,
        token_summary=token_summary,
        extraction_cfg=extraction_cfg,
        n_resamples=boot_resamples,
        ci_level=ci_level,
        boot_seed=boot_seed,
    )
    dose_csv_path = p_out / "dose_response_summary.csv"
    _write_csv(dose_csv_path, list(dose_rows[0].keys()), dose_rows)

    # 1(b) H1 primary verdict
    h1_rows, h1_details = compute_h1_verdict_table(
        primary_model=primary_model,
        primary_n=primary_n,
        aligned_em=aligned_em,
        aligned_f1=aligned_f1,
        paired_cache=paired_cache,
        prereg_path=p_prereg,
        n_resamples=boot_resamples,
        ci_level=ci_level,
        boot_seed=boot_seed,
    )
    h1_csv_path = p_out / "h1_primary_verdict.csv"
    _write_csv(h1_csv_path, list(h1_rows[0].keys()), h1_rows)

    # 1(c) Exploratory contrasts with Holm correction
    exp_rows, exploratory_meta = compute_exploratory_table(
        models=models,
        n_levels=n_levels,
        primary_n=primary_n,
        aligned_em=aligned_em,
        aligned_f1=aligned_f1,
        prereg_path=p_prereg,
        n_resamples=boot_resamples,
        ci_level=ci_level,
        boot_seed=boot_seed,
        alpha=0.05,
    )
    exp_csv_path = p_out / "exploratory_contrasts_holm.csv"
    _write_csv(exp_csv_path, list(exp_rows[0].keys()), exp_rows)

    # 1(d) Mechanism diagnostics
    mech_rows, mechanism_meta = compute_mechanism_diagnostics(
        models=models,
        primary_n=primary_n,
        draw_seeds=draw_seeds,
        qid_order=qid_order,
        gold_by_qid=gold_by_qid,
        frozen_seed_rows=frozen_meta["seed_rows"],
        loaded_results=loaded,
        rows_by_unit_id=rows_by_unit_id,
        extraction_cfg=extraction_cfg,
        n_resamples=boot_resamples,
        ci_level=ci_level,
        boot_seed=boot_seed,
    )
    mech_csv_path = p_out / "mechanism_diagnostics.csv"
    _write_csv(mech_csv_path, list(mech_rows[0].keys()), mech_rows)

    # 2. Publication Figures 1, 1b, 2, 3, 4
    fig1_paths = plot_figure1_dose_response(
        models=models, dose_rows=dose_rows, out_dir=p_out, metric="em"
    )
    fig1b_paths = plot_figure1_dose_response(
        models=models, dose_rows=dose_rows, out_dir=p_out, metric="f1"
    )
    fig2_paths = plot_figure2_primary_h1(h1_details=h1_details, out_dir=p_out)
    fig3_paths = plot_figure3_scale_and_family(
        exp_by_metric=exploratory_meta["exp_by_metric"], out_dir=p_out
    )
    fig4_paths = plot_figure4_closed_book_stratification(
        models=models, exp_by_metric=exploratory_meta["exp_by_metric"], out_dir=p_out
    )

    # 3. Flipped items CSV & Markdown review
    flipped_rows, flipped_md, flip_stats = extract_flipped_items(
        primary_model=primary_model,
        primary_n=primary_n,
        qid_order=qid_order,
        questions_by_qid=frozen_meta["questions_by_qid"],
        gold_by_qid=gold_by_qid,
        frozen_seed_rows=frozen_meta["seed_rows"],
        rows_by_unit_id=rows_by_unit_id,
        loaded_results=loaded,
        raw_data_path=p_raw,
        sample_size=20,
        seed=boot_seed,
    )
    flipped_csv_path = p_out / "flipped_items.csv"
    _write_csv(flipped_csv_path, FLIPPED_CSV_COLUMNS, flipped_rows)
    flipped_md_path = p_out / "flipped_items_review.md"
    flipped_md_path.write_text(flipped_md, encoding="utf-8")

    # 4. Analysis report Markdown
    report_md = render_analysis_report(
        models=models,
        primary_model=primary_model,
        primary_n=primary_n,
        n_questions=len(qid_order),
        n_resamples=boot_resamples,
        boot_seed=boot_seed,
        hashes=hashes,
        dose_rows=dose_rows,
        h1_details=h1_details,
        exploratory_meta=exploratory_meta,
        mechanism_meta=mechanism_meta,
        flip_stats=flip_stats,
    )
    report_md_path = p_out / "analysis_report.md"
    report_md_path.write_text(report_md, encoding="utf-8")

    return {
        "output_dir": p_out,
        "dose_csv": dose_csv_path,
        "h1_csv": h1_csv_path,
        "exploratory_csv": exp_csv_path,
        "mechanism_csv": mech_csv_path,
        "flipped_csv": flipped_csv_path,
        "flipped_md": flipped_md_path,
        "report_md": report_md_path,
        "figures": {
            "fig1": fig1_paths,
            "fig1b": fig1b_paths,
            "fig2": fig2_paths,
            "fig3": fig3_paths,
            "fig4": fig4_paths,
        },
        "h1_details": h1_details,
        "flip_stats": flip_stats,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run P9 statistical analysis, generate Figures 1-4, and extract flipped_items.csv."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--results-dir", type=Path, default=None, help="Default: <repo>/results")
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Default: <repo>/results/analysis"
    )
    parser.add_argument(
        "--prereg", type=Path, default=None, help="Default: <repo>/configs/prereg.yaml"
    )
    parser.add_argument(
        "--raw-data", type=Path, default=None, help="Default: <repo>/data/raw/dev-v2.0.json"
    )
    parser.add_argument(
        "--n-resamples", type=int, default=None, help="Default: from configs/prereg.yaml (10000)"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Default: from configs/prereg.yaml (4207)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    try:
        out = run_analysis(
            repo_root=args.repo_root,
            results_dir=args.results_dir,
            output_dir=args.output_dir,
            prereg_path=args.prereg,
            raw_data_path=args.raw_data,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
    except Exception as exc:
        print(f"[ANALYSIS ERROR] {exc}", file=sys.stderr)
        return 2

    em_b = out["h1_details"]["em"]["bootstrap"]
    fs = out["flip_stats"]
    print(
        f"[P9 ANALYSIS OK] H1={out['h1_details']['em']['h1_eval']['h1_met']} "
        f"class={out['h1_details']['em']['decision_class']} | "
        f"Qwen3-8B n=8 hard_drop={em_b['hard_drop']['estimate_pts']:+.2f}pts "
        f"gap={em_b['gap']['estimate_pts']:+.2f}pts | "
        f"strict_flips={fs['n_strict_zero_flips']} (sampled={fs['n_sampled']})"
    )
    print(f"[OUTPUT DIR] {out['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
