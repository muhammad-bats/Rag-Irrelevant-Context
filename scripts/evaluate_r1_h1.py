#!/usr/bin/env python3
"""Gate G4 evaluator for Rank R1 primary comparison & pre-registered H1 (P8).

Reads the 7 official R1 JSONL result files for Qwen3-8B (oracle + n=8 hard_negative
seeds {0,1,2} + n=8 random_length_matched seeds {0,1,2}) and `data/frozen/main.json`,
validates hashes and completeness, computes SQuAD-normalized EM (primary) and token F1
(secondary) via `src/metrics.py`, runs the paired bootstrap and H1 decision table via
`src/stats.py` (extending with residual class (v) when hard drop is in [2.0, 5.0) pts
with 95% CI excluding 0 and no class (i)-(iv) matches), and writes an append-only
`results/r1_h1_verdict.md` report for human review at Gate G4.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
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
import numpy as np  # noqa: E402

from scripts.evaluate_pilot import summarize_invalid_rows  # noqa: E402
from src.harness import (  # noqa: E402
    RunUnit,
    compute_study_hashes,
    load_extraction_config,
    load_result_rows,
    sha256_file,
)
from src.metrics import exact_match, token_f1  # noqa: E402
from src.stats import (  # noqa: E402
    evaluate_h1,
    load_prereg,
    paired_bootstrap,
    per_question_accuracy,
)

HASH_KEYS: tuple[str, ...] = ("config_hash", "prereg_hash", "manifest_hash")
DEFAULT_MAIN_FILE = Path("data") / "frozen" / "main.json"
DEFAULT_OUTPUT = Path("results") / "r1_h1_verdict.md"

DECISION_CLASS_MESSAGES: dict[str, str] = {
    "(i)": "H1 supported; hard-negative drop >= 5 pts and gap >= 3 pts with both 95% CIs excluding 0.",
    "(ii)": "H1 not supported; volume/length effect (both hard-negative and random drops >= 5 pts and gap 95% CI includes 0).",
    "(iii)": "H1 not supported; robust or null hard-negative effect (hard drop < 2 pts or 95% CI includes 0).",
    "(iv)": "H1 not supported; random-passage boost (random-drop 95% CI entirely below 0).",
    "(v)": "H1 not supported; effect detectable but below practical threshold",
}


class R1EvaluationError(ValueError):
    """Raised when R1 result files or frozen inputs are missing, incomplete, or untrustworthy."""


def build_r1_units(prereg: Mapping[str, Any]) -> list[tuple[str, RunUnit]]:
    """Build the 7 canonical R1 `(label, RunUnit)` entries dynamically from `configs/prereg.yaml`."""
    primary_model = str(prereg["primary_model"])
    primary_cmp = prereg["primary_comparison"]
    primary_n = int(primary_cmp["n"])
    baseline_cond = str(primary_cmp["baseline_condition"])
    hard_type, random_type = list(primary_cmp["distractor_types"])[:2]
    draw_seeds = [int(s) for s in prereg["rng"]["draw_seeds"]]

    units: list[tuple[str, RunUnit]] = [
        (
            "oracle",
            RunUnit(
                model=primary_model,
                condition=baseline_cond,
                distractor_type=None,
                n=0,
                seed=None,
                split="main",
            ),
        )
    ]
    for dtype, prefix in ((hard_type, "hard"), (random_type, "random")):
        for seed in draw_seeds:
            units.append(
                (
                    f"{prefix}_seed{seed}",
                    RunUnit(
                        model=primary_model,
                        condition="rag",
                        distractor_type=dtype,
                        n=primary_n,
                        seed=seed,
                        split="main",
                    ),
                )
            )
    return units


def load_main_gold(main_file: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Return `(canonical_qid_order, qid -> gold_answers)` from `data/frozen/main.json`."""
    if not main_file.exists():
        raise R1EvaluationError(f"Missing frozen main questions file: {main_file}")
    payload = json.loads(main_file.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise R1EvaluationError(f"Expected non-empty question list in {main_file}")

    order: list[str] = []
    gold: dict[str, list[str]] = {}
    for item in payload:
        qid = str(item["question_id"])
        answers = [str(a) for a in item["gold_answers"]]
        if not answers:
            raise R1EvaluationError(f"Main question {qid} has no gold_answers.")
        if qid in gold:
            raise R1EvaluationError(f"Duplicate question_id {qid} in {main_file}")
        order.append(qid)
        gold[qid] = answers
    return order, gold


def _read_expected_manifest_sha256(repo_root: Path) -> str | None:
    sha_file = repo_root / "data" / "frozen" / "manifest.sha256"
    if not sha_file.exists():
        return None
    tokens = sha_file.read_text(encoding="utf-8").strip().split()
    return tokens[0].lower() if tokens else None


def load_r1_unit_rows(
    path: Path,
    *,
    unit: RunUnit,
    gold: Mapping[str, Sequence[str]],
    expected_hashes: Mapping[str, str],
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Load and strictly validate one R1 main result JSONL file."""
    if not path.exists():
        raise R1EvaluationError(f"Missing R1 result file: {path}")
    try:
        rows = load_result_rows(path, allow_stub=False, repo_root=repo_root)
    except ValueError as exc:
        raise R1EvaluationError(str(exc)) from exc
    if not rows:
        raise R1EvaluationError(f"R1 result file is empty: {path}")

    seen: set[str] = set()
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
        if not qid:
            raise R1EvaluationError(f"{where}: missing 'qid'")
        if qid in seen:
            raise R1EvaluationError(f"{where}: duplicate qid {qid}")
        seen.add(qid)
        if qid not in gold:
            raise R1EvaluationError(f"{where}: qid {qid} not present in frozen main.json")

        for field, expected in expected_fields.items():
            if row.get(field) != expected:
                raise R1EvaluationError(
                    f"{where}: {field}={row.get(field)!r} does not match unit ({expected!r})"
                )
        for key in HASH_KEYS:
            if row.get(key) != expected_hashes[key]:
                raise R1EvaluationError(
                    f"{where}: {key}={row.get(key)!r} != expected {expected_hashes[key]!r}"
                )
        if not isinstance(row.get("valid"), bool):
            raise R1EvaluationError(f"{where}: 'valid' must be a boolean")
        for num_key in ("seconds", "tokens_per_second"):
            if not isinstance(row.get(num_key), (int, float)):
                raise R1EvaluationError(f"{where}: '{num_key}' must be numeric")
        if not isinstance(row.get("extracted_answer"), str):
            raise R1EvaluationError(f"{where}: 'extracted_answer' must be a string")

    missing_qids = [q for q in gold if q not in seen]
    if missing_qids:
        raise R1EvaluationError(
            f"{path.name}: missing {len(missing_qids)} frozen main questions (first: {missing_qids[0]!r})"
        )
    return rows


def classify_r1_outcome(h1_result: Mapping[str, Any]) -> tuple[str, str]:
    """Resolve Gate G4 decision class `(i)-(v)` and verdict message.

    Delegates classes `(i)-(iv)` to `src.stats.evaluate_h1` and applies residual class `(v)`:
    when `evaluate_h1` returns `"unclassified"` and `hard_drop` is in `[2.0, 5.0)` pts with
    its 95% CI excluding 0, returns `"(v)"` and `"H1 not supported; effect detectable but below
    practical threshold"`.
    """
    decision_class = str(h1_result["decision_class"])
    boot = h1_result["bootstrap"]
    hard_drop_pts = float(boot["hard_drop"]["estimate_pts"])
    hard_ci_low_pts = float(boot["hard_drop"]["ci_low_pts"])
    thresholds = h1_result["thresholds"]
    hard_drop_min_pts = float(thresholds["hard_drop_min_pts"])
    robust_drop_max_pts = float(thresholds["robust_drop_max_pts"])

    if (
        decision_class == "unclassified"
        and (robust_drop_max_pts <= hard_drop_pts < hard_drop_min_pts)
        and (hard_ci_low_pts > 0.0)
    ):
        decision_class = "(v)"

    if decision_class in DECISION_CLASS_MESSAGES:
        return decision_class, DECISION_CLASS_MESSAGES[decision_class]

    if hard_drop_pts >= hard_drop_min_pts and hard_ci_low_pts > 0.0:
        return (
            "unclassified",
            "H1 not supported; hard drop >= 5 pts with CI > 0 without meeting gap criterion or classes (ii)-(iv).",
        )
    return "unclassified", "H1 not supported; outcome did not match classes (i)-(v)."


def _score_unit_rows(
    rows: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Sequence[str]],
) -> tuple[dict[str, float], dict[str, float]]:
    em_by_qid: dict[str, float] = {}
    f1_by_qid: dict[str, float] = {}
    for r in rows:
        qid = str(r["qid"])
        pred = str(r["extracted_answer"])
        golds = gold[qid]
        em_by_qid[qid] = exact_match(pred, golds)
        f1_by_qid[qid] = token_f1(pred, golds)
    return em_by_qid, f1_by_qid


def _unit_summary(
    label: str,
    unit: RunUnit,
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    em_by_qid: Mapping[str, float],
    f1_by_qid: Mapping[str, float],
    extraction_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    n_rows = len(rows)
    n_valid = sum(1 for r in rows if r["valid"] is True)
    inv = summarize_invalid_rows(rows, extraction_cfg)
    n_struct_valid = (
        n_rows - inv["empty"] - inv["prefix_only"] - inv["both_length_and_prefix"] - inv["other"]
    )
    secs = [float(r["seconds"]) for r in rows]
    tps = [float(r["tokens_per_second"]) for r in rows]
    return {
        "label": label,
        "unit_id": unit.unit_id,
        "path": path,
        "sha256": sha256_file(path),
        "n_rows": n_rows,
        "n_valid": n_valid,
        "n_invalid": n_rows - n_valid,
        "valid_pct": 100.0 * n_valid / n_rows,
        "n_struct_valid": n_struct_valid,
        "struct_valid_pct": 100.0 * n_struct_valid / n_rows,
        "invalid_breakdown": inv,
        "em_pct": 100.0 * sum(em_by_qid.values()) / n_rows,
        "f1_pct": 100.0 * sum(f1_by_qid.values()) / n_rows,
        "mean_seconds_per_gen": statistics.mean(secs),
        "median_tokens_per_second": statistics.median(tps),
    }


def evaluate_r1_h1(
    results_dir: Path,
    main_file: Path,
    *,
    repo_root: Path = REPO_ROOT,
    prereg_path: Path | None = None,
    expected_hashes: Mapping[str, str] | None = None,
    n_resamples: int | None = None,
) -> dict[str, Any]:
    """Load the 7 R1 main units, score EM & F1, evaluate H1, and return structured results."""
    p_prereg = (prereg_path or (repo_root / "configs" / "prereg.yaml")).resolve()
    prereg = load_prereg(p_prereg)
    ext_cfg_path = repo_root / "configs" / "extraction_v1.yaml"
    extraction_cfg = load_extraction_config(ext_cfg_path) if ext_cfg_path.exists() else {}

    hashes = (
        dict(expected_hashes)
        if expected_hashes is not None
        else compute_study_hashes(repo_root=repo_root, prereg_path=p_prereg, split="main")
    )
    frozen_sha256_expected = _read_expected_manifest_sha256(repo_root)
    if (
        expected_hashes is None
        and frozen_sha256_expected is not None
        and hashes["manifest_hash"] != frozen_sha256_expected
    ):
        raise R1EvaluationError(
            f"Computed manifest_hash {hashes['manifest_hash']} does not match "
            f"data/frozen/manifest.sha256 ({frozen_sha256_expected})."
        )

    qid_order, gold = load_main_gold(main_file)
    r1_specs = build_r1_units(prereg)
    draw_seeds = [int(s) for s in prereg["rng"]["draw_seeds"]]
    hard_type, random_type = list(prereg["primary_comparison"]["distractor_types"])[:2]

    unit_rows_map: dict[str, list[dict[str, Any]]] = {}
    unit_summaries: list[dict[str, Any]] = []
    em_scores: dict[str, dict[str, float]] = {}
    f1_scores: dict[str, dict[str, float]] = {}

    for label, unit in r1_specs:
        unit_path = unit.output_path(results_dir)
        rows = load_r1_unit_rows(
            unit_path,
            unit=unit,
            gold=gold,
            expected_hashes=hashes,
            repo_root=repo_root,
        )
        em_by_qid, f1_by_qid = _score_unit_rows(rows, gold)
        unit_rows_map[label] = rows
        em_scores[label] = em_by_qid
        f1_scores[label] = f1_by_qid
        unit_summaries.append(
            _unit_summary(label, unit, unit_path, rows, em_by_qid, f1_by_qid, extraction_cfg)
        )

    oracle_em = np.asarray([em_scores["oracle"][q] for q in qid_order], dtype=np.float64)
    hard_em_2d = np.asarray(
        [[em_scores[f"hard_seed{s}"][q] for s in draw_seeds] for q in qid_order],
        dtype=np.float64,
    )
    random_em_2d = np.asarray(
        [[em_scores[f"random_seed{s}"][q] for s in draw_seeds] for q in qid_order],
        dtype=np.float64,
    )

    hard_em_vec = per_question_accuracy(hard_em_2d, expected_seeds=len(draw_seeds))
    random_em_vec = per_question_accuracy(random_em_2d, expected_seeds=len(draw_seeds))

    boot_resamples = (
        int(n_resamples)
        if n_resamples is not None
        else int(prereg["statistics"]["bootstrap_resamples"])
    )
    ci_level = float(prereg["thresholds"]["ci_level"])
    boot_seed = int(prereg["rng"]["master_seed"])

    h1_res = evaluate_h1(
        oracle_em,
        hard_em_vec,
        random_em_vec,
        prereg_path=p_prereg,
        seed=boot_seed,
        n_resamples=boot_resamples,
    )
    decision_class, verdict_message = classify_r1_outcome(h1_res)

    oracle_f1 = np.asarray([f1_scores["oracle"][q] for q in qid_order], dtype=np.float64)
    hard_f1_2d = np.asarray(
        [[f1_scores[f"hard_seed{s}"][q] for s in draw_seeds] for q in qid_order],
        dtype=np.float64,
    )
    random_f1_2d = np.asarray(
        [[f1_scores[f"random_seed{s}"][q] for s in draw_seeds] for q in qid_order],
        dtype=np.float64,
    )
    f1_boot = paired_bootstrap(
        oracle_f1,
        per_question_accuracy(hard_f1_2d, expected_seeds=len(draw_seeds)),
        per_question_accuracy(random_f1_2d, expected_seeds=len(draw_seeds)),
        n_resamples=boot_resamples,
        ci_level=ci_level,
        seed=boot_seed,
    )

    all_rows = [r for rows in unit_rows_map.values() for r in rows]
    pooled_valid = sum(1 for r in all_rows if r["valid"] is True)
    pooled_valid_pct = 100.0 * pooled_valid / len(all_rows)
    pooled_inv = summarize_invalid_rows(all_rows, extraction_cfg)
    pooled_struct_valid = (
        len(all_rows)
        - pooled_inv["empty"]
        - pooled_inv["prefix_only"]
        - pooled_inv["both_length_and_prefix"]
        - pooled_inv["other"]
    )
    pooled_struct_valid_pct = 100.0 * pooled_struct_valid / len(all_rows)

    return {
        "primary_model": str(prereg["primary_model"]),
        "primary_n": int(prereg["primary_comparison"]["n"]),
        "hard_type": hard_type,
        "random_type": random_type,
        "draw_seeds": draw_seeds,
        "n_questions": len(qid_order),
        "n_resamples": boot_resamples,
        "ci_level": ci_level,
        "boot_seed": boot_seed,
        "h1": h1_res,
        "h1_met": bool(h1_res["h1_met"]),
        "decision_class": decision_class,
        "verdict_message": verdict_message,
        "em_bootstrap": h1_res["bootstrap"],
        "f1_bootstrap": f1_boot,
        "unit_summaries": unit_summaries,
        "pooled_valid": {
            "n_valid": pooled_valid,
            "n_rows": len(all_rows),
            "valid_pct": pooled_valid_pct,
            "n_struct_valid": pooled_struct_valid,
            "struct_valid_pct": pooled_struct_valid_pct,
            "invalid_breakdown": pooled_inv,
        },
        "hashes": hashes,
        "main_file": main_file,
        "main_sha256": sha256_file(main_file),
    }


def _fmt_ci(contrast: Mapping[str, Any]) -> str:
    return (
        f"{contrast['estimate_pts']:+.2f} "
        f"[{contrast['ci_low_pts']:+.2f}, {contrast['ci_high_pts']:+.2f}]"
    )


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def render_r1_verdict_report(ev: Mapping[str, Any], *, repo_root: Path = REPO_ROOT) -> str:
    """Render the Gate G4 `results/r1_h1_verdict.md` markdown report."""
    h1 = ev["h1"]
    em_boot = ev["em_bootstrap"]
    f1_boot = ev["f1_bootstrap"]
    thresholds = h1["thresholds"]
    pv = ev["pooled_valid"]
    hashes = ev["hashes"]

    lines: list[str] = []
    add = lines.append

    add("# Rank R1 Primary Comparison & Gate G4 H1 Verdict")
    add("")
    add(
        f"Model: **{ev['primary_model']}** | Split: `main` (N={ev['n_questions']} questions, "
        f"seeds={ev['draw_seeds']}) | Primary n={ev['primary_n']}."
    )
    add("")
    add("> [!IMPORTANT]")
    add(
        "> **Gate G4 Stop:** R1 (primary comparison) is complete and evaluated below. "
        "STOP for human review before running Ranks R2–R5."
    )
    add("")
    add("## 1. Executive H1 Verdict")
    add("")
    add(f"- **H1 Met:** `{'YES' if ev['h1_met'] else 'NO'}`")
    add(f"- **Decision Class:** `{ev['decision_class']}`")
    add(f"- **Verdict:** {ev['verdict_message']}")
    add(
        f"- **Hard-drop criterion** (`>= {thresholds['hard_drop_min_pts']:.1f} pts` and 95% CI > 0): "
        f"`{'PASS' if h1['hard_criterion_met'] else 'FAIL'}` "
        f"({_fmt_ci(em_boot['hard_drop'])} pts)"
    )
    add(
        f"- **Gap criterion** (`>= {thresholds['gap_min_pts']:.1f} pts` and 95% CI > 0): "
        f"`{'PASS' if h1['gap_criterion_met'] else 'FAIL'}` "
        f"({_fmt_ci(em_boot['gap'])} pts)"
    )
    add("")
    add("## 2. Paired Bootstrap Contrasts (Question-Level, Seed-Averaged)")
    add("")
    add(
        f"Bootstrap configuration: {ev['n_resamples']} resamples, "
        f"{ev['ci_level'] * 100:.0f}% percentile CI, RNG seed `{ev['boot_seed']}`, "
        "identical question resample indices across all three contrasts."
    )
    add("")
    add(
        "| Metric | Oracle % | Hard n=8 % | Random n=8 % | hard_drop [95% CI] | random_drop [95% CI] | gap [95% CI] |"
    )
    add("|---|---:|---:|---:|---|---|---|")
    for metric_name, b in (("EM (Primary)", em_boot), ("Token F1 (Secondary)", f1_boot)):
        add(
            f"| {metric_name} | {b['oracle_acc'] * 100.0:.2f} | {b['hard_acc'] * 100.0:.2f} "
            f"| {b['random_acc'] * 100.0:.2f} | {_fmt_ci(b['hard_drop'])} "
            f"| {_fmt_ci(b['random_drop'])} | {_fmt_ci(b['gap'])} |"
        )
    add("")
    add("## 3. Per-Unit Breakdown (7 R1 Units)")
    add("")
    pooled_inv = pv["invalid_breakdown"]
    add(
        f"Pooled R1 strict valid-short-answer rate (<=10 words, no empty/forbidden prefix): "
        f"**{pv['n_valid']}/{pv['n_rows']} ({pv['valid_pct']:.2f}%)**. "
        f"Pooled structural validity rate (ignoring `>10 words` cap): "
        f"**{pv['n_struct_valid']}/{pv['n_rows']} ({pv['struct_valid_pct']:.2f}%)** "
        f"(`>10 words only`: {pooled_inv['length_only']}/{pooled_inv['total_invalid']} invalid rows)."
    )
    add("")
    add(
        "| Unit ID | Rows | Strict Valid % | Struct Valid % | Invalid | >10w Only | EM % | Token F1 % | Mean s/gen | Median tok/s |"
    )
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for u in ev["unit_summaries"]:
        inv = u["invalid_breakdown"]
        add(
            f"| `{u['unit_id']}` | {u['n_rows']} | {u['valid_pct']:.2f} | {u['struct_valid_pct']:.2f} "
            f"| {u['n_invalid']} | {inv['length_only']} | {u['em_pct']:.2f} | {u['f1_pct']:.2f} "
            f"| {u['mean_seconds_per_gen']:.3f} | {u['median_tokens_per_second']:.2f} |"
        )
    add("")
    add("### Invalid Answer Cause Breakdown (`valid == False`)")
    add("")
    add(
        "| Unit ID | Total Invalid | >10 words only | Forbidden prefix | Empty | Both (>10w & prefix) | Other |"
    )
    add("|---|---:|---:|---:|---:|---:|---:|")
    for u in ev["unit_summaries"]:
        inv = u["invalid_breakdown"]
        add(
            f"| `{u['unit_id']}` | {inv['total_invalid']} | {inv['length_only']} | {inv['prefix_only']} "
            f"| {inv['empty']} | {inv['both_length_and_prefix']} | {inv['other']} |"
        )
    add(
        f"| **Pooled (7 units)** | **{pooled_inv['total_invalid']}** | **{pooled_inv['length_only']}** "
        f"| **{pooled_inv['prefix_only']}** | **{pooled_inv['empty']}** "
        f"| **{pooled_inv['both_length_and_prefix']}** | **{pooled_inv['other']}** |"
    )
    add("")
    add("## 4. Data Integrity & Provenance")
    add("")
    add(f"- `config_hash`: `{hashes['config_hash']}`")
    add(f"- `prereg_hash`: `{hashes['prereg_hash']}`")
    add(f"- `manifest_hash`: `{hashes['manifest_hash']}`")
    add(f"- Gold answers: `{_rel(ev['main_file'], repo_root)}` (sha256 `{ev['main_sha256']}`)")
    add("")
    add("| Unit ID | File | SHA-256 |")
    add("|---|---|---|")
    for u in ev["unit_summaries"]:
        add(f"| `{u['unit_id']}` | `{_rel(u['path'], repo_root)}` | `{u['sha256']}` |")
    add("")
    add("Generated by `scripts/evaluate_r1_h1.py`. Every value above is computed from files in `results/`.")
    add("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Rank R1 primary comparison & pre-registered H1 for Gate G4."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--results-dir", type=Path, default=None, help="Default: <repo>/results")
    parser.add_argument(
        "--main-file", type=Path, default=None, help="Default: <repo>/data/frozen/main.json"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Default: <repo>/results/r1_h1_verdict.md"
    )
    parser.add_argument(
        "--prereg", type=Path, default=None, help="Default: <repo>/configs/prereg.yaml"
    )
    return parser


def _resolve(path: Path | None, default: Path, repo_root: Path) -> Path:
    p = path if path is not None else default
    return (p if p.is_absolute() else repo_root / p).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    repo_root = Path(args.repo_root).resolve()
    results_dir = _resolve(args.results_dir, Path("results"), repo_root)
    main_file = _resolve(args.main_file, DEFAULT_MAIN_FILE, repo_root)
    output = _resolve(args.output, DEFAULT_OUTPUT, repo_root)
    prereg_path = _resolve(args.prereg, Path("configs") / "prereg.yaml", repo_root)

    if output.exists():
        print(
            f"[ERROR] Refusing to overwrite existing Gate G4 report {output} (results/ is append-only).",
            file=sys.stderr,
        )
        return 2

    try:
        ev = evaluate_r1_h1(
            results_dir,
            main_file,
            repo_root=repo_root,
            prereg_path=prereg_path,
        )
    except R1EvaluationError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    report = render_r1_verdict_report(ev, repo_root=repo_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        f.write(report)

    em = ev["em_bootstrap"]
    print(
        f"[GATE G4] H1_met={ev['h1_met']} class={ev['decision_class']} | "
        f"oracle={em['oracle_acc'] * 100.0:.2f}% "
        f"hard_drop={em['hard_drop']['estimate_pts']:+.2f}pts "
        f"[{em['hard_drop']['ci_low_pts']:+.2f}, {em['hard_drop']['ci_high_pts']:+.2f}] "
        f"gap={em['gap']['estimate_pts']:+.2f}pts "
        f"[{em['gap']['ci_low_pts']:+.2f}, {em['gap']['ci_high_pts']:+.2f}]"
    )
    print(f"[VERDICT] {ev['verdict_message']}")
    print(f"[REPORT] {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
