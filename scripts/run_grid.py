#!/usr/bin/env python3
"""Resumable main-grid rank runner for the DSAI4207 RAG study (P8).

Executes value-ordered ranks from `configs/grid_queue.yaml` sequentially via
`src.harness.run_unit`, grouping units by model within each rank to avoid
unnecessary model reloads.

For official runs (no `--dry-run` and `--backend mlx`):
- Appends one row per completed unit to `results/mac_run_log.csv`.
- Runs post-unit tripwires:
  1. `scripts/check_invariants.py` (`check_invariants`) must pass.
  2. Thermal/throughput degradation: stops after unit if median `tokens_per_second`
     drops >30% below the P6 pilot median for that `(model, condition/n)` or if
     unit mean `seconds/gen` exceeds 6.5 s.
  3. Structural validity check: computes strict `valid_rate_pct` (including
     `<=10 words` per `configs/extraction_v1.yaml`) as a diagnostic metric in
     `results/mac_run_log.csv` and terminal summaries, logging an `[INFO]`
     diagnostic note whenever strict `valid_rate_pct < 85.0%`. For
     `Qwen3-8B` and `Llama-3.1-8B-Instruct` context-bearing units across
     `R1-R5`, halts (`stopped_valid_rate`) only if unit structural validity
     (non-empty AND no forbidden refusal/explanation prefix, ignoring the
     `>10 words` cap) falls below `85.0%`. For `Qwen3-4B`, logs without
     stopping (Decision D13).
- When `R1` finishes, automatically runs `scripts/evaluate_r1_h1.py` to write
  `results/r1_h1_verdict.md` and STOPS at Gate G4 before running `R2-R5`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any
import uuid

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Hard Rule 11: Import omp_guard before torch, transformers, sentence_transformers, or mlx_lm
import src.omp_guard  # noqa: F401, E402
from scripts.check_invariants import check_invariants, sha256_file  # noqa: E402
from scripts.evaluate_r1_h1 import evaluate_r1_h1, render_r1_verdict_report  # noqa: E402
from src.backends.mlx_backend import MLXBackend, unload_active_mlx_model  # noqa: E402
from src.harness import (  # noqa: E402
    Backend,
    RunUnit,
    StubBackend,
    append_ledger_entry,
    is_path_under_results,
    load_extraction_config,
    load_paragraph_lookup,
    load_prereg_config,
    load_result_rows,
    load_seed_independent_rows,
    load_split_seed_rows,
    load_yaml_dict,
    parse_run_unit,
    parse_units_list,
    read_existing_qids,
    resolve_results_dir,
    resolve_split_input_sources,
    run_unit,
)

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_PATH = Path("configs") / "grid_queue.yaml"
DEFAULT_PILOT_DIR = Path("results") / "pilot"
DEFAULT_LOG_FILENAME = "mac_run_log.csv"
DEFAULT_VERDICT_FILENAME = "r1_h1_verdict.md"

THERMAL_DROP_FRACTION = 0.30
MAX_MEAN_SECONDS_PER_GEN = 6.5
STRICT_VALID_DIAGNOSTIC_MIN_PCT = 85.0
UNIT_STRUCTURAL_VALID_MIN_PCT = 85.0
GATED_VALID_MODELS = frozenset({"Qwen3-8B", "Llama-3.1-8B-Instruct"})
LOG_ONLY_VALID_MODELS = frozenset({"Qwen3-4B"})

MAC_RUN_LOG_COLUMNS: tuple[str, ...] = (
    "run_id",
    "rank",
    "unit_key",
    "model",
    "condition",
    "distractor_type",
    "n",
    "seed",
    "split",
    "planned_generations",
    "completed_generations",
    "newly_written",
    "resumed_skipped",
    "start_utc",
    "end_utc",
    "wall_seconds",
    "mean_seconds_per_gen",
    "median_tokens_per_second",
    "valid_rate_pct",
    "status",
)


def make_backend(
    backend_name: str,
    model_name: str,
    *,
    repo_root: Path = REPO_ROOT,
) -> Backend:
    """Instantiate the requested backend for `model_name`."""
    norm = backend_name.strip().lower()
    if norm == "stub":
        return StubBackend(model_name=model_name)
    if norm == "mlx":
        return MLXBackend(model_name=model_name, repo_root=repo_root)
    raise ValueError(f"Unknown backend {backend_name!r}; expected 'mlx' or 'stub'.")


def parse_ranks_arg(raw_ranks: Sequence[str] | str) -> list[str]:
    """Parse comma- or space-separated rank identifiers."""
    if isinstance(raw_ranks, str):
        tokens = [t.strip() for t in raw_ranks.split(",") if t.strip()]
    else:
        tokens = []
        for item in raw_ranks:
            for sub in item.split(","):
                if sub.strip():
                    tokens.append(sub.strip())
    if not tokens:
        raise ValueError("No ranks specified.")
    deduped: list[str] = []
    for tok in tokens:
        if tok not in deduped:
            deduped.append(tok)
    return deduped


def load_grid_queue(queue_path: Path) -> dict[str, Any]:
    """Load and validate `configs/grid_queue.yaml`."""
    cfg = load_yaml_dict(queue_path)
    ranks = cfg.get("ranks")
    if not isinstance(ranks, dict) or not ranks:
        raise ValueError(f"Missing or invalid 'ranks' mapping in {queue_path}")
    return cfg


def group_units_by_model(items: Sequence[tuple[str, RunUnit]]) -> list[tuple[str, RunUnit]]:
    """Group `(rank, RunUnit)` pairs by `unit.model` while preserving first-seen model order."""
    model_order: list[str] = []
    by_model: dict[str, list[tuple[str, RunUnit]]] = {}
    for rank_name, unit in items:
        if unit.model not in by_model:
            model_order.append(unit.model)
            by_model[unit.model] = []
        by_model[unit.model].append((rank_name, unit))
    grouped: list[tuple[str, RunUnit]] = []
    for model_name in model_order:
        grouped.extend(by_model[model_name])
    return grouped


def resolve_execution_plan(
    queue_cfg: Mapping[str, Any],
    *,
    ranks: Sequence[str] | None = None,
    unit_specs: Sequence[str] | None = None,
) -> list[tuple[str, RunUnit]]:
    """Resolve ordered `(rank, RunUnit)` pairs, grouped by model within each rank."""
    ranks_map = queue_cfg["ranks"]
    canonical_order = list(queue_cfg.get("rank_order", list(ranks_map.keys())))

    unit_to_rank: dict[str, str] = {}
    for r_name in canonical_order:
        if r_name not in ranks_map:
            continue
        for spec in ranks_map[r_name].get("units", []):
            unit_to_rank[parse_run_unit(str(spec)).unit_id] = r_name

    if ranks:
        unknown = [r for r in ranks if r not in ranks_map]
        if unknown:
            raise ValueError(
                f"Unknown rank(s) {unknown!r}; expected subset of {list(ranks_map.keys())}"
            )
        ordered_ranks = [r for r in canonical_order if r in ranks]
        for r in ranks:
            if r not in ordered_ranks:
                ordered_ranks.append(r)

        filter_ids: set[str] | None = None
        if unit_specs:
            filter_ids = {u.unit_id for u in parse_units_list(unit_specs)}

        plan: list[tuple[str, RunUnit]] = []
        for rank_name in ordered_ranks:
            raw_units = ranks_map[rank_name].get("units", [])
            rank_pairs = [(rank_name, parse_run_unit(str(s))) for s in raw_units]
            if filter_ids is not None:
                rank_pairs = [pair for pair in rank_pairs if pair[1].unit_id in filter_ids]
            plan.extend(group_units_by_model(rank_pairs))
        if not plan:
            raise ValueError("No units matched the requested ranks/units filter.")
        return plan

    if unit_specs:
        parsed_units = parse_units_list(unit_specs)
        pairs = [(unit_to_rank.get(u.unit_id, "custom"), u) for u in parsed_units]
        return group_units_by_model(pairs)

    raise ValueError("Must specify --ranks and/or --units.")


def get_target_qids(
    unit: RunUnit,
    *,
    repo_root: Path,
    max_questions: int | None = None,
) -> list[str]:
    """Determine the ordered list of target `question_id`s expected for `unit`."""
    prereg_cfg = load_prereg_config(repo_root / "configs" / "prereg.yaml")
    draw_seeds = [int(s) for s in prereg_cfg["rng"]["draw_seeds"]]
    inputs_dir, _, _ = resolve_split_input_sources(repo_root=repo_root, split=unit.split)

    if unit.is_seed_independent:
        rows = load_seed_independent_rows(inputs_dir, unit.split, draw_seeds=draw_seeds)
    else:
        assert unit.seed is not None
        rows = load_split_seed_rows(inputs_dir, unit.split, unit.seed)

    if max_questions is not None:
        if max_questions < 0:
            raise ValueError(f"max_questions must be non-negative, got {max_questions}")
        rows = rows[:max_questions]
    return [str(r["question_id"]) for r in rows]


def _is_ledger_current(ledger_path: Path, unit_file: Path, repo_root: Path) -> bool:
    """Return True if `LEDGER.csv` already records the current `(file, line_count, sha256)`."""
    if not ledger_path.exists() or not unit_file.exists():
        return False
    raw_bytes = unit_file.read_bytes()
    line_count = len(raw_bytes.splitlines(keepends=True))
    file_sha = sha256_file(unit_file)
    try:
        rel_path = unit_file.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel_path = unit_file.name

    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            norm = {k.strip().lower().replace(" ", "_"): (v or "").strip() for k, v in row.items() if k}
            if (
                norm.get("file") == rel_path
                and norm.get("line_count") == str(line_count)
                and norm.get("sha256", "").lower() == file_sha.lower()
            ):
                return True
    return False


def load_pilot_tps_baselines(pilot_dir: Path) -> dict[tuple[str, str, str | None, int], float]:
    """Compute P6 pilot median `tokens_per_second` per `(model, condition, distractor_type, n)`."""
    baselines: dict[tuple[str, str, str | None, int], float] = {}
    if not pilot_dir.exists():
        return baselines

    for path in sorted(pilot_dir.glob("*.jsonl")):
        try:
            unit = parse_run_unit(path.stem)
        except ValueError:
            continue
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            continue
        tps_vals = [float(r["tokens_per_second"]) for r in rows if "tokens_per_second" in r]
        if tps_vals:
            baselines[(unit.model, unit.condition, unit.distractor_type, unit.n)] = (
                statistics.median(tps_vals)
            )
    return baselines


def lookup_pilot_baseline(
    baselines: Mapping[tuple[str, str, str | None, int], float],
    unit: RunUnit,
) -> tuple[float | None, str]:
    """Lookup P6 pilot median `tokens_per_second` for `(model, condition/n)`."""
    exact_key = (unit.model, unit.condition, unit.distractor_type, unit.n)
    if exact_key in baselines:
        return baselines[exact_key], "exact"

    # For intermediate doses n in {1, 2, 4} (not run in P6), use the model's n=8 pilot
    # median for the same distractor_type as a conservative lower-bound throughput floor.
    if unit.condition == "rag" and unit.n in (1, 2, 4):
        floor_key = (unit.model, "rag", unit.distractor_type, 8)
        if floor_key in baselines:
            return baselines[floor_key], "pilot_n8_floor"
    return None, "none"


def is_row_structurally_valid(
    row: Mapping[str, Any],
    extraction_cfg: Mapping[str, Any],
) -> bool:
    """Return True iff `row['extracted_answer']` is non-empty and lacks forbidden prefixes.

    Ignores the `max_words` (`>10 words`) length cap from `configs/extraction_v1.yaml`.
    """
    require_non_empty = bool(extraction_cfg.get("require_non_empty", True))
    invalid_prefixes = tuple(
        str(p).lower()
        for p in extraction_cfg.get("invalid_starting_phrases_case_insensitive", ())
    )
    candidate = str(row.get("extracted_answer", "")).strip()
    if require_non_empty and not candidate:
        return False
    lowered = candidate.lower()
    return not any(lowered.startswith(prefix) for prefix in invalid_prefixes)


def compute_cumulative_context_valid_rate(
    results_dir: Path,
    model: str,
    *,
    allow_stub: bool,
    repo_root: Path,
) -> tuple[int, int, float | None]:
    """Compute `(n_valid, n_total, valid_pct)` across completed context-bearing `main` units."""
    if not results_dir.exists():
        return 0, 0, None
    n_valid = 0
    n_total = 0
    for path in sorted(results_dir.glob(f"{model}__*__main.jsonl")):
        try:
            unit = parse_run_unit(path.stem)
        except ValueError:
            continue
        if unit.model != model or unit.split != "main" or unit.condition == "closed_book":
            continue
        rows = load_result_rows(path, allow_stub=allow_stub, repo_root=repo_root)
        n_total += len(rows)
        n_valid += sum(1 for r in rows if r.get("valid") is True)
    if n_total == 0:
        return 0, 0, None
    return n_valid, n_total, 100.0 * n_valid / n_total


def append_mac_run_log(log_path: Path, row_data: Mapping[str, Any]) -> None:
    """Append one completed-unit record to `results/mac_run_log.csv`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MAC_RUN_LOG_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow({col: row_data[col] for col in MAC_RUN_LOG_COLUMNS})
        f.flush()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"grid_{ts}_{uuid.uuid4().hex[:8]}"


def run_grid(
    *,
    ranks: Sequence[str] | None = None,
    unit_specs: Sequence[str] | None = None,
    backend_name: str = "mlx",
    dry_run: bool = False,
    max_questions: int | None = None,
    results_dir: Path | str | None = None,
    queue_path: Path | None = None,
    pilot_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute requested rank(s) or unit(s) with resume, logging, tripwires, and Gate G4."""
    resolved_root = Path(repo_root).resolve()
    norm_backend = backend_name.strip().lower()
    is_stub = norm_backend == "stub"

    out_base_dir = resolve_results_dir(
        results_dir,
        backend_name=norm_backend,
        is_stub=is_stub,
        dry_run=dry_run,
        repo_root=resolved_root,
    )
    if (is_stub or dry_run) and is_path_under_results(out_base_dir, repo_root=resolved_root):
        raise ValueError(
            f"Refusing to write stub or dry-run outputs under results/: {out_base_dir}"
        )

    is_official = (
        not dry_run
        and not is_stub
        and is_path_under_results(out_base_dir, repo_root=resolved_root)
    )

    p_queue = (queue_path or (resolved_root / DEFAULT_QUEUE_PATH)).resolve()
    queue_cfg = load_grid_queue(p_queue)
    plan = resolve_execution_plan(queue_cfg, ranks=ranks, unit_specs=unit_specs)

    p_pilot = (pilot_dir or (resolved_root / DEFAULT_PILOT_DIR)).resolve()
    pilot_baselines = load_pilot_tps_baselines(p_pilot)

    ext_cfg_path = resolved_root / "configs" / "extraction_v1.yaml"
    extraction_cfg = load_extraction_config(ext_cfg_path) if ext_cfg_path.exists() else {}

    run_id = _new_run_id()
    log_path = out_base_dir / DEFAULT_LOG_FILENAME
    ledger_path = resolved_root / "results" / "LEDGER.csv"

    paragraph_lookup: dict[tuple[int, int], str] | None = None
    raw_data_path = resolved_root / "data" / "raw" / "dev-v2.0.json"

    active_backend: Backend | None = None
    model_loads = 0
    executed_records: list[dict[str, Any]] = []
    stop_reason: str | None = None
    gate_g4_verdict_path: Path | None = None

    completed_ranks_seen: set[str] = set()
    rank_total_units: dict[str, int] = {}
    for r_name, _ in plan:
        rank_total_units[r_name] = rank_total_units.get(r_name, 0) + 1
    rank_done_units: dict[str, int] = {}

    try:
        for idx, (rank_name, unit) in enumerate(plan):
            target_qids = get_target_qids(
                unit,
                repo_root=resolved_root,
                max_questions=max_questions,
            )
            planned_count = len(target_qids)
            unit_file = unit.output_path(out_base_dir)
            existing_qids = read_existing_qids(unit_file)
            missing_qids = [q for q in target_qids if q not in existing_qids]

            start_utc = _utc_now_iso()
            t0 = time.perf_counter()

            if missing_qids:
                if unit.condition != "closed_book" and paragraph_lookup is None:
                    paragraph_lookup = load_paragraph_lookup(raw_data_path)

                if active_backend is None or active_backend.model_name != unit.model:
                    if active_backend is not None and hasattr(active_backend, "unload"):
                        active_backend.unload()
                    active_backend = make_backend(
                        norm_backend,
                        unit.model,
                        repo_root=resolved_root,
                    )
                    model_loads += 1

                summary = run_unit(
                    unit=unit,
                    backend=active_backend,
                    max_questions=max_questions,
                    results_dir=out_base_dir,
                    dry_run=dry_run,
                    repo_root=resolved_root,
                    paragraph_lookup=paragraph_lookup,
                )
                newly_written = int(summary["written_count"])
                resumed_skipped = int(summary["skipped_resume_count"])
            else:
                if is_official and unit_file.exists() and not _is_ledger_current(
                    ledger_path, unit_file, resolved_root
                ):
                    append_ledger_entry(
                        ledger_path=ledger_path,
                        unit_file=unit_file,
                        repo_root=resolved_root,
                    )
                newly_written = 0
                resumed_skipped = len(target_qids)

            wall_seconds = time.perf_counter() - t0
            end_utc = _utc_now_iso()

            unit_rows = load_result_rows(
                unit_file,
                allow_stub=(is_stub or dry_run),
                repo_root=resolved_root,
            )
            completed_count = len(unit_rows)
            mean_sec = statistics.mean(float(r["seconds"]) for r in unit_rows)
            median_tps = statistics.median(float(r["tokens_per_second"]) for r in unit_rows)
            n_valid = sum(1 for r in unit_rows if r.get("valid") is True)
            valid_rate_pct = 100.0 * n_valid / completed_count
            n_struct_valid = sum(
                1 for r in unit_rows if is_row_structurally_valid(r, extraction_cfg)
            )
            struct_valid_pct = 100.0 * n_struct_valid / completed_count

            # -----------------------------------------------------------------
            # Post-unit Tripwires
            # -----------------------------------------------------------------
            status = "already_complete" if newly_written == 0 else "ok"
            unit_stop_reason: str | None = None

            # Tripwire 1: Invariants must pass after every unit
            inv_errors = check_invariants(repo_root=resolved_root)
            if inv_errors:
                for err in inv_errors:
                    logger.error("[TRIPWIRE INVARIANTS] %s: %s", unit.unit_id, err)
                status = "stopped_invariants"
                unit_stop_reason = "invariants"

            # Tripwire 2: Thermal / throughput degradation (only when new gens ran)
            if unit_stop_reason is None and newly_written > 0:
                pilot_med_tps, baseline_kind = lookup_pilot_baseline(pilot_baselines, unit)
                tps_drop_tripped = False
                if pilot_med_tps is not None and pilot_med_tps > 0.0:
                    threshold_tps = pilot_med_tps * (1.0 - THERMAL_DROP_FRACTION)
                    if median_tps < threshold_tps:
                        tps_drop_tripped = True
                        logger.warning(
                            "[TRIPWIRE THERMAL] %s: median tok/s=%.4f < %.4f "
                            "(>30%% below P6 %s baseline %.4f)",
                            unit.unit_id,
                            median_tps,
                            threshold_tps,
                            baseline_kind,
                            pilot_med_tps,
                        )
                sec_tripped = mean_sec > MAX_MEAN_SECONDS_PER_GEN
                if sec_tripped:
                    logger.warning(
                        "[TRIPWIRE THERMAL] %s: mean s/gen=%.4f > %.2f s",
                        unit.unit_id,
                        mean_sec,
                        MAX_MEAN_SECONDS_PER_GEN,
                    )
                if tps_drop_tripped or sec_tripped:
                    if not dry_run:
                        status = "stopped_thermal"
                        unit_stop_reason = "thermal"
                    else:
                        logger.warning(
                            "[DRY-RUN NOTE] Thermal threshold flagged on %d-question dry-run; continuing.",
                            completed_count,
                        )

            # Tripwire 3: Structural validity on context-bearing units (strict <=10w is diagnostic)
            if unit.condition != "closed_book":
                _, pooled_total, pooled_valid_pct = compute_cumulative_context_valid_rate(
                    out_base_dir,
                    unit.model,
                    allow_stub=(is_stub or dry_run),
                    repo_root=resolved_root,
                )
                pooled_str = (
                    f"{pooled_valid_pct:.2f}% (n={pooled_total})"
                    if pooled_valid_pct is not None
                    else "N/A"
                )
                if unit.model in LOG_ONLY_VALID_MODELS:
                    logger.info(
                        "[D13 LOG] %s: strict valid=%.2f%% (%d/%d), structural valid=%.2f%% (%d/%d), "
                        "cumulative pooled strict valid=%s",
                        unit.unit_id,
                        valid_rate_pct,
                        n_valid,
                        completed_count,
                        struct_valid_pct,
                        n_struct_valid,
                        completed_count,
                        pooled_str,
                    )
                elif unit.model in GATED_VALID_MODELS:
                    if valid_rate_pct < STRICT_VALID_DIAGNOSTIC_MIN_PCT:
                        logger.info(
                            "[VALID DIAGNOSTIC] %s: strict <=10-word valid_rate_pct=%.2f%% (%d/%d) "
                            "< %.1f%% (non-halting diagnostic; structural valid=%.2f%% (%d/%d), "
                            "cumulative pooled strict=%s)",
                            unit.unit_id,
                            valid_rate_pct,
                            n_valid,
                            completed_count,
                            STRICT_VALID_DIAGNOSTIC_MIN_PCT,
                            struct_valid_pct,
                            n_struct_valid,
                            completed_count,
                            pooled_str,
                        )
                    if (
                        unit_stop_reason is None
                        and newly_written > 0
                        and struct_valid_pct < UNIT_STRUCTURAL_VALID_MIN_PCT
                    ):
                        logger.warning(
                            "[TRIPWIRE VALID RATE] %s: unit structural valid rate %.2f%% (%d/%d) "
                            "< %.1f%% (empty or forbidden refusal/explanation prefix)",
                            unit.unit_id,
                            struct_valid_pct,
                            n_struct_valid,
                            completed_count,
                            UNIT_STRUCTURAL_VALID_MIN_PCT,
                        )
                        if not dry_run:
                            status = "stopped_valid_rate"
                            unit_stop_reason = "valid_rate"
                        else:
                            logger.warning(
                                "[DRY-RUN NOTE] Unit structural valid rate %.2f%% < %.1f%% on "
                                "%d-question dry-run; continuing.",
                                struct_valid_pct,
                                UNIT_STRUCTURAL_VALID_MIN_PCT,
                                completed_count,
                            )
            else:
                logger.info(
                    "[CLOSED-BOOK] %s: strict valid=%.2f%% (%d/%d), structural valid=%.2f%% (%d/%d)",
                    unit.unit_id,
                    valid_rate_pct,
                    n_valid,
                    completed_count,
                    struct_valid_pct,
                    n_struct_valid,
                    completed_count,
                )

            log_row: dict[str, Any] = {
                "run_id": run_id,
                "rank": rank_name,
                "unit_key": unit.unit_id,
                "model": unit.model,
                "condition": unit.condition,
                "distractor_type": unit.distractor_type if unit.distractor_type is not None else "none",
                "n": int(unit.n),
                "seed": str(unit.seed) if unit.seed is not None else "none",
                "split": unit.split,
                "planned_generations": planned_count,
                "completed_generations": completed_count,
                "newly_written": newly_written,
                "resumed_skipped": resumed_skipped,
                "start_utc": start_utc,
                "end_utc": end_utc,
                "wall_seconds": f"{wall_seconds:.3f}",
                "mean_seconds_per_gen": f"{mean_sec:.4f}",
                "median_tokens_per_second": f"{median_tps:.4f}",
                "valid_rate_pct": f"{valid_rate_pct:.2f}",
                "status": status,
            }
            if is_official:
                append_mac_run_log(log_path, log_row)

            executed_records.append(log_row)
            print(
                f"[{rank_name}][{status}] {unit.unit_id}: "
                f"new={newly_written} skipped={resumed_skipped} total={completed_count}/{planned_count} "
                f"mean_s={mean_sec:.3f} med_tps={median_tps:.2f} valid={valid_rate_pct:.2f}% "
                f"wall={wall_seconds:.1f}s"
            )

            rank_done_units[rank_name] = rank_done_units.get(rank_name, 0) + 1
            if unit_stop_reason is not None:
                stop_reason = unit_stop_reason
                break

            if rank_done_units[rank_name] == rank_total_units[rank_name]:
                queue_r1_specs = queue_cfg["ranks"].get("R1", {}).get("units", [])
                expected_rank_size = len(queue_cfg["ranks"].get(rank_name, {}).get("units", []))
                if expected_rank_size == 0 or rank_done_units[rank_name] >= expected_rank_size:
                    completed_ranks_seen.add(rank_name)

                r1_all_present = (
                    rank_name == "R1"
                    and bool(queue_r1_specs)
                    and all(
                        parse_run_unit(str(spec)).output_path(out_base_dir).exists()
                        for spec in queue_r1_specs
                    )
                )
                if r1_all_present and is_official and max_questions is None:
                    completed_ranks_seen.add("R1")
                    # Unload model before Gate G4 evaluation & stop
                    if active_backend is not None and hasattr(active_backend, "unload"):
                        active_backend.unload()
                        active_backend = None

                    verdict_path = out_base_dir / DEFAULT_VERDICT_FILENAME
                    main_file = resolved_root / "data" / "frozen" / "main.json"
                    if verdict_path.exists():
                        logger.info(
                            "[GATE G4] Verdict report already exists at %s (append-only preserved).",
                            verdict_path,
                        )
                    else:
                        ev = evaluate_r1_h1(
                            out_base_dir,
                            main_file,
                            repo_root=resolved_root,
                        )
                        report_text = render_r1_verdict_report(ev, repo_root=resolved_root)
                        verdict_path.parent.mkdir(parents=True, exist_ok=True)
                        with verdict_path.open("x", encoding="utf-8") as f:
                            f.write(report_text)
                        em = ev["em_bootstrap"]
                        print(
                            f"[GATE G4] H1_met={ev['h1_met']} class={ev['decision_class']} | "
                            f"hard_drop={em['hard_drop']['estimate_pts']:+.2f}pts "
                            f"gap={em['gap']['estimate_pts']:+.2f}pts"
                        )
                        print(f"[VERDICT] {ev['verdict_message']}")
                        print(f"[REPORT] {verdict_path}")

                    gate_g4_verdict_path = verdict_path
                    stop_reason = "gate_g4"
                    remaining_units = len(plan) - (idx + 1)
                    if remaining_units > 0:
                        print(
                            f"[GATE G4 STOP] Stopping after R1 for human review "
                            f"({remaining_units} downstream R2-R5 unit(s) deferred)."
                        )
                    else:
                        print("[GATE G4 STOP] R1 complete. Review verdict before running R2-R5.")
                    break
    finally:
        if active_backend is not None and hasattr(active_backend, "unload"):
            active_backend.unload()
        else:
            unload_active_mlx_model()

    return {
        "run_id": run_id,
        "output_dir": out_base_dir,
        "is_official": is_official,
        "model_loads": model_loads,
        "executed_units": executed_records,
        "completed_ranks": sorted(completed_ranks_seen),
        "stop_reason": stop_reason,
        "verdict_path": gate_g4_verdict_path,
        "log_path": log_path if is_official else None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute main-grid ranks from configs/grid_queue.yaml with resume and tripwires."
    )
    parser.add_argument(
        "--ranks",
        nargs="+",
        default=None,
        help="Comma- or space-separated ranks to run (e.g., R1 or R2,R3).",
    )
    parser.add_argument(
        "--units",
        nargs="+",
        default=None,
        help="Optional explicit run unit(s) to run (or filter within --ranks).",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="mlx",
        choices=("mlx", "stub"),
        help="Inference backend (default: mlx).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in scratch/dryrun and never modify results/ or append logs/verdict.",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=None,
        help="Limit number of questions per unit (e.g., 20 for dry-run verification).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Override output directory (refused under results/ for --dry-run or --backend stub).",
    )
    parser.add_argument(
        "--queue",
        type=Path,
        default=None,
        help="Path to grid_queue.yaml (default: <repo>/configs/grid_queue.yaml).",
    )
    parser.add_argument(
        "--pilot-dir",
        type=Path,
        default=None,
        help="Path to P6 pilot results directory (default: <repo>/results/pilot).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.ranks and not args.units:
        parser.error("At least one of --ranks or --units is required.")

    try:
        ranks = parse_ranks_arg(args.ranks) if args.ranks else None
        res = run_grid(
            ranks=ranks,
            unit_specs=args.units,
            backend_name=args.backend,
            dry_run=bool(args.dry_run),
            max_questions=args.questions,
            results_dir=args.results_dir,
            queue_path=args.queue,
            pilot_dir=args.pilot_dir,
            repo_root=args.repo_root,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    stop_reason = res["stop_reason"]
    if stop_reason in ("invariants", "thermal", "valid_rate"):
        print(f"[TRIPWIRE STOP] Halted due to tripwire: {stop_reason}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
