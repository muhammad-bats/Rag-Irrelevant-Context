"""Unit and sandbox integration tests for P8 main-grid queue, runner, and Gate G4 evaluator.

Tests cover:
1. `configs/grid_queue.yaml` completeness, canonical unit IDs, rank totals (78 units = 39,000 gens).
2. Model grouping within ranks (zero unnecessary model reloads).
3. Dry-run and stub output-directory guardrails (never write to `results/`).
4. Official-style sandbox execution (`FakeOfficialBackend`): `results/mac_run_log.csv`
   exact 20-column schema, `LEDGER.csv` + `check_invariants` pass, and mid-unit / cross-unit resume.
5. All 3 post-unit tripwires:
   - Tripwire 1: `check_invariants` failure halts after unit.
   - Tripwire 2: thermal/throughput degradation (>30% drop below P6 pilot median or mean > 6.5 s/gen)
     halts after unit (and boundary equality does not false-trigger).
   - Tripwire 3: computes strict `valid_rate_pct` as a diagnostic (`[INFO]` log when < 85.0%)
     without halting on `>10 word` verbose spans, halts (`stopped_valid_rate`) only when
     a context-bearing unit's structural validity rate (non-empty and no forbidden prefix)
     falls below `85.0%` for `Qwen3-8B` / `Llama-3.1-8B-Instruct`, ignores `closed_book`,
     and logs without stopping for `Qwen3-4B` (Decision D13).
6. Gate G4 (`scripts/evaluate_r1_h1.py` + `run_grid.py` R1 stop):
   - Auto-evaluates R1, writes `results/r1_h1_verdict.md` (with `>10 word` breakdown),
     and stops before R2-R5.
   - Covers decision classes `(i)`, `(ii)`, `(iii)`, `(iv)`, and residual class `(v)`.
   - Verifies strict hash validation, completeness checks, and append-only refusal to overwrite.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
import json
import logging
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.evaluate_r1_h1 as r1_eval  # noqa: E402
import scripts.run_grid as run_grid_mod  # noqa: E402
from scripts.check_invariants import check_invariants, sha256_file  # noqa: E402
from src.harness import (  # noqa: E402
    Backend,
    RunUnit,
    compute_study_hashes,
    parse_run_unit,
    sha256_text,
)
from src.stats import load_prereg  # noqa: E402


class FakeOfficialMLXBackend(Backend):
    """Non-stub mock MLX backend for `tmp_path` sandbox tests."""

    instantiation_log: list[str] = []

    def __init__(
        self,
        model_name: str = "Qwen3-8B",
        *,
        answer_fn: Callable[[str, str], str] | None = None,
        seconds_per_gen: float = 0.5,
        gen_tokens: int = 10,
    ) -> None:
        self.model_name = model_name
        self.backend_name = "mlx"
        self.is_stub = False
        self.model_id = f"official/{model_name}"
        self.answer_fn = answer_fn
        self.seconds_per_gen = seconds_per_gen
        self.gen_tokens = gen_tokens
        self.last_generation_seconds: float | None = None
        self.last_generated_tokens: int | None = None
        self.unloaded = False
        FakeOfficialMLXBackend.instantiation_log.append(model_name)

    def format_prompt(self, messages: Sequence[Mapping[str, str]]) -> str:
        content = str(messages[0]["content"])
        return f"<|fake_mlx|{self.model_name}|>\n{content}\n<|assistant|>\n"

    def generate(
        self,
        prompt_texts: Sequence[str],
        max_new_tokens: int,
        greedy: bool = True,
    ) -> list[str]:
        self.last_generation_seconds = float(self.seconds_per_gen)
        self.last_generated_tokens = int(self.gen_tokens)
        outputs: list[str] = []
        for p in prompt_texts:
            if self.answer_fn is not None:
                outputs.append(self.answer_fn(self.model_name, p))
            else:
                outputs.append(f"ans_{sha256_text(p)[:6]}")
        return outputs

    def unload(self) -> None:
        self.unloaded = True


def _make_input_row(
    qid: str,
    seed: int,
    *,
    gold_answers: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "question_id": qid,
        "split": "main",
        "seed": seed,
        "article_index": 0,
        "article_title": "Test_Article",
        "question_text": f"What is the answer for {qid}?",
        "gold_answers": gold_answers or [f"gold_{qid}"],
        "gold_paragraph_id": [0, 0],
        "gold_score": 0.8,
        "hard_pool_paragraph_ids": [[1, i] for i in range(20)],
        "hard_paragraph_ids": [[1, i] for i in range(8)],
        "hard_candidate_scores": [0.6 - 0.01 * i for i in range(8)],
        "random_paragraph_ids": [[2, i] for i in range(8)],
        "random_length_match_windows": [5] * 8,
        "p": 0.5,
        "gold_positions": {"1": 0, "2": 1, "4": 2, "8": 4},
        "token_lengths": {
            "qwen3": {"gold": 50, "hard": [50] * 8, "random": [50] * 8},
            "llama3": {"gold": 48, "hard": [48] * 8, "random": [48] * 8},
        },
        "rejection_counts": {
            "candidate_depth": 100,
            "hard_top_k_leak_rejected": 0,
            "hard_before_pool_k_leak_rejected": 0,
            "hard_top_k_non_rejected": 100,
            "random_pool_non_gold_article_total": 1000,
            "random_pool_leak_rejected": 0,
        },
    }


def _build_sandbox(
    tmp_path: Path,
    *,
    n_questions: int = 20,
    pilot_tps: dict[tuple[str, str, str | None, int], float] | None = None,
) -> Path:
    """Create a self-contained sandbox repo with configs, frozen main, raw data, and pilot files."""
    for rel in (
        "configs",
        "tests",
        "data/raw",
        "data/frozen",
        "data/sampling",
        "results/pilot",
    ):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    for rel in (
        "configs/prereg.yaml",
        "configs/prompt_v1.yaml",
        "configs/extraction_v1.yaml",
        "configs/runtime.yaml",
        "configs/grid_queue.yaml",
        "tests/prereg.sha256",
        "tests/prompt.sha256",
        "requirements.txt",
        "requirements-mac.txt",
    ):
        shutil.copyfile(REPO_ROOT / rel, tmp_path / rel)

    articles = []
    for art_idx, title in enumerate(["Gold_Art", "Hard_Art", "Random_Art"]):
        paragraphs = [
            {"context": f"Passage [{art_idx}, {p_idx}] text.", "qas": []}
            for p_idx in range(20)
        ]
        articles.append({"title": title, "paragraphs": paragraphs})
    (tmp_path / "data" / "raw" / "dev-v2.0.json").write_text(
        json.dumps({"version": "v2.0", "data": articles}),
        encoding="utf-8",
    )

    qids = [f"q_{i:03d}" for i in range(n_questions)]
    main_questions = [
        {
            "question_id": qid,
            "article_index": 0,
            "article_title": "Gold_Art",
            "paragraph_id": [0, 0],
            "paragraph_index": 0,
            "question_text": f"What is the answer for {qid}?",
            "gold_answers": [f"gold_{qid}"],
        }
        for qid in qids
    ]
    main_json = tmp_path / "data" / "frozen" / "main.json"
    main_json.write_text(json.dumps(main_questions, indent=2), encoding="utf-8")

    output_files: dict[str, Any] = {
        "main": {"path": "data/frozen/main.json", "count": n_questions, "sha256": sha256_file(main_json)}
    }
    for seed in (0, 1, 2):
        seed_path = tmp_path / "data" / "frozen" / f"main_seed{seed}.jsonl"
        seed_path.write_text(
            "".join(json.dumps(_make_input_row(qid, seed)) + "\n" for qid in qids),
            encoding="utf-8",
        )
        output_files[f"main_seed{seed}"] = {
            "path": f"data/frozen/main_seed{seed}.jsonl",
            "count": n_questions,
            "sha256": sha256_file(seed_path),
        }

    manifest_path = tmp_path / "data" / "frozen" / "manifest.json"
    manifest_path.write_text(
        json.dumps({"final_n": n_questions, "output_files": output_files}, indent=2),
        encoding="utf-8",
    )
    (tmp_path / "data" / "frozen" / "manifest.sha256").write_text(
        f"{sha256_file(manifest_path)}  data/frozen/manifest.json\n",
        encoding="utf-8",
    )

    if pilot_tps:
        hashes = compute_study_hashes(tmp_path)
        for (model, cond, dtype, n), tps in pilot_tps.items():
            u = RunUnit(
                model=model,
                condition=cond,
                distractor_type=dtype,
                n=n,
                seed=(0 if cond == "rag" else None),
                split="pilot",
            )
            p_file = u.output_path(tmp_path / "results")
            p_file.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "qid": f"pq_{i}",
                    "tokens_per_second": tps,
                    "seconds": 1.0,
                    "config_hash": hashes["config_hash"],
                    "prereg_hash": hashes["prereg_hash"],
                    "manifest_hash": hashes["manifest_hash"],
                }
                for i in range(10)
            ]
            p_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    return tmp_path


# ---------------------------------------------------------------------------
# 1. Queue Config (configs/grid_queue.yaml) Tests
# ---------------------------------------------------------------------------


def test_grid_queue_yaml_structure_and_78_units() -> None:
    queue_path = REPO_ROOT / "configs" / "grid_queue.yaml"
    cfg = run_grid_mod.load_grid_queue(queue_path)

    assert cfg["split"] == "main"
    assert cfg["questions_per_unit"] == 500
    assert cfg["total_units"] == 78
    assert cfg["total_generations"] == 39000
    assert cfg["rank_order"] == ["R1", "R2", "R3", "R4", "R5"]

    expected_counts = {"R1": 7, "R2": 1, "R3": 16, "R4": 18, "R5": 36}
    seen_units: list[str] = []

    for rank_name, exp_cnt in expected_counts.items():
        rank_cfg = cfg["ranks"][rank_name]
        raw_units = rank_cfg["units"]
        assert rank_cfg["expected_units"] == exp_cnt
        assert rank_cfg["expected_generations"] == exp_cnt * 500
        assert len(raw_units) == exp_cnt
        for spec in raw_units:
            parsed = parse_run_unit(spec)
            assert parsed.unit_id == spec
            assert parsed.split == "main"
            seen_units.append(spec)

    assert len(seen_units) == 78
    assert len(set(seen_units)) == 78

    # Check exact R1 contents
    assert set(cfg["ranks"]["R1"]["units"]) == {
        "Qwen3-8B__oracle__none__n0__seednone__main",
        "Qwen3-8B__rag__hard_negative__n8__seed0__main",
        "Qwen3-8B__rag__hard_negative__n8__seed1__main",
        "Qwen3-8B__rag__hard_negative__n8__seed2__main",
        "Qwen3-8B__rag__random_length_matched__n8__seed0__main",
        "Qwen3-8B__rag__random_length_matched__n8__seed1__main",
        "Qwen3-8B__rag__random_length_matched__n8__seed2__main",
    }
    assert cfg["ranks"]["R2"]["units"] == ["Qwen3-8B__closed_book__none__n0__seednone__main"]


# ---------------------------------------------------------------------------
# 2. Model Grouping & Dry-Run / Stub Guardrails
# ---------------------------------------------------------------------------


def test_model_grouping_within_rank_avoids_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_sandbox(tmp_path, n_questions=5)
    # Create an interleaved custom queue in R3 to verify run_grid groups by model
    interleaved_queue = {
        "rank_order": ["R3"],
        "ranks": {
            "R3": {
                "units": [
                    "Llama-3.1-8B-Instruct__closed_book__none__n0__seednone__main",
                    "Qwen3-4B__closed_book__none__n0__seednone__main",
                    "Llama-3.1-8B-Instruct__oracle__none__n0__seednone__main",
                    "Qwen3-4B__oracle__none__n0__seednone__main",
                ]
            }
        },
    }
    q_path = root / "configs" / "interleaved_queue.yaml"
    q_path.write_text(yaml.safe_dump(interleaved_queue), encoding="utf-8")

    FakeOfficialMLXBackend.instantiation_log = []
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(mname),
    )

    res = run_grid_mod.run_grid(
        ranks=["R3"],
        backend_name="mlx",
        dry_run=False,
        queue_path=q_path,
        repo_root=root,
    )
    assert res["model_loads"] == 2
    assert FakeOfficialMLXBackend.instantiation_log == ["Llama-3.1-8B-Instruct", "Qwen3-4B"]
    executed_models = [r["model"] for r in res["executed_units"]]
    assert executed_models == [
        "Llama-3.1-8B-Instruct",
        "Llama-3.1-8B-Instruct",
        "Qwen3-4B",
        "Qwen3-4B",
    ]


def test_dry_run_writes_to_scratch_never_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_sandbox(tmp_path, n_questions=25)
    FakeOfficialMLXBackend.instantiation_log = []
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(mname),
    )

    res = run_grid_mod.run_grid(
        unit_specs=[
            "Qwen3-8B__closed_book__none__n0__seednone__main",
            "Qwen3-8B__oracle__none__n0__seednone__main",
        ],
        backend_name="mlx",
        dry_run=True,
        max_questions=10,
        repo_root=root,
    )
    assert res["is_official"] is False
    assert res["log_path"] is None
    assert res["output_dir"] == (root / "scratch" / "dryrun").resolve()
    assert not (root / "results" / "mac_run_log.csv").exists()
    assert not (root / "results" / "LEDGER.csv").exists()
    assert not (root / "results" / "r1_h1_verdict.md").exists()
    assert len(list((root / "scratch" / "dryrun").glob("*.jsonl"))) == 2

    # Explicitly refusing results/ under --dry-run
    with pytest.raises(ValueError, match="results/"):
        run_grid_mod.run_grid(
            ranks=["R2"],
            backend_name="mlx",
            dry_run=True,
            results_dir=str(root / "results"),
            repo_root=root,
        )


# ---------------------------------------------------------------------------
# 3. Official Log Schema, Resume, and Check Invariants
# ---------------------------------------------------------------------------


def test_official_run_log_schema_and_resumability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_sandbox(
        tmp_path,
        n_questions=12,
        pilot_tps={
            ("Qwen3-8B", "closed_book", None, 0): 15.0,
            ("Qwen3-8B", "oracle", None, 0): 8.0,
            ("Qwen3-8B", "rag", "hard_negative", 8): 1.5,
            ("Qwen3-8B", "rag", "random_length_matched", 8): 1.2,
        },
    )
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, seconds_per_gen=0.5, gen_tokens=10
        ),
    )

    # First run: R2 (closed_book, 12 questions)
    res1 = run_grid_mod.run_grid(ranks=["R2"], backend_name="mlx", repo_root=root)
    assert res1["stop_reason"] is None
    log_path = root / "results" / "mac_run_log.csv"
    assert log_path.exists()

    with log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == run_grid_mod.MAC_RUN_LOG_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["rank"] == "R2"
    assert rows[0]["unit_key"] == "Qwen3-8B__closed_book__none__n0__seednone__main"
    assert rows[0]["planned_generations"] == "12"
    assert rows[0]["completed_generations"] == "12"
    assert rows[0]["newly_written"] == "12"
    assert rows[0]["resumed_skipped"] == "0"
    assert rows[0]["status"] == "ok"

    # Simulate an interrupted partial file for R1 unit 1 (oracle: 5/12 rows present)
    hashes = compute_study_hashes(repo_root=root, split="main")
    oracle_unit = parse_run_unit("Qwen3-8B__oracle__none__n0__seednone__main")
    oracle_file = oracle_unit.output_path(root / "results")
    partial_rows = [
        {
            "qid": f"q_{i:03d}",
            "model": "Qwen3-8B",
            "condition": "oracle",
            "distractor_type": None,
            "n": 0,
            "seed": None,
            "split": "main",
            "backend": "mlx",
            "is_stub": False,
            "model_id": "official/Qwen3-8B",
            "prompt_sha256": "a" * 64,
            "raw_output": f"gold_q_{i:03d}",
            "extracted_answer": f"gold_q_{i:03d}",
            "valid": True,
            "seconds": 0.5,
            "tokens_per_second": 20.0,
            **hashes,
        }
        for i in range(5)
    ]
    oracle_file.write_text("".join(json.dumps(r) + "\n" for r in partial_rows), encoding="utf-8")

    # Re-run R2 (already complete -> skipped without any model load)
    FakeOfficialMLXBackend.instantiation_log = []
    res_skip = run_grid_mod.run_grid(ranks=["R2"], backend_name="mlx", repo_root=root)
    assert res_skip["stop_reason"] is None
    assert FakeOfficialMLXBackend.instantiation_log == []

    # Now run R1 (oracle resumes 7 missing rows, remaining 6 units run 12, Gate G4 triggers)
    FakeOfficialMLXBackend.instantiation_log = []
    res2 = run_grid_mod.run_grid(ranks=["R1"], backend_name="mlx", repo_root=root)
    assert res2["stop_reason"] == "gate_g4"
    assert FakeOfficialMLXBackend.instantiation_log == ["Qwen3-8B"]  # loaded once for R1

    with log_path.open("r", encoding="utf-8", newline="") as f:
        rows2 = list(csv.DictReader(f))
    # 1 from R2 first run + 1 skipped R2 + 7 R1 units = 9 rows
    assert len(rows2) == 9
    assert rows2[1]["unit_key"] == "Qwen3-8B__closed_book__none__n0__seednone__main"
    assert rows2[1]["status"] == "already_complete"
    assert rows2[1]["newly_written"] == "0"
    assert rows2[1]["resumed_skipped"] == "12"

    assert rows2[2]["unit_key"] == "Qwen3-8B__oracle__none__n0__seednone__main"
    assert rows2[2]["newly_written"] == "7"
    assert rows2[2]["resumed_skipped"] == "5"
    assert rows2[2]["completed_generations"] == "12"
    assert check_invariants(repo_root=root, run_env_check=True) == []


# ---------------------------------------------------------------------------
# 4. Tripwires (Invariants, Thermal/Throughput, Valid Rate & D13)
# ---------------------------------------------------------------------------


def test_tripwire_invariants_failure_stops_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_sandbox(tmp_path, n_questions=10)
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(mname),
    )
    monkeypatch.setattr(
        run_grid_mod,
        "check_invariants",
        lambda repo_root: ["tampered prereg hash mismatch"],
    )

    rc = run_grid_mod.main(["--ranks", "R1", "--repo-root", str(root)])
    assert rc == 3
    with (root / "results" / "mac_run_log.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1  # stopped after first unit
    assert rows[0]["status"] == "stopped_invariants"
    assert not (root / "results" / "r1_h1_verdict.md").exists()


def test_tripwire_thermal_tps_drop_and_mean_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pilot_tps = {
        ("Qwen3-8B", "oracle", None, 0): 10.0,
        ("Qwen3-8B", "rag", "hard_negative", 8): 2.0,
    }

    # Case A: TPS drops >30% below P6 pilot median (10.0 -> 6.5 < 7.0) -> stops after unit 1
    root_a = _build_sandbox(tmp_path / "case_a", n_questions=10, pilot_tps=pilot_tps)
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, seconds_per_gen=1.0, gen_tokens=6  # 6.0 tok/s < 7.0
        ),
    )
    res_a = run_grid_mod.run_grid(ranks=["R1"], backend_name="mlx", repo_root=root_a)
    assert res_a["stop_reason"] == "thermal"
    assert len(res_a["executed_units"]) == 1
    assert res_a["executed_units"][0]["status"] == "stopped_thermal"

    # Case B: mean seconds/gen > 6.5s -> stops after unit 1
    root_b = _build_sandbox(tmp_path / "case_b", n_questions=10, pilot_tps=pilot_tps)
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, seconds_per_gen=6.6, gen_tokens=60  # high tok/s, but 6.6s > 6.5s
        ),
    )
    res_b = run_grid_mod.run_grid(ranks=["R1"], backend_name="mlx", repo_root=root_b)
    assert res_b["stop_reason"] == "thermal"
    assert len(res_b["executed_units"]) == 1
    assert res_b["executed_units"][0]["status"] == "stopped_thermal"

    # Case C: exact boundary (7.0 tok/s = exactly 30% drop, 6.5s mean) does NOT stop
    root_c = _build_sandbox(tmp_path / "case_c", n_questions=10, pilot_tps=pilot_tps)
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, seconds_per_gen=1.0, gen_tokens=7  # exactly 7.0 tok/s
        ),
    )
    res_c = run_grid_mod.run_grid(
        unit_specs=["Qwen3-8B__oracle__none__n0__seednone__main"],
        backend_name="mlx",
        repo_root=root_c,
    )
    assert res_c["stop_reason"] is None
    assert res_c["executed_units"][0]["status"] == "ok"


def test_tripwire_structural_valid_rate_and_qwen3_4b_d13(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Qwen3-8B:
    #    - closed_book: 40% structural validity -> ignored (`ok`)
    #    - oracle: 50% strict (10/20 >10-word verbose answers) & 100% structural -> [INFO] diagnostic, NO halt (`ok`)
    #    - hard_seed0: 85.0% exact structural boundary (17/20 ok, 3 empty/refusal) -> NO halt (`ok`)
    #    - hard_seed1: 80.0% structural validity (4/20 empty/forbidden prefix) -> STOPS (`stopped_valid_rate`)!
    root = _build_sandbox(tmp_path / "q8b", n_questions=20)
    counter = {"n": 0}
    verbose_answer = " ".join(f"w{i}" for i in range(15))

    def q8b_answer(model: str, prompt: str) -> str:
        idx = counter["n"]
        counter["n"] += 1
        unit_idx = idx // 20
        q_idx = idx % 20
        if "Context:\n" not in prompt:
            return "I don't know" if q_idx < 12 else "yes"  # closed_book: 40% structural
        if "[Document 2]" not in prompt:
            return verbose_answer if q_idx < 10 else "yes"  # oracle: 50% strict, 100% structural
        if unit_idx == 2:
            # hard_seed0: 17/20 = 85.0% structural (boundary), plus 3 verbose (>10w) -> 70% strict
            if q_idx < 2:
                return "I don't know"
            if q_idx == 2:
                return ""
            if q_idx < 6:
                return verbose_answer
            return "yes"
        # hard_seed1: 4/20 structurally invalid (80.0% < 85.0%) -> halt!
        if q_idx < 2:
            return "Based on the passage, it is unclear"
        if q_idx < 4:
            return ""
        return "yes"

    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, answer_fn=q8b_answer, seconds_per_gen=0.5, gen_tokens=5
        ),
    )
    with caplog.at_level(logging.INFO, logger=run_grid_mod.__name__):
        res = run_grid_mod.run_grid(
            unit_specs=[
                "Qwen3-8B__closed_book__none__n0__seednone__main",
                "Qwen3-8B__oracle__none__n0__seednone__main",
                "Qwen3-8B__rag__hard_negative__n8__seed0__main",
                "Qwen3-8B__rag__hard_negative__n8__seed1__main",
                "Qwen3-8B__rag__hard_negative__n8__seed2__main",
            ],
            backend_name="mlx",
            repo_root=root,
        )

    assert res["stop_reason"] == "valid_rate"
    statuses = [(u["unit_key"], u["status"], u["valid_rate_pct"]) for u in res["executed_units"]]
    assert statuses[0] == ("Qwen3-8B__closed_book__none__n0__seednone__main", "ok", "40.00")
    assert statuses[1] == ("Qwen3-8B__oracle__none__n0__seednone__main", "ok", "50.00")
    assert statuses[2] == ("Qwen3-8B__rag__hard_negative__n8__seed0__main", "ok", "70.00")
    assert statuses[3] == ("Qwen3-8B__rag__hard_negative__n8__seed1__main", "stopped_valid_rate", "80.00")
    assert len(statuses) == 4  # halted before seed2

    info_msgs = [rec.message for rec in caplog.records if rec.levelno == logging.INFO]
    assert any("[VALID DIAGNOSTIC]" in m and "oracle" in m and "50.00%" in m for m in info_msgs)

    # 2. Llama-3.1-8B-Instruct (e.g., R3): halts when structural validity < 85.0%
    root_llama = _build_sandbox(tmp_path / "llama", n_questions=10)
    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname,
            answer_fn=lambda _m, p: ("" if ("for q_000?" in p or "for q_001?" in p) else "yes"),
            seconds_per_gen=0.4,
            gen_tokens=5,
        ),
    )
    res_llama = run_grid_mod.run_grid(
        unit_specs=[
            "Llama-3.1-8B-Instruct__oracle__none__n0__seednone__main",
            "Llama-3.1-8B-Instruct__rag__hard_negative__n8__seed0__main",
        ],
        backend_name="mlx",
        repo_root=root_llama,
    )
    assert res_llama["stop_reason"] == "valid_rate"
    assert len(res_llama["executed_units"]) == 1
    assert res_llama["executed_units"][0]["status"] == "stopped_valid_rate"

    # 3. Qwen3-4B (Decision D13): even at 50% structural validity across context units, logs without stopping!
    root_q4 = _build_sandbox(tmp_path / "q4b", n_questions=10)
    q4_queue = {
        "rank_order": ["R3"],
        "ranks": {
            "R3": {
                "units": [
                    "Qwen3-4B__oracle__none__n0__seednone__main",
                    "Qwen3-4B__rag__hard_negative__n8__seed0__main",
                ]
            }
        },
    }
    q4_qpath = root_q4 / "configs" / "q4_queue.yaml"
    q4_qpath.write_text(yaml.safe_dump(q4_queue), encoding="utf-8")

    q4_counter = {"n": 0}

    def q4_answer(model: str, prompt: str) -> str:
        idx = q4_counter["n"]
        q4_counter["n"] += 1
        return "I don't know" if (idx % 2 == 0) else "yes"  # 50% valid

    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, answer_fn=q4_answer, seconds_per_gen=0.4, gen_tokens=8
        ),
    )
    res_q4 = run_grid_mod.run_grid(
        ranks=["R3"], backend_name="mlx", queue_path=q4_qpath, repo_root=root_q4
    )
    assert res_q4["stop_reason"] is None
    assert len(res_q4["executed_units"]) == 2
    assert all(u["status"] == "ok" for u in res_q4["executed_units"])
    assert all(float(u["valid_rate_pct"]) == pytest.approx(50.0) for u in res_q4["executed_units"])


# ---------------------------------------------------------------------------
# 5. Gate G4 Automatic Evaluation & Stop + H1 Verdict Classes (i)-(v)
# ---------------------------------------------------------------------------


def test_gate_g4_runs_after_r1_and_stops_before_r2_r5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_sandbox(tmp_path, n_questions=40)

    def g4_answer(model: str, prompt: str) -> str:
        # Extract qid from "What is the answer for q_000?"
        marker = "What is the answer for "
        qid = prompt.split(marker, 1)[1].split("?", 1)[0]
        q_idx = int(qid.split("_")[1])
        # Oracle: 100% correct; Random n=8: 95% (q >= 2); Hard n=8: 75% (q >= 10)
        # -> hard_drop = 25 pts, random_drop = 5 pts, gap = 20 pts -> Class (i) H1 met
        if "[Document 2]" not in prompt:
            return f"gold_{qid}"
        if "Passage [1," in prompt:
            return f"gold_{qid}" if q_idx >= 10 else "wrong"
        return f"gold_{qid}" if q_idx >= 2 else "wrong"

    monkeypatch.setattr(
        run_grid_mod,
        "make_backend",
        lambda bname, mname, repo_root=REPO_ROOT: FakeOfficialMLXBackend(
            mname, answer_fn=g4_answer, seconds_per_gen=0.5, gen_tokens=8
        ),
    )

    res = run_grid_mod.run_grid(ranks=["R1", "R2", "R3"], backend_name="mlx", repo_root=root)
    assert res["stop_reason"] == "gate_g4"
    assert res["completed_ranks"] == ["R1"]
    assert len(res["executed_units"]) == 7
    assert not (root / "results" / "Qwen3-8B__closed_book__none__n0__seednone__main.jsonl").exists()

    verdict_path = root / "results" / "r1_h1_verdict.md"
    assert verdict_path.exists()
    text = verdict_path.read_text(encoding="utf-8")
    assert "H1 Met:** `YES`" in text
    assert "Decision Class:** `(i)`" in text
    assert "STOP for human review before running Ranks R2–R5" in text
    assert "Invalid Answer Cause Breakdown" in text
    assert ">10 words only" in text
    assert "Struct Valid %" in text
    assert check_invariants(repo_root=root, run_env_check=True) == []


def _write_r1_synthetic_results(
    root: Path,
    *,
    oracle_correct: Sequence[bool],
    hard_correct: Sequence[bool],
    random_correct: Sequence[bool],
) -> None:
    hashes = compute_study_hashes(repo_root=root, split="main")
    prereg = load_prereg(root / "configs" / "prereg.yaml")
    specs = r1_eval.build_r1_units(prereg)
    results_dir = root / "results"
    n_q = len(oracle_correct)

    for label, unit in specs:
        flags = (
            oracle_correct
            if label == "oracle"
            else (hard_correct if label.startswith("hard") else random_correct)
        )
        out_path = unit.output_path(results_dir)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(n_q):
            qid = f"q_{i:03d}"
            ans = f"gold_{qid}" if flags[i] else "wrong"
            lines.append(
                json.dumps(
                    {
                        "qid": qid,
                        "model": unit.model,
                        "condition": unit.condition,
                        "distractor_type": unit.distractor_type,
                        "n": unit.n,
                        "seed": unit.seed,
                        "split": "main",
                        "backend": "mlx",
                        "is_stub": False,
                        "extracted_answer": ans,
                        "raw_output": ans,
                        "valid": True,
                        "seconds": 1.0,
                        "tokens_per_second": 5.0,
                        **hashes,
                    }
                )
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("scenario", "expected_class", "expected_h1", "expected_substr"),
    [
        # (i) hard_drop = 10 pts, random_drop = 2 pts, gap = 8 pts -> H1 supported
        ("i", "(i)", True, "H1 supported"),
        # (ii) hard_drop = 10 pts, random_drop = 10 pts, gap = 0 pts -> volume/length effect
        ("ii", "(ii)", False, "volume/length effect"),
        # (iii) hard_drop = 1 pt (< 2 pts) -> robust or null
        ("iii", "(iii)", False, "robust or null"),
        # (iv) hard_drop = 3 pts, random_drop = -5 pts (CI < 0) -> random boost
        ("iv", "(iv)", False, "random-passage boost"),
        # (v) residual: hard_drop = 3.5 pts in [2.0, 5.0) with 95% CI > 0, random_drop = 1.0 pt
        ("v", "(v)", False, "H1 not supported; effect detectable but below practical threshold"),
    ],
)
def test_evaluate_r1_h1_all_five_decision_classes(
    tmp_path: Path,
    scenario: str,
    expected_class: str,
    expected_h1: bool,
    expected_substr: str,
) -> None:
    n_q = 200
    root = _build_sandbox(tmp_path / scenario, n_questions=n_q)

    oracle = [i < 160 for i in range(n_q)]  # 80.0%
    if scenario == "i":
        hard = [i < 140 for i in range(n_q)]  # 70.0% (drop 10)
        rand = [i < 156 for i in range(n_q)]  # 78.0% (drop 2 -> gap 8)
    elif scenario == "ii":
        hard = [i < 140 for i in range(n_q)]  # 70.0% (drop 10)
        rand = [i < 140 for i in range(n_q)]  # 70.0% (drop 10 -> gap 0)
    elif scenario == "iii":
        hard = [i < 158 for i in range(n_q)]  # 79.0% (drop 1)
        rand = [i < 159 for i in range(n_q)]  # 79.5% (drop 0.5)
    elif scenario == "iv":
        hard = [i < 154 for i in range(n_q)]  # 77.0% (drop 3)
        rand = [i < 170 for i in range(n_q)]  # 85.0% (drop -5, CI < 0)
    else:
        assert scenario == "v"
        hard = [i < 153 for i in range(n_q)]  # 76.5% (drop 3.5 pts, 7/200 -> 95% CI > 0)
        rand = [i < 158 for i in range(n_q)]  # 79.0% (drop 1.0 pt)

    _write_r1_synthetic_results(root, oracle_correct=oracle, hard_correct=hard, random_correct=rand)
    rc = r1_eval.main(["--repo-root", str(root)])
    assert rc == 0

    verdict_path = root / "results" / "r1_h1_verdict.md"
    text = verdict_path.read_text(encoding="utf-8")
    assert f"Decision Class:** `{expected_class}`" in text
    assert f"H1 Met:** `{'YES' if expected_h1 else 'NO'}`" in text
    assert expected_substr in text

    # Append-only guard: second call refuses overwrite
    assert r1_eval.main(["--repo-root", str(root)]) == 2


def test_evaluate_r1_h1_rejects_missing_or_corrupt_files(tmp_path: Path) -> None:
    root = _build_sandbox(tmp_path, n_questions=20)
    oracle = [True] * 20
    _write_r1_synthetic_results(root, oracle_correct=oracle, hard_correct=oracle, random_correct=oracle)

    # Corrupt manifest_hash in one R1 file
    target = root / "results" / "Qwen3-8B__rag__hard_negative__n8__seed2__main.jsonl"
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[0]["manifest_hash"] = "deadbeef"
    target.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    with pytest.raises(r1_eval.R1EvaluationError, match="manifest_hash"):
        r1_eval.evaluate_r1_h1(root / "results", root / "data" / "frozen" / "main.json", repo_root=root)

    # Restore valid row but drop 1 question -> missing frozen main question error
    hashes = compute_study_hashes(repo_root=root, split="main")
    rows[0]["manifest_hash"] = hashes["manifest_hash"]
    target.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]), encoding="utf-8")
    with pytest.raises(r1_eval.R1EvaluationError, match="missing 1 frozen main questions"):
        r1_eval.evaluate_r1_h1(root / "results", root / "data" / "frozen" / "main.json", repo_root=root)


def test_evaluate_r1_h1_reports_over10_word_and_structural_breakdown(tmp_path: Path) -> None:
    root = _build_sandbox(tmp_path, n_questions=20)
    hashes = compute_study_hashes(repo_root=root, split="main")
    prereg = load_prereg(root / "configs" / "prereg.yaml")
    specs = r1_eval.build_r1_units(prereg)
    verbose = " ".join(f"tok{j}" for j in range(12))

    for label, unit in specs:
        out_path = unit.output_path(root / "results")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(20):
            qid = f"q_{i:03d}"
            if label == "hard_seed0" and i < 2:
                ans, valid = verbose, False  # >10 words only
            elif label == "hard_seed0" and i == 2:
                ans, valid = "I don't know", False  # prefix only
            elif label == "hard_seed0" and i == 3:
                ans, valid = "", False  # empty
            else:
                ans, valid = f"gold_{qid}", True
            lines.append(
                json.dumps(
                    {
                        "qid": qid,
                        "model": unit.model,
                        "condition": unit.condition,
                        "distractor_type": unit.distractor_type,
                        "n": unit.n,
                        "seed": unit.seed,
                        "split": "main",
                        "backend": "mlx",
                        "is_stub": False,
                        "extracted_answer": ans,
                        "raw_output": ans,
                        "valid": valid,
                        "seconds": 1.0,
                        "tokens_per_second": 5.0,
                        **hashes,
                    }
                )
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ev = r1_eval.evaluate_r1_h1(
        root / "results", root / "data" / "frozen" / "main.json", repo_root=root, n_resamples=200
    )
    seed0_summary = next(u for u in ev["unit_summaries"] if u["label"] == "hard_seed0")
    assert seed0_summary["valid_pct"] == pytest.approx(80.0)
    assert seed0_summary["struct_valid_pct"] == pytest.approx(90.0)
    assert seed0_summary["invalid_breakdown"]["length_only"] == 2
    assert seed0_summary["invalid_breakdown"]["prefix_only"] == 1
    assert seed0_summary["invalid_breakdown"]["empty"] == 1

    report = r1_eval.render_r1_verdict_report(ev, repo_root=root)
    assert "Pooled structural validity rate (ignoring `>10 words` cap): **138/140 (98.57%)**" in report
    assert "| `Qwen3-8B__rag__hard_negative__n8__seed0__main` | 4 | 2 | 1 | 1 | 0 | 0 |" in report
