.PHONY: check_env invariants test build_inputs pilot grid figures

define CHECK_RAG_ENV
	@if [ "$${CONDA_DEFAULT_ENV}" != "rag" ]; then \
		echo "ERROR: Conda environment 'rag' is not active (CONDA_DEFAULT_ENV='$${CONDA_DEFAULT_ENV}'). Please run: conda activate rag" >&2; \
		exit 1; \
	fi
endef

PILOT_UNITS := \
	Qwen3-8B__closed_book__none__n0__seednone__pilot \
	Qwen3-8B__oracle__none__n0__seednone__pilot \
	Qwen3-8B__rag__hard_negative__n8__seed0__pilot \
	Qwen3-8B__rag__random_length_matched__n8__seed0__pilot \
	Qwen3-4B__closed_book__none__n0__seednone__pilot \
	Qwen3-4B__oracle__none__n0__seednone__pilot \
	Qwen3-4B__rag__hard_negative__n8__seed0__pilot \
	Qwen3-4B__rag__random_length_matched__n8__seed0__pilot \
	Llama-3.1-8B-Instruct__closed_book__none__n0__seednone__pilot \
	Llama-3.1-8B-Instruct__oracle__none__n0__seednone__pilot \
	Llama-3.1-8B-Instruct__rag__hard_negative__n8__seed0__pilot \
	Llama-3.1-8B-Instruct__rag__random_length_matched__n8__seed0__pilot

check_env:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 python scripts/check_env.py

invariants:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 python scripts/check_invariants.py

test:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 pytest -v tests/

# Deterministic input construction pipeline (requires data/raw/dev-v2.0.json and local tokenizers/models;
# note: data/frozen/ is read-only and locked under tag prereg-v1 in the committed repository).
build_inputs:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 python scripts/make_sampling_frame.py
	HF_HUB_OFFLINE=1 python scripts/retrieve_hard_candidates.py
	HF_HUB_OFFLINE=1 python scripts/build_inputs.py
	HF_HUB_OFFLINE=1 python scripts/freeze_inputs.py

# 50-question pilot across 3 models x 4 units (600 generations) + model acceptance evaluation.
pilot:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 python scripts/run_units.py --backend mlx --units $(PILOT_UNITS)
	HF_HUB_OFFLINE=1 python scripts/evaluate_pilot.py

# 78-unit (39,000-generation) main experiment grid in pre-registered value order R1 -> R5.
# Note: R1 stops automatically at Gate G4 after writing results/r1_h1_verdict.md; re-invoking
# resumes or runs R2 -> R5 (--ranks R2 R3 R4 R5) skipping already-completed units.
grid:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 python scripts/run_grid.py --ranks R1 R2 R3 R4 R5

# Regenerate all statistical tables, flipped-item reviews, and Figures 1-4 under results/analysis/.
figures:
	$(CHECK_RAG_ENV)
	HF_HUB_OFFLINE=1 python scripts/run_analysis.py
