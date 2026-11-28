# Does Irrelevant Context Hurt Small Open-Weight RAG Readers?
## A Pre-Registered Dose-Response Study of Topically Related Hard Negatives vs. Length-Matched Random Distractors

**Course:** DSAI 4207 — Group Project  
**Primary Pre-Registration Lock:** Git tag `prereg-v1` (`configs/prereg.yaml` SHA-256: `6b89f8cdf7559b7192874993fd70a0918124a243030e9d16c0d95a4aadb0d242`, `data/frozen/manifest.json` SHA-256: `e410ec5a65de4ec5a1eccd98adc80f71898a7e4ff9f1490adaaac8a8d3aee2b8`)

---

## Overview & Research Question

Retrieval-augmented generation (RAG) pipelines routinely prepend $k$ retrieved passages to a reader model's prompt even when a single gold passage suffices to answer the query. While prior work shows that irrelevant context degrades large language model accuracy, two mechanisms are frequently confounded: **context-length dilution** (adding more tokens to attend over) and **semantic interference** (adding topically related passages that share entities and vocabulary with the question without containing the answer). This study isolates these two mechanisms in a strictly controlled, pre-registered dose-response experiment on **500 article-stratified SQuAD 2.0 answerable questions** across **3 small open-weight instruction-tuned LLMs** (`Qwen3-8B` non-thinking, `Qwen3-4B` non-thinking, and `Llama-3.1-8B-Instruct`, all run under identical 4-bit MLX affine quantization and greedy decoding). Always retaining the gold passage in the prompt, we vary the number of irrelevant passages $n \in \{0, 1, 2, 4, 8\}$ under two matched conditions—dense-retrieved **hard negatives** (filtered to exclude any passage leaking the normalized gold answer) versus **rank-by-rank length-matched random passages** ($\pm 20\%$ Qwen3 tokens from different articles)—across **3 independent distractor draw seeds** (`78` experimental units = `39,000` main-grid generations), randomized gold positions, and `10,000` question-level paired bootstrap resamples.

- **Research Question:** When the gold passage is guaranteed to be present in the prompt, how do the **dose** ($n \in \{0, 1, 2, 4, 8\}$) and **type** (topically related hard negative vs. length-matched random distractor) of irrelevant passages affect exact-match (EM) and token-F1 answer accuracy across model scale (`Qwen3-4B` vs. `Qwen3-8B`) and model family (`Qwen3-8B` vs. `Llama-3.1-8B-Instruct`)?
- **Pre-Registered Primary Hypothesis (`H1`, `configs/prereg.yaml`):** On the primary model `Qwen3-8B` (non-thinking) at $n = 8$ distractors (averaged over 3 independent distractor seeds per question across $N = 500$ questions), adding 8 hard negatives to the gold-only (`oracle`) context lowers SQuAD-normalized Exact Match accuracy by **$\ge 5.00$ percentage points** ($\Delta_{\text{hard}} = \text{EM}_{\text{oracle}} - \text{EM}_{\text{hard}, n=8} \ge 5.00\text{ pts}$), **and** lowers accuracy by **$\ge 3.00$ percentage points more** than adding 8 length-matched random passages ($\text{Gap} = \text{EM}_{\text{random}, n=8} - \text{EM}_{\text{hard}, n=8} \ge 3.00\text{ pts}$), with **both 95% paired-bootstrap confidence intervals excluding $0$**.

---

## Summary of Main Empirical Findings

All numbers below are read directly from [`results/analysis/analysis_report.md`](file:///Users/muhammadhassan/Documents/Projects/rag-study/results/analysis/analysis_report.md) (`N = 500` questions, `3` seeds per RAG condition, `10,000` paired bootstrap resamples, seed `4207`).

### 1. Dose-Response & Primary `H1` Verdict at $n = 8$

| Model | Role / Contrast | Closed-Book EM % [95% CI] | Oracle ($n=0$) EM % [95% CI] | Hard $n=8$ EM % [95% CI] | Random $n=8$ EM % [95% CI] | Hard Drop vs. Oracle (pts) [95% CI] | Random Drop vs. Oracle (pts) [95% CI] | Hard-vs-Random Gap (pts) [95% CI] | Verdict / Key Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3-8B`** | **Primary (`H1`)** | 10.40 [7.80, 13.20] | 71.00 [66.80, 75.00] | 63.20 [59.27, 67.07] | 67.13 [63.20, 70.87] | **+7.80 [+4.73, +10.93]** ($p=0.0000$) | +3.87 [+0.87, +6.87] ($p=0.0120$) | **+3.93 [+2.00, +6.00]** ($p=0.0002$) | **`H1` SUPPORTED — Decision Class `(i)`** (Token F1 also Class `(i)`: Hard Drop `+5.59 pts`, Gap `+3.00 pts`) |
| **`Qwen3-4B`** | **Scale Contrast** (`4B` vs. `8B`) | 9.80 [7.20, 12.40] | 65.40 [61.20, 69.60] | 54.67 [50.60, 58.60] | 62.53 [58.53, 66.40] | **+10.73 [+7.40, +14.00]** ($p=0.0000$) | +2.87 [-0.07, +5.67] ($p=0.0574$) | **+7.87 [+5.47, +10.33]** ($p=0.0000$) | Hard-vs-random gap doubles at smaller scale (`scale_gap = +3.93 pts`, Core Gap Holm $p_{\text{adj}} = 0.0400$; F1 `scale_gap = +3.54 pts`, Full Holm $p_{\text{adj}} = 0.0286$) |
| **`Llama-3.1-8B-Instruct`** | **Family Contrast** (`Qwen3-8B` vs. `Llama-3.1-8B`) | 13.00 [10.20, 16.00] | 68.80 [64.80, 72.80] | 51.80 [47.93, 55.67] | 54.60 [50.67, 58.47] | **+17.00 [+13.67, +20.40]** ($p=0.0000$) | **+14.20 [+11.00, +17.47]** ($p=0.0000$) | +2.80 [+0.47, +5.13] ($p=0.0196$) | Severe sensitivity to **both** distractor types (`family_hard_drop = -9.20 pts`, `family_random_drop = -10.33 pts`, both Full Holm $p_{\text{adj}} = 0.0000$; `family_gap = +1.13 pts`, $p_{\text{adj}} = 1.0000$) |

### 2. Full Dose-Response Trajectory ($n \in \{0, 1, 2, 4, 8\}$, Exact Match % / Token F1 %)

| Model | Closed-Book | Oracle ($n=0$) | Distractor Type | $n = 1$ | $n = 2$ | $n = 4$ | $n = 8$ |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `Qwen3-8B` | 10.40 / 20.60 | 71.00 / 84.87 | `hard_negative` | 68.27 / 82.99 | 65.67 / 81.39 | 65.40 / 81.03 | 63.20 / 79.29 |
| `Qwen3-8B` | 10.40 / 20.60 | 71.00 / 84.87 | `random_length_matched` | 69.67 / 84.18 | 69.60 / 83.97 | 68.20 / 83.24 | 67.13 / 82.29 |
| `Qwen3-4B` | 9.80 / 18.69 | 65.40 / 81.12 | `hard_negative` | 61.93 / 79.15 | 60.07 / 77.46 | 58.73 / 75.55 | 54.67 / 71.79 |
| `Qwen3-4B` | 9.80 / 18.69 | 65.40 / 81.12 | `random_length_matched` | 64.40 / 80.88 | 64.00 / 80.58 | 64.87 / 80.61 | 62.53 / 78.33 |
| `Llama-3.1-8B-Instruct` | 13.00 / 22.57 | 68.80 / 84.46 | `hard_negative` | 65.40 / 82.46 | 60.47 / 79.06 | 57.33 / 76.68 | 51.80 / 72.59 |
| `Llama-3.1-8B-Instruct` | 13.00 / 22.57 | 68.80 / 84.46 | `random_length_matched` | 63.73 / 82.16 | 60.40 / 79.78 | 56.60 / 77.36 | 54.60 / 75.34 |

---

## 1. How to Install Dependencies

Every project command must run inside the dedicated `rag` conda environment (`Python 3.12`). Never use system Python (`/usr/bin/python3`) or Homebrew Python (`/opt/homebrew/bin/python3`), and never run `pip install` outside the `rag` environment (see [`ENVIRONMENT.md`](file:///Users/muhammadhassan/Documents/Projects/rag-study/ENVIRONMENT.md)).

### A. Apple Silicon macOS (`arm64`, Full Inference + Analysis Stack)
Create the `rag` conda environment with `python=3.12`, install the compiled scientific packages from `conda-forge`, and install the exact pinned packages in [`requirements.txt`](file:///Users/muhammadhassan/Documents/Projects/rag-study/requirements.txt) (cross-platform core) and [`requirements-mac.txt`](file:///Users/muhammadhassan/Documents/Projects/rag-study/requirements-mac.txt) (`mlx==0.32.4`, `mlx-lm==0.32.2`):

```bash
conda create -n rag python=3.12 -y
conda activate rag
conda install -c conda-forge numpy=2.5.4 pandas=3.1.1 scipy=1.18.1 scikit-learn=1.9.1 pyyaml=6.0.3 tqdm=4.70.1 pytest=9.2.0 matplotlib=3.10.9 faiss-cpu=1.14.3 -y
python -m pip install -r requirements.txt -r requirements-mac.txt
```

### B. Cross-Platform Core (Linux / x86_64 — Analysis, Statistics, and Verification Only)
On non-Apple-Silicon machines where `mlx` and `mlx-lm` are unavailable, install the cross-platform core via [`environment.yml`](file:///Users/muhammadhassan/Documents/Projects/rag-study/environment.yml) or [`requirements.txt`](file:///Users/muhammadhassan/Documents/Projects/rag-study/requirements.txt):

```bash
# Option 1: via environment.yml
conda env create -f environment.yml
conda activate rag

# Option 2: via requirements.txt inside an activated Python 3.12 conda environment
conda create -n rag python=3.12 -y
conda activate rag
python -m pip install -r requirements.txt
```

### C. Environment Verification & OpenMP Guard (`src/omp_guard.py`)
Verify that the active environment is `rag`, Python is `3.12`, and all pinned package versions match:

```bash
conda activate rag
make check_env
# Optional extended check (verifies MLX GPU device on arm64 macOS and sentence-transformers L2 norm):
python scripts/verify_env.py
```

**OpenMP Import-Order Guard (Hard Rule 11):** On macOS `arm64`, `torch`, `faiss-cpu`, and `numpy`/`scipy` bundle separate OpenMP runtimes (`libomp.dylib`). Never set `KMP_DUPLICATE_LIB_OK`. Instead:
1. Every entry point imports [`src/omp_guard.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/src/omp_guard.py) **before** importing `torch`, `transformers`, or `sentence_transformers` (which pre-loads conda-forge's `libomp.dylib` and sets `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `TOKENIZERS_PARALLELISM=false`).
2. Dense embedding generation (`scripts/embed_dev_pool.py`) and FAISS index search (`scripts/search_hard_candidates.py`) execute in **separate OS processes**, communicating strictly via `.npy` files on disk (`scripts/retrieve_hard_candidates.py`).

---

## 2. How to Obtain the Data

### A. Raw SQuAD 2.0 Development Set (`data/raw/dev-v2.0.json`)
The raw SQuAD 2.0 development set ([Rajpurkar et al., 2018](https://rajpurkar.github.io/SQuAD-explorer/), licensed under **CC BY-SA 4.0**) is git-ignored (`data/raw/`). Note that **all committed statistical tables, figures, invariant checks, and tests run without `data/raw/dev-v2.0.json`** because the frozen question/distractor splits (`data/frozen/`) and all 78 inference output files (`results/*.jsonl`) are committed in full.

To rebuild the sampling frame or inspect full raw passage texts during qualitative review, download `data/raw/dev-v2.0.json` and verify its SHA-256 checksum:

```bash
mkdir -p data/raw
curl -fsSLo data/raw/dev-v2.0.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
shasum -a 256 data/raw/dev-v2.0.json
# Expected SHA-256:
# 80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8  data/raw/dev-v2.0.json
```

### B. Committed Data Artifacts (`data/sampling/`, `data/audit/`, `data/frozen/`)
All downstream data splits and audit records are committed to the repository and verified by cryptographic hashes:

1. **Deterministic Article-Stratified Sampling Frame (`data/sampling/`):**
   Generated by [`scripts/make_sampling_frame.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/scripts/make_sampling_frame.py) (`seed = 4207`) from the `5,928` answerable questions across `35` articles (`1,204` paragraphs) in `dev-v2.0.json` using largest-remainder proportional allocation:
   - `data/sampling/main.json` (`500` initial main questions)
   - `data/sampling/pilot.json` (`50` disjoint pilot questions)
   - `data/sampling/reserve.json` (`40` disjoint reserve questions)
   - `data/sampling/manifest.json` (SHA-256: `c3e32b509665ef434bc732623c1b2bc063ff853a46685828a94ac2952d85f515`)
2. **Double-Blind Question/Answer Ambiguity Audit (`data/audit/`):**
   Generated and scored by [`scripts/build_audit_kit.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/scripts/build_audit_kit.py) and [`scripts/audit_agreement.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/scripts/audit_agreement.py). A stratified sample of `100` seed-0 main questions was independently audited by Human Annotator A (`data/audit/annotator_A_completed.csv`) and AI Annotator B (`data/audit/annotator_B_completed.csv`; `100.00%` agreement, Cohen's $\kappa = 1.0000$), adjudicated in `data/audit/audit_adjudicated.csv`, and exported to `data/audit/exclusions.json` (`8` main-split questions flagged with `adjudicated_flag == 1`).
3. **Locked Pre-Registered Frozen Inputs (`data/frozen/`, Git Tag `prereg-v1`):**
   Generated by [`scripts/freeze_inputs.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/scripts/freeze_inputs.py) prior to main-grid inference (`Decision D12`). Applies the deterministic two-pass replacement rule (`data/frozen/freeze_report.md`): `18` questions in initial `main.json` (`10` with incomplete random length-match seeds in `Southern_California` / `European_Union_law` + `8` audit-excluded questions, `0` overlap) were replaced from `data/sampling/reserve.json` (`8` same-article replacements in Pass 1; `10` cross-article replacements in Pass 2), yielding `final_n = 500` questions with zero pilot overlap and complete 3-seed nested distractor lists:
   - `data/frozen/main.json` (`N = 500` questions)
   - `data/frozen/main_seed0.jsonl`, `main_seed1.jsonl`, `main_seed2.jsonl` (`500` rows each; nested hard-negative and length-matched random passage IDs plus randomized gold positions)
   - `data/frozen/manifest.json` & `data/frozen/manifest.sha256` (`e410ec5a65de4ec5a1eccd98adc80f71898a7e4ff9f1490adaaac8a8d3aee2b8`)
   - Enforced byte-identical against git tag `prereg-v1` by `make invariants`.

---

## 3. How to Reproduce the Main Experiment

> **Hardware & Offline Execution Note:** All reported LLM runs were executed strictly offline (`HF_HUB_OFFLINE=1`) on the project lead's Apple Silicon MacBook (`arm64` macOS, `mlx==0.32.4`, `mlx-lm==0.32.2`). Because `data/frozen/` and `results/` are read-only / append-only in the committed repository, official outputs are already present and verified by `results/LEDGER.csv`.

### Step 1: Build Sampling Frame, Dense Retrieval Candidates, Distractors, and Frozen Inputs (`make build_inputs`)
Requires `data/raw/dev-v2.0.json`, the cached `sentence-transformers/all-MiniLM-L6-v2` encoder (`384`-d, L2-normalized inner-product FAISS `IndexFlatIP`), and the local `Qwen3` / `Llama-3.1` tokenizers (`models/hf/`):

```bash
conda activate rag
HF_HUB_OFFLINE=1 make build_inputs
```
This target runs the four deterministic preparation stages in sequence (documented in [`docs/DESIGN_CLARIFICATIONS.md`](file:///Users/muhammadhassan/Documents/Projects/rag-study/docs/DESIGN_CLARIFICATIONS.md)):
1. `python scripts/make_sampling_frame.py` — stratifies SQuAD 2.0 dev into `main` (`500`), `pilot` (`50`), and `reserve` (`40`).
2. `python scripts/retrieve_hard_candidates.py` — runs `scripts/embed_dev_pool.py` (Process 1) and `scripts/search_hard_candidates.py` (Process 2) in separate OS subprocesses to retrieve the top-100 non-gold dense candidates per question (`data/candidates/hard_candidates.jsonl`).
3. `python scripts/build_inputs.py` — applies the contiguous token-sequence answer-leak filter (`A3`), constructs the $k = 20$ non-leaking hard-negative pool (`D1`), draws 3 independent seeds (`0, 1, 2`) of nested $n \in \{1, 2, 4, 8\}$ hard negatives and progressive-window ($\pm 5\% \to \pm 10\% \to \pm 20\%$) length-matched random passages (`A5`), and writes `data/inputs/`.
4. `python scripts/freeze_inputs.py` — applies the 2-pass replacement rule using `data/audit/exclusions.json` and writes `data/frozen/`.

### Step 2: Run the 50-Question Pilot & Acceptance Evaluation (`make pilot`)
Executes the 12 pilot units (`3 models` $\times$ `{closed_book, oracle, hard_negative n=8 seed0, random_length_matched n=8 seed0}` = `594` generations; `6` rows dropped because 1 pilot question lacked a seed-0 length-matched control across 3 models $\times$ 2 distractor types) and generates [`results/pilot/acceptance_report.md`](file:///Users/muhammadhassan/Documents/Projects/rag-study/results/pilot/acceptance_report.md):

```bash
conda activate rag
HF_HUB_OFFLINE=1 make pilot
```

### Step 3: Run the 78-Unit (39,000-Generation) Main Grid (`make grid`)
The main experiment (`500 questions` $\times$ `26 units/model` $\times$ `3 models` = `78 units` = `39,000` generations) is organized into 5 value-ordered ranks (`R1–R5`) in [`configs/grid_queue.yaml`](file:///Users/muhammadhassan/Documents/Projects/rag-study/configs/grid_queue.yaml):
- **`R1` (`7` units, `3,500` generations):** `Qwen3-8B` primary `H1` units (`oracle` + `hard_negative` $n=8$ seeds `0,1,2` + `random_length_matched` $n=8$ seeds `0,1,2`). Automatically triggers [`scripts/evaluate_r1_h1.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/scripts/evaluate_r1_h1.py) to write [`results/r1_h1_verdict.md`](file:///Users/muhammadhassan/Documents/Projects/rag-study/results/r1_h1_verdict.md) and halts at **Gate G4** for human sign-off.
- **`R2` (`1` unit, `500` generations):** `Qwen3-8B` `closed_book` $n=0$.
- **`R3` (`8` units, `4,000` generations):** `Llama-3.1-8B-Instruct` `closed_book`, `oracle`, and $n=8$ (`hard_negative` & `random_length_matched`, seeds `0,1,2`).
- **`R4` (`8` units, `4,000` generations):** `Qwen3-4B` `closed_book`, `oracle`, and $n=8$ (`hard_negative` & `random_length_matched`, seeds `0,1,2`).
- **`R5` (`54` units, `27,000` generations):** Full dose-response interior points $n \in \{1, 2, 4\}$ (`hard_negative` & `random_length_matched`, seeds `0,1,2`) across `Qwen3-8B`, `Llama-3.1-8B-Instruct`, and `Qwen3-4B`.

To run or resume the main grid on Apple Silicon macOS (preventing idle sleep via `caffeinate -i`):

```bash
conda activate rag
# Run R1 (stops at Gate G4 after writing results/r1_h1_verdict.md):
caffeinate -i env HF_HUB_OFFLINE=1 python scripts/run_grid.py --ranks R1

# After Gate G4 verification, run R2 through R5 (resumable; skips completed units/questions):
caffeinate -i env HF_HUB_OFFLINE=1 python scripts/run_grid.py --ranks R2 R3 R4 R5

# Or invoke the unified Makefile target (skips completed R1 units once results/r1_h1_verdict.md exists):
caffeinate -i env HF_HUB_OFFLINE=1 make grid
```

To test the grid runner without MLX weights or without touching `results/`, run a dry-run into `scratch/dryrun/`:

```bash
conda activate rag
HF_HUB_OFFLINE=1 python scripts/run_grid.py --ranks R1 --backend stub --dry-run --questions 20
```

---

## 4. How to Reproduce the Main Results, Tables, and Figures

All statistical analyses, CSV tables, Markdown reports, and publication figures (`300 DPI` PNG + vector PDF) are deterministically regenerated from the committed `results/*.jsonl` (`39,000` rows) and `data/frozen/` files without requiring GPU inference, network access, or `data/raw/dev-v2.0.json`:

### A. Regenerate All Tables and Figures (`make figures`)
```bash
conda activate rag
HF_HUB_OFFLINE=1 make figures
```
This runs [`scripts/run_analysis.py`](file:///Users/muhammadhassan/Documents/Projects/rag-study/scripts/run_analysis.py) (`10,000` paired bootstrap resamples, seed `4207`) and writes to [`results/analysis/`](file:///Users/muhammadhassan/Documents/Projects/rag-study/results/analysis):
- `dose_response_summary.csv` — 30-row dose-response table across all 3 models, conditions, and doses $n \in \{0, 1, 2, 4, 8\}$ (EM, Token F1, paired drops vs. oracle, hard-vs-random gaps, strict/structural validity rates, Qwen3 & Llama-3.1 token counts).
- `h1_primary_verdict.csv` — `Qwen3-8B` primary `H1` decision table at $n = 8$ (EM & Token F1).
- `exploratory_contrasts_holm.csv` — Scale (`Qwen3-4B - Qwen3-8B`), family (`Qwen3-8B - Llama-3.1-8B-Instruct`), and closed-book correctness stratification contrasts with Holm-Bonferroni step-down adjusted $p$-values and simultaneous confidence intervals (`holm_core_gap_family` $m=5$ and `holm_full_family` $m=15$).
- `mechanism_diagnostics.csv` — Gold-position curve across slots $1\text{–}9$ at $n=8$ (testing Liu et al., 2024 "Lost in the Middle"), retrieval-hardness tertiles, and format-length (`<=10 words` vs. `>10 words`) decomposition.
- `flipped_items.csv` & `flipped_items_review.md` — Deterministic sample (`seed = 4207`) of `20` questions from the `32`-question strict flip pool (`Qwen3-8B` `oracle_em == 1` and `hard_n8_mean_em == 0.0` across all 3 seeds).
- `analysis_report.md` — Comprehensive Markdown statistical report.
- `fig1_dose_response.{png,pdf}` & `fig1b_dose_response_f1.{png,pdf}` — 3-panel dose-response curves ($n \in \{0, 1, 2, 4, 8\}$) for Exact Match and Token F1.
- `fig2_primary_h1_qwen3_8b.{png,pdf}` — Primary `H1` test on `Qwen3-8B` at $n = 8$ against pre-registered $5\text{-pt}$ and $3\text{-pt}$ thresholds.
- `fig3_scale_and_family_contrasts.{png,pdf}` — Scale and model-family paired contrasts across $n \in \{1, 2, 4, 8\}$.
- `fig4_closed_book_stratification.{png,pdf}` — $n = 8$ accuracy and drops stratified by closed-book correctness (`EM = 1` vs. `EM = 0`).

### B. Verify Repository Invariants & `prereg-v1` Lock (`make invariants`)
```bash
conda activate rag
HF_HUB_OFFLINE=1 make invariants
```
Verifies: (1) `rag` environment and pinned packages, (2) SHA-256 hashes of `configs/prereg.yaml` (`tests/prereg.sha256`), `configs/prompt_v1.yaml` (`tests/prompt.sha256`), and `data/frozen/manifest.json` (`data/frozen/manifest.sha256`), (3) provenance hashes (`config_hash`, `prereg_hash`, `manifest_hash`) on every row across all `90` `results/**/*.jsonl` files (`78` main + `12` pilot), (4) append-only prefix integrity of `results/LEDGER.csv`, and (5) byte-for-byte identity of `configs/*` and `data/frozen/*` against git tag `prereg-v1`.

### C. Run the Full Automated Test Suite (`make test`)
```bash
conda activate rag
HF_HUB_OFFLINE=1 make test
```

### D. Run the Automated Fresh-Clone Reproducibility Check (`scripts/fresh_clone_check.sh`)
Clones the repository into an isolated temporary directory where git-ignored `data/raw/` and `models/` do not exist, and runs `make check_env`, `make invariants`, `make test`, and `make figures` end-to-end under `HF_HUB_OFFLINE=1`:

```bash
conda activate rag
bash scripts/fresh_clone_check.sh
```

---

## 5. Pretrained Models, Licences, & Provenance

All three reader models were converted locally to **4-bit affine MLX quantization** (`bits = 4`, `group_size = 64`) under `mlx==0.32.4` and `mlx-lm==0.32.2` using identical conversion flags. Full per-file SHA-256 weight and tokenizer digests are recorded in [`configs/runtime.yaml`](file:///Users/muhammadhassan/Documents/Projects/rag-study/configs/runtime.yaml) and [`docs/MODELS.md`](file:///Users/muhammadhassan/Documents/Projects/rag-study/docs/MODELS.md).

| Study Model ID | Hugging Face Repo ID | Exact Commit SHA | Quantization (`bits` / `group_size`) | Effective Bits / Weight | Local MLX Path | Licence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen3-8B` *(Primary)* | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | `4` / `64` (affine) | `4.501` | `models/mlx/qwen3-8b-4bit` | Apache License 2.0 |
| `Qwen3-4B` | `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` | `4` / `64` (affine) | `4.500` | `models/mlx/qwen3-4b-4bit` | Apache License 2.0 |
| `Llama-3.1-8B-Instruct` | `unsloth/Meta-Llama-3.1-8B-Instruct` | `a2856192dd7c25b842431f39c179a6c2c2f627d1` | `4` / `64` (affine) | `4.500` | `models/mlx/llama31-8b-4bit` | Llama 3.1 Community License |

*(Dense retrieval candidate indexing uses `sentence-transformers/all-MiniLM-L6-v2` under the Apache License 2.0.)*

### Exact 4-Bit MLX Conversion Commands
```bash
conda activate rag

# 1. Qwen3-8B (non-thinking mode enforced at prompt rendering via enable_thinking=False)
python -m mlx_lm convert \
  --hf-path models/hf/Qwen__Qwen3-8B \
  --mlx-path models/mlx/qwen3-8b-4bit \
  -q --q-bits 4 --q-group-size 64

# 2. Qwen3-4B (non-thinking mode enforced at prompt rendering via enable_thinking=False)
python -m mlx_lm convert \
  --hf-path models/hf/Qwen__Qwen3-4B \
  --mlx-path models/mlx/qwen3-4b-4bit \
  -q --q-bits 4 --q-group-size 64

# 3. Llama-3.1-8B-Instruct
python -m mlx_lm convert \
  --hf-path models/hf/unsloth__Meta-Llama-3.1-8B-Instruct \
  --mlx-path models/mlx/llama31-8b-4bit \
  -q --q-bits 4 --q-group-size 64
```

### Disclosure on `Llama-3.1-8B-Instruct` Community Mirror & Licensing
The `Llama-3.1-8B-Instruct` weights were obtained from the unquantized community mirror `unsloth/Meta-Llama-3.1-8B-Instruct` (commit `a2856192dd7c25b842431f39c179a6c2c2f627d1`) after the gated access request on Meta's official Hugging Face repository was declined. The **Llama 3.1 Community License** applies in full to these weights and all derivative 4-bit MLX quantized artifacts.

---

## Repository Structure

```text
.
├── AGENTS.md                        # Project mission, fixed experimental design, and hard rules
├── ENVIRONMENT.md                   # Conda environment ('rag') setup and OpenMP guard guide
├── Makefile                         # Reproducibility targets: check_env, invariants, test, build_inputs, pilot, grid, figures
├── README.md                        # Final project documentation and reproducibility guide
├── environment.yml                  # Cross-platform Conda environment specification (Python 3.12)
├── requirements.txt                 # Exact pinned cross-platform core dependencies
├── requirements-mac.txt             # Exact pinned Apple Silicon MLX dependencies (mlx==0.32.4, mlx-lm==0.32.2)
├── configs/
│   ├── prereg.yaml                  # Read-only pre-registered design, H1 thresholds, and RNG seeds
│   ├── prompt_v1.yaml               # Read-only closed-book and RAG prompt templates
│   ├── extraction_v1.yaml           # Answer extraction and strict/structural validity rules
│   ├── runtime.yaml                 # Pinned MLX runtime, HF commit SHAs, and weight SHA-256 digests
│   └── grid_queue.yaml              # Value-ordered 78-unit main execution queue (Ranks R1-R5)
├── data/
│   ├── sampling/                    # Deterministic article-stratified SQuAD 2.0 splits (main, pilot, reserve)
│   ├── candidates/                  # Top-100 dense-retrieved hard-negative candidates per question
│   ├── inputs/                      # Pre-freeze 3-seed distractor draws and build_report.md
│   ├── audit/                       # Double-blind ambiguity audit sheets, adjudication, and exclusions.json
│   └── frozen/                      # Read-only frozen N=500 main inputs and manifest locked at tag prereg-v1
├── docs/
│   ├── DESIGN_CLARIFICATIONS.md     # Pre-outcome design clarifications (D1, A3, A4, A5)
│   ├── MODELS.md                    # Model provenance, licences, and SHA-256 checksum manifest
│   ├── audit_rubric.md              # Double-blind ambiguity annotation rubric
│   ├── schema_inputs.md             # Schema specification for frozen JSONL input records
│   └── reference/                   # Read-only project specification and pre-registered proposal
├── results/
│   ├── LEDGER.csv                   # Append-only cryptographic ledger of all official inference runs
│   ├── mac_run_log.csv              # Per-unit runtime, throughput, and validity telemetry across R1-R5
│   ├── r1_h1_verdict.md             # Gate G4 primary H1 decision report after Rank R1
│   ├── *.jsonl                      # 78 main-grid inference output files (500 rows each = 39,000 rows)
│   ├── index/                       # Precomputed MiniLM-L6-v2 embedding metadata and FAISS manifest
│   ├── pilot/                       # 12 pilot JSONL files (594 rows; 6 dropped for 1 incomplete seed-0 question) and acceptance_report.md
│   └── analysis/                    # Final statistical CSV tables, analysis_report.md, flipped items, and Figures 1-4
├── scripts/
│   ├── check_env.py                 # Environment and package pin checker
│   ├── verify_env.py                # Extended environment, MLX GPU, and MiniLM embedding check
│   ├── check_invariants.py          # Config, frozen manifest, results JSONL, LEDGER, and prereg-v1 tag verifier
│   ├── make_sampling_frame.py       # SQuAD 2.0 dev stratified sampling frame builder
│   ├── embed_dev_pool.py            # Process 1: sentence-transformers paragraph/question embedding
│   ├── search_hard_candidates.py    # Process 2: FAISS IndexFlatIP top-100 hard-negative retrieval
│   ├── retrieve_hard_candidates.py  # Two-process orchestrator for dense retrieval (Hard Rule 11)
│   ├── build_inputs.py              # Answer-leak filtering, length-matching, and nested distractor builder
│   ├── build_audit_kit.py           # Blinded annotation kit generator for the 100-question stratified seed-0 audit
│   ├── audit_agreement.py           # Cohen's kappa, adjudication, and exclusions.json generator
│   ├── freeze_inputs.py             # Two-pass reserve replacement and data/frozen/ locker
│   ├── validate_models.py           # Offline model weight, tokenizer, and chat-template validator
│   ├── bench_mlx.py                 # MLX inference throughput benchmark script
│   ├── run_units.py                 # Resumable unit runner with stub/dry-run guardrails
│   ├── evaluate_pilot.py            # P6 pilot acceptance and power evaluator
│   ├── run_grid.py                  # Value-ordered R1-R5 main grid runner with thermal/validity tripwires
│   ├── evaluate_r1_h1.py            # Gate G4 primary H1 evaluator
│   ├── run_analysis.py              # Final statistical analysis, bootstrap/Holm tables, and Figures 1-4 generator
│   └── fresh_clone_check.sh         # Automated end-to-end fresh-clone reproducibility verifier
├── src/
│   ├── omp_guard.py                 # macOS arm64 OpenMP import-order guard (Hard Rule 11)
│   ├── metrics.py                   # Official SQuAD v2.0 normalization, Exact Match, and Token F1
│   ├── distractors.py               # Contiguous token leak filter and progressive length-matching engine
│   ├── harness.py                   # Prompt rendering, answer extraction, resume logic, and LEDGER writer
│   ├── analysis_loader.py           # Read-only JSONL loader, scorer, and condition aligner
│   ├── stats.py                     # Question-level paired bootstrap (10,000 resamples) and Holm-Bonferroni engine
│   └── backends/mlx_backend.py      # Deterministic greedy 4-bit MLX inference backend
└── tests/
    ├── test_omp_guard.py            # OpenMP guard and subprocess isolation tests
    ├── test_invariants.py           # Config, manifest, LEDGER, and prereg-v1 tag tamper tests
    ├── test_sampling.py             # Stratified sampling frame and determinism tests
    ├── test_hard_candidates.py      # Dense retrieval and candidate pool tests
    ├── test_distractors_inputs.py   # Answer-leak filter, nested prefixes, and length-matching tests
    ├── test_runtime_config.py       # Runtime YAML and model checksum tests
    ├── test_audit_kit.py            # Ambiguity audit kit and Cohen's kappa tests
    ├── test_harness.py              # Prompt formatting, extraction, and guardrail tests
    ├── test_mlx_backend.py          # MLX greedy decoding and non-thinking template tests
    ├── test_stats_core.py           # Paired bootstrap, Holm-Bonferroni, and power estimation tests
    ├── test_stats_p5b.py            # Exploratory contrast and analysis loader tests
    ├── test_pilot_acceptance.py     # Pilot acceptance rule and report tests
    ├── test_freeze.py               # Two-pass reserve replacement and frozen split integrity tests
    ├── test_grid_runner.py          # R1-R5 queue, resume, and tripwire tests
    ├── test_analysis_p9.py          # Final statistical tables, Figures 1-4, and flipped-item tests
    └── test_reproducibility_p10.py  # P10 cleanup, README/Makefile completeness, and privacy audit tests
```

---

## Responsible Use & AI-Tool Disclosure

In accordance with course policy and academic integrity guidelines, we disclose the following roles of AI assistants during this project:

- **Claude (Anthropic):** Assisted with experimental design refinement, pre-registered statistical specification (`configs/prereg.yaml`, paired bootstrap and Holm-Bonferroni step-down procedures), code and claim auditing against empirical outputs, and drafting/editing of the final report and presentation slides.
- **Gemini Argon 4 via Antigravity IDE:** Assisted with repository software engineering and script implementation (`src/`, `scripts/`, `Makefile`), automated unit and integration test execution (`tests/`), and served as independent **blind AI Annotator B** (`data/audit/annotator_B_completed.csv`) in the double-blind question/answer ambiguity audit alongside human Annotator A.

All experimental runs (`results/*.jsonl`, `results/pilot/*.jsonl`), cryptographic hashes (`results/LEDGER.csv`), and human audit adjudications (`data/audit/audit_adjudicated.csv`) were executed and verified locally on the project lead's MacBook (`arm64` macOS), and every empirical claim in this repository is traceably computed from committed files under `results/` and `data/frozen/`.
