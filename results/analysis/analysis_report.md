# DSAI4207 RAG Irrelevant-Context Study — Final Statistical Analysis Report (P9)

- **Split:** `main` (`N=500` stratified SQuAD 2.0 questions, `3` independent distractor seeds `[0, 1, 2]`, `78` units = `39,000` generations)
- **Models:** `Qwen3-8B, Qwen3-4B, Llama-3.1-8B-Instruct` (4-bit MLX quantization, greedy decoding, `max_new_tokens=32`)
- **Bootstrap Specification:** `10000` question-level paired resamples, 95% percentile CIs, RNG master seed `4207`, Holm-Bonferroni step-down correction (`alpha=0.05`) for exploratory contrasts.
- **Provenance Hashes:** `config_hash=bfa40e01e7aa251f537f9065ea090a86e10c389b3254dae1696428bfce9528b4`, `prereg_hash=6b89f8cdf7559b7192874993fd70a0918124a243030e9d16c0d95a4aadb0d242`, `manifest_hash=e410ec5a65de4ec5a1eccd98adc80f71898a7e4ff9f1490adaaac8a8d3aee2b8`

## 1. Primary Hypothesis H1 Verdict (`Qwen3-8B` at `n=8`)

- **H1 Supported (Primary EM):** **`YES`**
- **Decision Table Class:** **`(i)`** — H1 supported; hard-negative drop >= 5 pts and gap >= 3 pts with both 95% CIs excluding 0.
- **Hard-Negative Drop Criterion (`>= 5.00 pts` and 95% CI > 0):** `PASS` (`+7.80 pts`, 95% CI `[+4.73, +10.93]`, `p = 0.0000`)
- **Hard-vs-Random Gap Criterion (`>= 3.00 pts` and 95% CI > 0):** `PASS` (`+3.93 pts`, 95% CI `[+2.00, +6.00]`, `p = 0.0002`)

| Metric | Role | Oracle % [95% CI] | Hard n=8 % [95% CI] | Random n=8 % [95% CI] | Hard Drop (pts) [95% CI] | Random Drop (pts) [95% CI] | Gap (Random - Hard) [95% CI] | Decision Class |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Exact Match | Primary | 71.00 [66.80, 75.00] | 63.20 [59.27, 67.07] | 67.13 [63.20, 70.87] | +7.80 [+4.73, +10.93] (p=0.0000) | +3.87 [+0.87, +6.87] (p=0.0120) | +3.93 [+2.00, +6.00] (p=0.0002) | `(i)` |
| Token F1 | Secondary | 84.87 [82.30, 87.30] | 79.29 [76.63, 81.89] | 82.29 [79.82, 84.67] | +5.59 [+3.26, +7.92] (p=0.0000) | +2.58 [+0.41, +4.77] (p=0.0212) | +3.00 [+1.42, +4.58] (p=0.0004) | `(i)` |

## 2. Full Dose-Response Summary Across Models and Distractor Doses (`n in {0, 1, 2, 4, 8}`)

| Model | Condition | Distractor Type | n | Seeds | EM % [95% CI] | Token F1 % [95% CI] | Drop vs Oracle EM [95% CI] | Gap (Rand - Hard) EM [95% CI] | Strict Valid % | Struct Valid % | >10w Only (%) | Qwen3 Toks (Mean / Med) | Llama3 Toks (Mean / Med) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B` | `closed_book` | `none` | 0 | 1 | 10.40 [7.80, 13.20] | 20.60 [17.73, 23.53] | — | — | 91.40% | 99.40% | 40 (8.00%) | 0.0 / 0.0 | 0.0 / 0.0 |
| `Qwen3-8B` | `oracle` | `none` | 0 | 1 | 71.00 [66.80, 75.00] | 84.87 [82.30, 87.30] | — | — | 89.40% | 100.00% | 53 (10.60%) | 180.5 / 157.0 | 175.2 / 150.0 |
| `Qwen3-8B` | `rag` | `hard_negative` | 1 | 3 | 68.27 [64.27, 72.07] | 82.99 [80.45, 85.36] | +2.73 [+0.93, +4.60] (p=0.0034) | +1.40 [+0.07, +2.73] (p=0.0370) | 87.20% | 100.00% | 192 (12.80%) | 350.6 / 326.0 | 340.8 / 314.0 |
| `Qwen3-8B` | `rag` | `hard_negative` | 2 | 3 | 65.67 [61.80, 69.47] | 81.39 [78.89, 83.79] | +5.33 [+2.80, +7.93] (p=0.0000) | +3.93 [+2.20, +5.73] (p=0.0000) | 85.87% | 100.00% | 212 (14.13%) | 525.4 / 497.0 | 511.1 / 482.0 |
| `Qwen3-8B` | `rag` | `hard_negative` | 4 | 3 | 65.40 [61.53, 69.20] | 81.03 [78.52, 83.46] | +5.60 [+2.60, +8.73] (p=0.0000) | +2.80 [+0.93, +4.80] (p=0.0036) | 85.87% | 100.00% | 212 (14.13%) | 869.5 / 827.0 | 845.9 / 806.0 |
| `Qwen3-8B` | `rag` | `hard_negative` | 8 | 3 | 63.20 [59.27, 67.07] | 79.29 [76.63, 81.89] | +7.80 [+4.73, +10.93] (p=0.0000) | +3.93 [+2.00, +6.00] (p=0.0002) | 83.13% | 99.93% | 252 (16.80%) | 1553.1 / 1504.0 | 1511.5 / 1459.0 |
| `Qwen3-8B` | `rag` | `random_length_matched` | 1 | 3 | 69.67 [65.73, 73.40] | 84.18 [81.73, 86.48] | +1.33 [-0.60, +3.27] (p=0.1718) | +1.40 [+0.07, +2.73] (p=0.0370) | 87.80% | 100.00% | 183 (12.20%) | 350.2 / 326.0 | 340.0 / 315.0 |
| `Qwen3-8B` | `rag` | `random_length_matched` | 2 | 3 | 69.60 [65.80, 73.33] | 83.97 [81.59, 86.22] | +1.40 [-0.73, +3.60] (p=0.2022) | +3.93 [+2.20, +5.73] (p=0.0000) | 87.33% | 99.87% | 188 (12.53%) | 524.9 / 497.0 | 509.9 / 483.0 |
| `Qwen3-8B` | `rag` | `random_length_matched` | 4 | 3 | 68.20 [64.40, 71.93] | 83.24 [80.77, 85.52] | +2.80 [+0.00, +5.53] (p=0.0462) | +2.80 [+0.93, +4.80] (p=0.0036) | 86.87% | 100.00% | 197 (13.13%) | 867.9 / 827.0 | 843.4 / 803.0 |
| `Qwen3-8B` | `rag` | `random_length_matched` | 8 | 3 | 67.13 [63.20, 70.87] | 82.29 [79.82, 84.67] | +3.87 [+0.87, +6.87] (p=0.0120) | +3.93 [+2.00, +6.00] (p=0.0002) | 84.27% | 99.93% | 235 (15.67%) | 1550.2 / 1502.0 | 1506.5 / 1456.5 |
| `Qwen3-4B` | `closed_book` | `none` | 0 | 1 | 9.80 [7.20, 12.40] | 18.69 [15.93, 21.56] | — | — | 81.40% | 99.60% | 91 (18.20%) | 0.0 / 0.0 | 0.0 / 0.0 |
| `Qwen3-4B` | `oracle` | `none` | 0 | 1 | 65.40 [61.20, 69.60] | 81.12 [78.22, 83.84] | — | — | 86.60% | 99.80% | 66 (13.20%) | 180.5 / 157.0 | 175.2 / 150.0 |
| `Qwen3-4B` | `rag` | `hard_negative` | 1 | 3 | 61.93 [57.80, 65.87] | 79.15 [76.49, 81.70] | +3.47 [+1.20, +5.80] (p=0.0022) | +2.47 [+0.80, +4.20] (p=0.0050) | 83.47% | 100.00% | 248 (16.53%) | 350.6 / 326.0 | 340.8 / 314.0 |
| `Qwen3-4B` | `rag` | `hard_negative` | 2 | 3 | 60.07 [56.00, 63.93] | 77.46 [74.81, 80.07] | +5.33 [+2.60, +8.07] (p=0.0000) | +3.93 [+2.20, +5.80] (p=0.0000) | 82.20% | 99.80% | 264 (17.60%) | 525.4 / 497.0 | 511.1 / 482.0 |
| `Qwen3-4B` | `rag` | `hard_negative` | 4 | 3 | 58.73 [54.67, 62.60] | 75.55 [72.78, 78.22] | +6.67 [+3.80, +9.60] (p=0.0000) | +6.13 [+4.20, +8.27] (p=0.0000) | 81.67% | 99.80% | 272 (18.13%) | 869.5 / 827.0 | 845.9 / 806.0 |
| `Qwen3-4B` | `rag` | `hard_negative` | 8 | 3 | 54.67 [50.60, 58.60] | 71.79 [68.83, 74.62] | +10.73 [+7.40, +14.00] (p=0.0000) | +7.87 [+5.47, +10.33] (p=0.0000) | 79.60% | 99.60% | 300 (20.00%) | 1553.1 / 1504.0 | 1511.5 / 1459.0 |
| `Qwen3-4B` | `rag` | `random_length_matched` | 1 | 3 | 64.40 [60.33, 68.27] | 80.88 [78.32, 83.31] | +1.00 [-1.20, +3.20] (p=0.3574) | +2.47 [+0.80, +4.20] (p=0.0050) | 85.00% | 99.93% | 224 (14.93%) | 350.2 / 326.0 | 340.0 / 315.0 |
| `Qwen3-4B` | `rag` | `random_length_matched` | 2 | 3 | 64.00 [60.00, 67.73] | 80.58 [78.03, 83.02] | +1.40 [-1.07, +3.87] (p=0.2608) | +3.93 [+2.20, +5.80] (p=0.0000) | 84.93% | 100.00% | 226 (15.07%) | 524.9 / 497.0 | 509.9 / 483.0 |
| `Qwen3-4B` | `rag` | `random_length_matched` | 4 | 3 | 64.87 [60.93, 68.73] | 80.61 [78.09, 83.07] | +0.53 [-2.20, +3.13] (p=0.6816) | +6.13 [+4.20, +8.27] (p=0.0000) | 84.80% | 99.80% | 225 (15.00%) | 867.9 / 827.0 | 843.4 / 803.0 |
| `Qwen3-4B` | `rag` | `random_length_matched` | 8 | 3 | 62.53 [58.53, 66.40] | 78.33 [75.67, 80.94] | +2.87 [-0.07, +5.67] (p=0.0574) | +7.87 [+5.47, +10.33] (p=0.0000) | 83.20% | 99.93% | 251 (16.73%) | 1550.2 / 1502.0 | 1506.5 / 1456.5 |
| `Llama-3.1-8B-Instruct` | `closed_book` | `none` | 0 | 1 | 13.00 [10.20, 16.00] | 22.57 [19.55, 25.78] | — | — | 90.00% | 96.40% | 32 (6.40%) | 0.0 / 0.0 | 0.0 / 0.0 |
| `Llama-3.1-8B-Instruct` | `oracle` | `none` | 0 | 1 | 68.80 [64.80, 72.80] | 84.46 [82.04, 86.80] | — | — | 89.80% | 100.00% | 51 (10.20%) | 180.5 / 157.0 | 175.2 / 150.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `hard_negative` | 1 | 3 | 65.40 [61.53, 69.27] | 82.46 [80.11, 84.71] | +3.40 [+1.20, +5.53] (p=0.0026) | -1.67 [-3.53, +0.07] (p=0.0642) | 86.53% | 100.00% | 202 (13.47%) | 350.6 / 326.0 | 340.8 / 314.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `hard_negative` | 2 | 3 | 60.47 [56.53, 64.40] | 79.06 [76.57, 81.51] | +8.33 [+5.67, +11.00] (p=0.0000) | -0.07 [-2.07, +1.87] (p=0.9374) | 82.73% | 99.73% | 255 (17.00%) | 525.4 / 497.0 | 511.1 / 482.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `hard_negative` | 4 | 3 | 57.33 [53.40, 61.20] | 76.68 [74.13, 79.13] | +11.47 [+8.53, +14.40] (p=0.0000) | -0.73 [-2.87, +1.40] (p=0.5062) | 79.53% | 99.73% | 303 (20.20%) | 869.5 / 827.0 | 845.9 / 806.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `hard_negative` | 8 | 3 | 51.80 [47.93, 55.67] | 72.59 [69.96, 75.13] | +17.00 [+13.67, +20.40] (p=0.0000) | +2.80 [+0.47, +5.13] (p=0.0196) | 74.53% | 99.67% | 377 (25.13%) | 1553.1 / 1504.0 | 1511.5 / 1459.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `random_length_matched` | 1 | 3 | 63.73 [59.80, 67.67] | 82.16 [79.82, 84.36] | +5.07 [+2.80, +7.40] (p=0.0000) | -1.67 [-3.53, +0.07] (p=0.0642) | 85.33% | 99.93% | 219 (14.60%) | 350.2 / 326.0 | 340.0 / 315.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `random_length_matched` | 2 | 3 | 60.40 [56.40, 64.40] | 79.78 [77.35, 82.16] | +8.40 [+5.53, +11.27] (p=0.0000) | -0.07 [-2.07, +1.87] (p=0.9374) | 83.20% | 99.87% | 250 (16.67%) | 524.9 / 497.0 | 509.9 / 483.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `random_length_matched` | 4 | 3 | 56.60 [52.73, 60.53] | 77.36 [74.90, 79.69] | +12.20 [+9.27, +15.20] (p=0.0000) | -0.73 [-2.87, +1.40] (p=0.5062) | 80.47% | 99.87% | 291 (19.40%) | 867.9 / 827.0 | 843.4 / 803.0 |
| `Llama-3.1-8B-Instruct` | `rag` | `random_length_matched` | 8 | 3 | 54.60 [50.67, 58.47] | 75.34 [72.75, 77.90] | +14.20 [+11.00, +17.47] (p=0.0000) | +2.80 [+0.47, +5.13] (p=0.0196) | 78.40% | 99.87% | 322 (21.47%) | 1550.2 / 1502.0 | 1506.5 / 1456.5 |

## 3. Exploratory Contrasts at `n=8` with Holm-Bonferroni Correction

Pre-registered exploratory families at `n=8` (`alpha = 0.05`): **Core Gap Family (`holm_core_gap_family`, `m=5`)** and **Full Exploratory Family (`holm_full_family`, `m=15`)**.

### 3.1 Exact Match (Primary Metric) — `n=8` Exploratory Family (`m=15` Full / `m=5` Core Gap)

| Contrast ID | Direction | Estimate (pts) | Unadjusted 95% CI | Raw p | Core Gap Rank (`m=5`) | Core Gap `p_adj` | Core Gap Sig | Full Rank (`m=15`) | Full `p_adj` | Full Sig | Full Holm Simultaneous CI |
|---|---|---:|---|---:|---:|---:|:---:|---:|---:|:---:|---|
| `scale_gap` | `Qwen3-4B - Qwen3-8B` | +3.93 | [+1.07, +6.87] | 0.0080 | 1 | 0.0400 | **YES** | 3 | 0.1040 | NO | [-0.25, +8.13] (99.62%) |
| `scale_hard_drop` | `Qwen3-4B - Qwen3-8B` | +2.93 | [-1.13, +7.00] | 0.1586 | — | — | — | 7 | 1.0000 | NO | [-2.53, +8.76] (99.44%) |
| `scale_random_drop` | `Qwen3-4B - Qwen3-8B` | -1.00 | [-4.87, +2.67] | 0.5992 | — | — | — | 13 | 1.0000 | NO | [-5.67, +3.53] (98.33%) |
| `family_gap` | `Qwen3-8B - Llama-3.1-8B-Instruct` | +1.13 | [-1.80, +4.07] | 0.4526 | 4 | 1.0000 | NO | 10 | 1.0000 | NO | [-2.80, +5.07] (99.17%) |
| `family_hard_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -9.20 | [-13.40, -5.00] | 0.0000 | — | — | — | 1 | 0.0000 | **YES** | [-15.38, -2.60] (99.67%) |
| `family_random_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -10.33 | [-14.53, -6.20] | 0.0000 | — | — | — | 2 | 0.0000 | **YES** | [-16.67, -4.00] (99.64%) |
| `Qwen3-8B_stratified_gap` | `closed_book_wrong - closed_book_correct` | +5.11 | [-1.85, +11.86] | 0.1448 | 2 | 0.5792 | NO | 6 | 1.0000 | NO | [-5.45, +14.73] (99.50%) |
| `Qwen3-8B_stratified_hard_drop` | `closed_book_wrong - closed_book_correct` | +2.27 | [-4.77, +8.22] | 0.4916 | — | — | — | 11 | 1.0000 | NO | [-7.21, +9.83] (99.00%) |
| `Qwen3-8B_stratified_random_drop` | `closed_book_wrong - closed_book_correct` | -2.84 | [-10.26, +3.46] | 0.4238 | — | — | — | 8 | 1.0000 | NO | [-13.78, +5.41] (99.38%) |
| `Qwen3-4B_stratified_gap` | `closed_book_wrong - closed_book_correct` | +2.69 | [-4.47, +9.77] | 0.4512 | 3 | 1.0000 | NO | 9 | 1.0000 | NO | [-7.49, +12.34] (99.29%) |
| `Qwen3-4B_stratified_hard_drop` | `closed_book_wrong - closed_book_correct` | +2.10 | [-5.39, +8.84] | 0.5432 | — | — | — | 12 | 1.0000 | NO | [-7.52, +10.56] (98.75%) |
| `Qwen3-4B_stratified_random_drop` | `closed_book_wrong - closed_book_correct` | -0.59 | [-7.96, +6.59] | 0.8826 | — | — | — | 15 | 1.0000 | NO | [-7.96, +6.59] (95.00%) |
| `Llama-3.1-8B-Instruct_stratified_gap` | `closed_book_wrong - closed_book_correct` | -0.91 | [-6.90, +5.37] | 0.7742 | 5 | 1.0000 | NO | 14 | 1.0000 | NO | [-7.79, +6.22] (97.50%) |
| `Llama-3.1-8B-Instruct_stratified_hard_drop` | `closed_book_wrong - closed_book_correct` | -12.29 | [-22.61, -2.29] | 0.0150 | — | — | — | 4 | 0.1800 | NO | [-27.76, +1.97] (99.58%) |
| `Llama-3.1-8B-Instruct_stratified_random_drop` | `closed_book_wrong - closed_book_correct` | -11.38 | [-21.13, -2.01] | 0.0156 | — | — | — | 5 | 0.1800 | NO | [-26.60, +1.96] (99.55%) |

### 3.2 Token F1 (Secondary Metric) — `n=8` Exploratory Family (`m=15` Full / `m=5` Core Gap)

| Contrast ID | Direction | Estimate (pts) | Unadjusted 95% CI | Raw p | Core Gap Rank (`m=5`) | Core Gap `p_adj` | Core Gap Sig | Full Rank (`m=15`) | Full `p_adj` | Full Sig | Full Holm Simultaneous CI |
|---|---|---:|---|---:|---:|---:|:---:|---:|---:|:---:|---|
| `scale_gap` | `Qwen3-4B - Qwen3-8B` | +3.54 | [+1.30, +5.82] | 0.0022 | 1 | 0.0110 | **YES** | 3 | 0.0286 | **YES** | [+0.23, +6.75] (99.62%) |
| `scale_hard_drop` | `Qwen3-4B - Qwen3-8B` | +3.74 | [+0.75, +6.79] | 0.0148 | — | — | — | 4 | 0.1776 | NO | [-0.64, +8.02] (99.58%) |
| `scale_random_drop` | `Qwen3-4B - Qwen3-8B` | +0.20 | [-2.71, +2.97] | 0.8958 | — | — | — | 15 | 1.0000 | NO | [-2.71, +2.97] (95.00%) |
| `family_gap` | `Qwen3-8B - Llama-3.1-8B-Instruct` | +0.25 | [-1.92, +2.47] | 0.8302 | 5 | 0.8634 | NO | 14 | 1.0000 | NO | [-2.18, +2.79] (97.50%) |
| `family_hard_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -6.28 | [-9.28, -3.32] | 0.0000 | — | — | — | 1 | 0.0000 | **YES** | [-10.69, -1.88] (99.67%) |
| `family_random_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -6.53 | [-9.49, -3.59] | 0.0000 | — | — | — | 2 | 0.0000 | **YES** | [-10.80, -2.15] (99.64%) |
| `Qwen3-8B_stratified_gap` | `closed_book_wrong - closed_book_correct` | +3.97 | [-1.64, +8.91] | 0.1456 | 2 | 0.5824 | NO | 6 | 1.0000 | NO | [-4.66, +11.12] (99.50%) |
| `Qwen3-8B_stratified_hard_drop` | `closed_book_wrong - closed_book_correct` | +1.23 | [-4.48, +5.99] | 0.6218 | — | — | — | 12 | 1.0000 | NO | [-6.55, +7.10] (98.75%) |
| `Qwen3-8B_stratified_random_drop` | `closed_book_wrong - closed_book_correct` | -2.74 | [-8.45, +2.13] | 0.3128 | — | — | — | 10 | 1.0000 | NO | [-10.83, +3.61] (99.17%) |
| `Qwen3-4B_stratified_gap` | `closed_book_wrong - closed_book_correct` | +2.74 | [-2.43, +7.63] | 0.2878 | 3 | 0.8634 | NO | 9 | 1.0000 | NO | [-4.67, +9.40] (99.29%) |
| `Qwen3-4B_stratified_hard_drop` | `closed_book_wrong - closed_book_correct` | +3.66 | [-1.52, +8.43] | 0.1594 | — | — | — | 7 | 1.0000 | NO | [-3.82, +10.44] (99.44%) |
| `Qwen3-4B_stratified_random_drop` | `closed_book_wrong - closed_book_correct` | +0.92 | [-4.23, +6.38] | 0.7298 | — | — | — | 13 | 1.0000 | NO | [-5.28, +7.59] (98.33%) |
| `Llama-3.1-8B-Instruct_stratified_gap` | `closed_book_wrong - closed_book_correct` | +2.01 | [-2.41, +6.78] | 0.3898 | 4 | 0.8634 | NO | 11 | 1.0000 | NO | [-3.85, +8.25] (99.00%) |
| `Llama-3.1-8B-Instruct_stratified_hard_drop` | `closed_book_wrong - closed_book_correct` | -4.59 | [-11.26, +1.96] | 0.1744 | — | — | — | 8 | 1.0000 | NO | [-14.07, +4.30] (99.38%) |
| `Llama-3.1-8B-Instruct_stratified_random_drop` | `closed_book_wrong - closed_book_correct` | -6.60 | [-13.22, -0.35] | 0.0362 | — | — | — | 5 | 0.3982 | NO | [-16.61, +1.89] (99.55%) |

### 3.3 Scale and Family Contrasts Across All Doses (`n in {1, 2, 4, 8}`, EM)

| Dose `n` | Contrast | Direction | Estimate (pts) | 95% CI | Raw p |
|---:|---|---|---:|---|---:|
| 1 | `scale_gap` | `Qwen3-4B - Qwen3-8B` | +1.07 | [-1.07, +3.20] | 0.3456 |
| 1 | `scale_hard_drop` | `Qwen3-4B - Qwen3-8B` | +0.73 | [-2.13, +3.60] | 0.6276 |
| 1 | `scale_random_drop` | `Qwen3-4B - Qwen3-8B` | -0.33 | [-3.27, +2.73] | 0.8324 |
| 1 | `family_gap` | `Qwen3-8B - Llama-3.1-8B-Instruct` | +3.07 | [+0.73, +5.47] | 0.0090 |
| 1 | `family_hard_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -0.67 | [-3.47, +2.13] | 0.6344 |
| 1 | `family_random_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -3.73 | [-6.73, -0.80] | 0.0116 |
| 2 | `scale_gap` | `Qwen3-4B - Qwen3-8B` | +0.00 | [-2.40, +2.40] | 0.9958 |
| 2 | `scale_hard_drop` | `Qwen3-4B - Qwen3-8B` | +0.00 | [-3.67, +3.53] | 0.9898 |
| 2 | `scale_random_drop` | `Qwen3-4B - Qwen3-8B` | +0.00 | [-3.20, +3.27] | 0.9976 |
| 2 | `family_gap` | `Qwen3-8B - Llama-3.1-8B-Instruct` | +4.00 | [+1.40, +6.67] | 0.0032 |
| 2 | `family_hard_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -3.00 | [-6.47, +0.53] | 0.0948 |
| 2 | `family_random_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -7.00 | [-10.60, -3.33] | 0.0000 |
| 4 | `scale_gap` | `Qwen3-4B - Qwen3-8B` | +3.33 | [+0.87, +5.93] | 0.0088 |
| 4 | `scale_hard_drop` | `Qwen3-4B - Qwen3-8B` | +1.07 | [-2.73, +4.87] | 0.5926 |
| 4 | `scale_random_drop` | `Qwen3-4B - Qwen3-8B` | -2.27 | [-5.87, +1.27] | 0.2242 |
| 4 | `family_gap` | `Qwen3-8B - Llama-3.1-8B-Instruct` | +3.53 | [+0.73, +6.33] | 0.0144 |
| 4 | `family_hard_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -5.87 | [-9.87, -1.80] | 0.0038 |
| 4 | `family_random_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -9.40 | [-13.27, -5.60] | 0.0000 |
| 8 | `scale_gap` | `Qwen3-4B - Qwen3-8B` | +3.93 | [+1.07, +6.87] | 0.0080 |
| 8 | `scale_hard_drop` | `Qwen3-4B - Qwen3-8B` | +2.93 | [-1.13, +7.00] | 0.1586 |
| 8 | `scale_random_drop` | `Qwen3-4B - Qwen3-8B` | -1.00 | [-4.87, +2.67] | 0.5992 |
| 8 | `family_gap` | `Qwen3-8B - Llama-3.1-8B-Instruct` | +1.13 | [-1.80, +4.07] | 0.4526 |
| 8 | `family_hard_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -9.20 | [-13.40, -5.00] | 0.0000 |
| 8 | `family_random_drop` | `Qwen3-8B - Llama-3.1-8B-Instruct` | -10.33 | [-14.53, -6.20] | 0.0000 |

### 3.4 Closed-Book Correctness Stratification Within-Stratum Breakdown (`n=8`, EM & F1)

| Model | Stratum (Closed-Book EM) | N | Oracle EM % | Hard n=8 EM % | Random n=8 EM % | Hard Drop EM [95% CI] | Random Drop EM [95% CI] | Gap EM [95% CI] | Gap F1 [95% CI] |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| `Qwen3-8B` | Correct (`EM=1`) | 52 | 100.00% | 94.23% | 93.59% | +5.77 [+1.28, +12.18] | +6.41 [+1.28, +13.46] | -0.64 [-7.05, +5.77] | -0.55 [-5.20, +4.77] |
| `Qwen3-8B` | Wrong (`EM=0`) | 448 | 67.63% | 59.60% | 64.06% | +8.04 [+4.69, +11.46] | +3.57 [+0.30, +6.77] | +4.46 [+2.38, +6.62] | +3.42 [+1.74, +5.11] |
| `Qwen3-4B` | Correct (`EM=1`) | 49 | 93.88% | 85.03% | 90.48% | +8.84 [+3.40, +15.65] | +3.40 [-3.40, +10.20] | +5.44 [-0.68, +12.24] | +4.07 [-0.41, +8.90] |
| `Qwen3-4B` | Wrong (`EM=0`) | 451 | 62.31% | 51.37% | 59.50% | +10.94 [+7.39, +14.49] | +2.81 [-0.22, +5.91] | +8.13 [+5.62, +10.72] | +6.81 [+4.85, +8.81] |
| `Llama-3.1-8B-Instruct` | Correct (`EM=1`) | 65 | 86.15% | 58.46% | 62.05% | +27.69 [+18.46, +37.44] | +24.10 [+15.38, +32.83] | +3.59 [-2.05, +9.23] | +1.01 [-3.22, +5.05] |
| `Llama-3.1-8B-Instruct` | Wrong (`EM=0`) | 435 | 66.21% | 50.80% | 53.49% | +15.40 [+11.88, +19.08] | +12.72 [+9.35, +16.25] | +2.68 [+0.23, +5.29] | +3.01 [+1.11, +5.01] |

## 4. Descriptive Mechanism Diagnostics (Section 7; Excluded from Holm Family)

### 4.1 Gold-Position Sensitivity at `n=8` (Testing Liu et al. 2024 'Lost in the Middle')

| Model | Distractor Type | Early (Slots 1–3) EM / F1 | Middle (Slots 4–6) EM / F1 | Late (Slots 7–9) EM / F1 | Middle - Edge EM (pts) |
|---|---|---|---|---|---:|
| `Qwen3-8B` | `hard_negative` | 62.87% / 79.33% (n=474) | 61.12% / 78.10% (n=589) | 66.36% / 80.84% (n=437) | -3.49 |
| `Qwen3-8B` | `random_length_matched` | 66.67% / 82.18% (n=474) | 65.03% / 81.19% (n=589) | 70.48% / 83.90% (n=437) | -3.55 |
| `Qwen3-4B` | `hard_negative` | 56.75% / 73.44% (n=474) | 50.76% / 69.00% (n=589) | 57.67% / 73.77% (n=437) | -6.44 |
| `Qwen3-4B` | `random_length_matched` | 62.45% / 78.32% (n=474) | 61.46% / 77.84% (n=589) | 64.07% / 79.01% (n=437) | -1.80 |
| `Llama-3.1-8B-Instruct` | `hard_negative` | 51.27% / 72.24% (n=474) | 49.24% / 71.56% (n=589) | 55.84% / 74.37% (n=437) | -4.31 |
| `Llama-3.1-8B-Instruct` | `random_length_matched` | 54.43% / 75.91% (n=474) | 51.27% / 73.21% (n=589) | 59.27% / 77.61% (n=437) | -5.58 |

### 4.2 Retrieval-Hardness Sensitivity at `n=8` (Mean Sampled Hard-Negative Cosine Similarity)

| Model | Similarity Tertile | Questions | Cosine Range (Mean) | Hard Drop EM [95% CI] | Random Drop EM [95% CI] | Gap EM [95% CI] | Gap F1 |
|---|---|---:|---|---|---|---|---:|
| `Qwen3-8B` | Tertile 1 (Lowest Similarity) | 166 | [0.1778, 0.3276] (0.2770) | +9.64 [+4.42, +15.26] | +6.22 [+1.20, +11.85] | +3.41 [+0.40, +6.63] | +2.60 |
| `Qwen3-8B` | Tertile 2 (Middle Similarity) | 167 | [0.3277, 0.4130] (0.3665) | +5.19 [+0.00, +10.38] | +0.20 [-4.99, +5.19] | +4.99 [+1.00, +8.98] | +3.90 |
| `Qwen3-8B` | Tertile 3 (Highest Similarity) | 167 | [0.4136, 0.6182] (0.4814) | +8.58 [+3.19, +14.17] | +5.19 [+0.59, +10.18] | +3.39 [+0.20, +6.59] | +2.51 |
| `Qwen3-4B` | Tertile 1 (Lowest Similarity) | 166 | [0.1778, 0.3276] (0.2770) | +9.04 [+3.21, +14.86] | +1.41 [-3.82, +6.63] | +7.63 [+3.61, +11.85] | +5.54 |
| `Qwen3-4B` | Tertile 2 (Middle Similarity) | 167 | [0.3277, 0.4130] (0.3665) | +7.39 [+1.60, +12.97] | -0.40 [-5.59, +4.39] | +7.78 [+3.39, +12.38] | +6.64 |
| `Qwen3-4B` | Tertile 3 (Highest Similarity) | 167 | [0.4136, 0.6182] (0.4814) | +15.77 [+10.18, +21.36] | +7.58 [+2.79, +12.57] | +8.18 [+4.39, +12.38] | +7.44 |
| `Llama-3.1-8B-Instruct` | Tertile 1 (Lowest Similarity) | 166 | [0.1778, 0.3276] (0.2770) | +17.87 [+12.24, +23.90] | +14.06 [+9.04, +19.48] | +3.82 [+0.20, +7.83] | +2.96 |
| `Llama-3.1-8B-Instruct` | Tertile 2 (Middle Similarity) | 167 | [0.3277, 0.4130] (0.3665) | +19.96 [+13.57, +26.35] | +15.57 [+9.58, +21.56] | +4.39 [+0.00, +8.98] | +4.12 |
| `Llama-3.1-8B-Instruct` | Tertile 3 (Highest Similarity) | 167 | [0.4136, 0.6182] (0.4814) | +13.17 [+8.18, +18.36] | +12.97 [+7.78, +18.56] | +0.20 [-3.59, +3.99] | +1.18 |

### 4.3 Format-Length Sensitivity (`<=10 words` Strict Valid vs. `>10 words` Verbose Spans)

| Model | Condition (`n=8` / Baseline) | Strict Valid % (`<=10w`) | `>10w Only` Rows (%) | All-Rows EM / F1 (%) | Valid-Only (`<=10w`) EM / F1 (%) | Invalid (`>10w`) F1 (%) | Invalid Rows Containing Gold Span |
|---|---|---:|---:|---|---|---:|---:|
| `Qwen3-8B` | `closed_book` | 91.40% | 40/500 (8.00%) | 10.40% / 20.60% | 11.38% / 21.64% | 9.58% | 1/43 |
| `Qwen3-8B` | `oracle` | 89.40% | 53/500 (10.60%) | 71.00% / 84.87% | 78.52% / 88.35% | 55.52% | 40/53 |
| `Qwen3-8B` | `hard_negative_n8` | 83.13% | 252/1500 (16.80%) | 63.20% / 79.29% | 74.98% / 86.13% | 45.55% | 195/253 |
| `Qwen3-8B` | `random_length_matched_n8` | 84.27% | 235/1500 (15.67%) | 67.13% / 82.29% | 78.48% / 88.73% | 47.79% | 185/236 |
| `Qwen3-4B` | `closed_book` | 81.40% | 91/500 (18.20%) | 9.80% / 18.69% | 12.04% / 20.68% | 9.97% | 4/93 |
| `Qwen3-4B` | `oracle` | 86.60% | 66/500 (13.20%) | 65.40% / 81.12% | 74.13% / 86.07% | 49.14% | 51/67 |
| `Qwen3-4B` | `hard_negative_n8` | 79.60% | 300/1500 (20.00%) | 54.67% / 71.79% | 67.84% / 79.92% | 40.09% | 234/306 |
| `Qwen3-4B` | `random_length_matched_n8` | 83.20% | 251/1500 (16.73%) | 62.53% / 78.33% | 73.88% / 84.74% | 46.61% | 198/252 |
| `Llama-3.1-8B-Instruct` | `closed_book` | 90.00% | 32/500 (6.40%) | 13.00% / 22.57% | 14.44% / 24.32% | 6.78% | 2/50 |
| `Llama-3.1-8B-Instruct` | `oracle` | 89.80% | 51/500 (10.20%) | 68.80% / 84.46% | 74.83% / 87.37% | 58.79% | 45/51 |
| `Llama-3.1-8B-Instruct` | `hard_negative_n8` | 74.53% | 377/1500 (25.13%) | 51.80% / 72.59% | 67.71% / 83.44% | 40.85% | 330/382 |
| `Llama-3.1-8B-Instruct` | `random_length_matched_n8` | 78.40% | 322/1500 (21.47%) | 54.60% / 75.34% | 67.94% / 84.83% | 40.91% | 269/324 |

#### Paired Drop on Strictly-Valid Question Subset (`valid == True` Across Oracle + All 3 Seeds of Hard & Random `n=8`)

| Model | Strictly-Valid Questions (`N`) | Oracle EM % | Hard n=8 EM % | Random n=8 EM % | Hard Drop EM [95% CI] | Random Drop EM [95% CI] | Gap EM [95% CI] |
|---|---:|---:|---:|---:|---|---|---|
| `Qwen3-8B` | 363/500 | 82.64% | 79.71% | 82.92% | +2.94 [-0.37, +6.34] | -0.28 [-3.58, +2.94] | +3.21 [+1.38, +5.14] |
| `Qwen3-4B` | 341/500 | 78.01% | 71.85% | 78.79% | +6.16 [+2.44, +9.78] | -0.78 [-3.91, +2.25] | +6.94 [+4.20, +9.78] |
| `Llama-3.1-8B-Instruct` | 301/500 | 82.06% | 71.98% | 72.98% | +10.08 [+6.53, +13.73] | +9.08 [+5.87, +12.51] | +1.00 [-1.44, +3.43] |

## 5. Qualitative Flip Pool Summary (`Qwen3-8B` Oracle -> Hard Negative `n=8`)

- **Oracle-Correct Questions (`oracle_em == 1`):** `355/500` (`71.00%`)
- **Strict All-3-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em == 0.0`):** `32` questions
- **Any-Seed Flip Pool (`oracle_em == 1` & `hard_n8_mean_em < 1.0`):** `93` questions
- **Sampled Review Set (`results/analysis/flipped_items.csv` & `flipped_items_review.md`):** `20` questions sampled deterministically with `np.random.default_rng(4207)`.

Generated by `scripts/run_analysis.py`. All numbers are read directly from `results/*.jsonl` and `data/frozen/`.
