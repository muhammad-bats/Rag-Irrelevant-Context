# Rank R1 Primary Comparison & Gate G4 H1 Verdict

Model: **Qwen3-8B** | Split: `main` (N=500 questions, seeds=[0, 1, 2]) | Primary n=8.

> [!IMPORTANT]
> **Gate G4 Stop:** R1 (primary comparison) is complete and evaluated below. STOP for human review before running Ranks R2–R5.

## 1. Executive H1 Verdict

- **H1 Met:** `YES`
- **Decision Class:** `(i)`
- **Verdict:** H1 supported; hard-negative drop >= 5 pts and gap >= 3 pts with both 95% CIs excluding 0.
- **Hard-drop criterion** (`>= 5.0 pts` and 95% CI > 0): `PASS` (+7.80 [+4.73, +10.93] pts)
- **Gap criterion** (`>= 3.0 pts` and 95% CI > 0): `PASS` (+3.93 [+2.00, +6.00] pts)

## 2. Paired Bootstrap Contrasts (Question-Level, Seed-Averaged)

Bootstrap configuration: 10000 resamples, 95% percentile CI, RNG seed `4207`, identical question resample indices across all three contrasts.

| Metric | Oracle % | Hard n=8 % | Random n=8 % | hard_drop [95% CI] | random_drop [95% CI] | gap [95% CI] |
|---|---:|---:|---:|---|---|---|
| EM (Primary) | 71.00 | 63.20 | 67.13 | +7.80 [+4.73, +10.93] | +3.87 [+0.87, +6.87] | +3.93 [+2.00, +6.00] |
| Token F1 (Secondary) | 84.87 | 79.29 | 82.29 | +5.59 [+3.26, +7.92] | +2.58 [+0.41, +4.77] | +3.00 [+1.42, +4.58] |

## 3. Per-Unit Breakdown (7 R1 Units)

Pooled R1 strict valid-short-answer rate (<=10 words, no empty/forbidden prefix): **2958/3500 (84.51%)**. Pooled structural validity rate (ignoring `>10 words` cap): **3498/3500 (99.94%)** (`>10 words only`: 540/542 invalid rows).

| Unit ID | Rows | Strict Valid % | Struct Valid % | Invalid | >10w Only | EM % | Token F1 % | Mean s/gen | Median tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B__oracle__none__n0__seednone__main` | 500 | 89.40 | 100.00 | 53 | 53 | 71.00 | 84.87 | 0.800 | 6.36 |
| `Qwen3-8B__rag__hard_negative__n8__seed0__main` | 500 | 82.00 | 99.80 | 90 | 89 | 62.80 | 79.09 | 4.518 | 1.14 |
| `Qwen3-8B__rag__hard_negative__n8__seed1__main` | 500 | 84.60 | 100.00 | 77 | 77 | 62.60 | 79.11 | 4.578 | 1.08 |
| `Qwen3-8B__rag__hard_negative__n8__seed2__main` | 500 | 82.80 | 100.00 | 86 | 86 | 64.20 | 79.66 | 4.571 | 1.09 |
| `Qwen3-8B__rag__random_length_matched__n8__seed0__main` | 500 | 83.00 | 100.00 | 85 | 85 | 67.20 | 82.09 | 4.541 | 1.08 |
| `Qwen3-8B__rag__random_length_matched__n8__seed1__main` | 500 | 84.80 | 99.80 | 76 | 75 | 66.20 | 82.26 | 4.521 | 1.09 |
| `Qwen3-8B__rag__random_length_matched__n8__seed2__main` | 500 | 85.00 | 100.00 | 75 | 75 | 68.00 | 82.52 | 4.514 | 1.08 |

### Invalid Answer Cause Breakdown (`valid == False`)

| Unit ID | Total Invalid | >10 words only | Forbidden prefix | Empty | Both (>10w & prefix) | Other |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B__oracle__none__n0__seednone__main` | 53 | 53 | 0 | 0 | 0 | 0 |
| `Qwen3-8B__rag__hard_negative__n8__seed0__main` | 90 | 89 | 0 | 0 | 1 | 0 |
| `Qwen3-8B__rag__hard_negative__n8__seed1__main` | 77 | 77 | 0 | 0 | 0 | 0 |
| `Qwen3-8B__rag__hard_negative__n8__seed2__main` | 86 | 86 | 0 | 0 | 0 | 0 |
| `Qwen3-8B__rag__random_length_matched__n8__seed0__main` | 85 | 85 | 0 | 0 | 0 | 0 |
| `Qwen3-8B__rag__random_length_matched__n8__seed1__main` | 76 | 75 | 0 | 0 | 1 | 0 |
| `Qwen3-8B__rag__random_length_matched__n8__seed2__main` | 75 | 75 | 0 | 0 | 0 | 0 |
| **Pooled (7 units)** | **542** | **540** | **0** | **0** | **2** | **0** |

## 4. Data Integrity & Provenance

- `config_hash`: `bfa40e01e7aa251f537f9065ea090a86e10c389b3254dae1696428bfce9528b4`
- `prereg_hash`: `6b89f8cdf7559b7192874993fd70a0918124a243030e9d16c0d95a4aadb0d242`
- `manifest_hash`: `e410ec5a65de4ec5a1eccd98adc80f71898a7e4ff9f1490adaaac8a8d3aee2b8`
- Gold answers: `data/frozen/main.json` (sha256 `db28adc0e11ad8227c3746748ee142675900f07d83dc2ef1710af6af58a931d3`)

| Unit ID | File | SHA-256 |
|---|---|---|
| `Qwen3-8B__oracle__none__n0__seednone__main` | `results/Qwen3-8B__oracle__none__n0__seednone__main.jsonl` | `1529c7fb6c6273af2070dee91a3b183589c27ecbb1ac9939087499161f0ffb72` |
| `Qwen3-8B__rag__hard_negative__n8__seed0__main` | `results/Qwen3-8B__rag__hard_negative__n8__seed0__main.jsonl` | `77e2c4d80d320508317543b734807a29bc875a649d455e39b1f9b9c186a95271` |
| `Qwen3-8B__rag__hard_negative__n8__seed1__main` | `results/Qwen3-8B__rag__hard_negative__n8__seed1__main.jsonl` | `05088d85d9738b3ea781f750779f5d623e7ba3574dfa401e0394db814d1f53ce` |
| `Qwen3-8B__rag__hard_negative__n8__seed2__main` | `results/Qwen3-8B__rag__hard_negative__n8__seed2__main.jsonl` | `b847a9d76873fe83f0c0f41f105f66585ca320b7b6d08a1a149b5a1ac22e16a0` |
| `Qwen3-8B__rag__random_length_matched__n8__seed0__main` | `results/Qwen3-8B__rag__random_length_matched__n8__seed0__main.jsonl` | `8075c6eafa4cc014e8dc8032216abd9e3be98d4134586914ec672ad501e574cf` |
| `Qwen3-8B__rag__random_length_matched__n8__seed1__main` | `results/Qwen3-8B__rag__random_length_matched__n8__seed1__main.jsonl` | `620e3c118366d3b60b950970f026bc7543d1b3fc45795912f2db06b595e1fd57` |
| `Qwen3-8B__rag__random_length_matched__n8__seed2__main` | `results/Qwen3-8B__rag__random_length_matched__n8__seed2__main.jsonl` | `ba56d8516f0f2cbf2bb8e01c95f7e7a1d63e64e951c5cdf4bf88251c74ca244f` |

Generated by `scripts/evaluate_r1_h1.py`. Every value above is computed from files in `results/`.
