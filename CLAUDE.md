# CLAUDE.md — Repository & ACL Paper Authoring Guide

This repository hosts the pre-registered DSAI4207 RAG irrelevant-context study and its ACL ARR paper pipeline (`report/`).

## Mandatory Reading Before Any Edit
1. [`AGENTS.md`](AGENTS.md) — Fixed experimental design, hard repository rules, conda env `rag`, and OpenMP guardrails.
2. [`report/REPORT_RULES.md`](report/REPORT_RULES.md) — Non-negotiable paper authoring rules (zero hand-typed numbers, verified BibTeX keys only, scientific precision on verbosity vs. substitution, public-repo privacy, and ACL 5--7 page budget).
3. [`report/OUTLINE.md`](report/OUTLINE.md) — Section-by-section paper plan, claim-to-evidence mapping, and page allocation *(created in Phase R2)*.
4. [`report/generated/macros_manifest.json`](report/generated/macros_manifest.json) — Authoritative lookup table mapping every LaTeX macro in `report/generated/macros.tex` to its exact rendered value, numeric value, and source CSV/JSON field.

## Immutable Paths (Never Edit Directly)
- `configs/` (`prereg.yaml`, `prompt_v1.yaml`, `extraction_v1.yaml`, `runtime.yaml` — locked at tag `prereg-v1`)
- `data/frozen/` (read-only hash-verified frozen inputs)
- `results/` (append-only official experiment outputs and statistical tables)
- `report/generated/` and `report/figures/` (regenerated deterministically by `scripts/export_paper_assets.py` and `scripts/make_pipeline_diagram.py`)

## Authoring Scope & Verification
- Draft and edit prose strictly in `report/sections/*.tex` (and verified entries in `report/custom.bib`).
- Run all Python/pytest commands inside conda environment `rag` with `HF_HUB_OFFLINE=1`:
  ```bash
  HF_HUB_OFFLINE=1 python scripts/audit_paper.py --strict
  HF_HUB_OFFLINE=1 make invariants
  HF_HUB_OFFLINE=1 make test
  ```
- Never leave `TODO`, `TBD`, `XXX`, or `FIXME` markers in final sections, and never include student IDs or institutional PolyU email addresses anywhere under `report/`.
