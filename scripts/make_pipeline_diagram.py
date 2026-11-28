#!/usr/bin/env python3
"""Generate publication-ready vector system architecture diagram (Figure 0).

Outputs:
  - `report/figures/fig0_pipeline_architecture.pdf` (ACL two-column vector PDF, ~7.0 x 2.6 in)
  - `scratch/fig0_preview.png` (300-DPI preview PNG strictly inside git-ignored scratch/)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from scripts.audit_agreement import evaluate_audit_agreement  # noqa: E402

# Editorial ACL palette (clean white background)
OXFORD_NAVY = "#1F4E79"
SLATE_TEAL = "#3B6E8C"
FOREST = "#2E6F40"
NEUTRAL_SLATE = "#4B5563"
TERRACOTTA = "#B83B2B"

STAGE_FILLS: dict[str, str] = {
    OXFORD_NAVY: "#F2F6FA",
    SLATE_TEAL: "#F1F7F9",
    FOREST: "#F1F8F3",
    NEUTRAL_SLATE: "#F4F5F7",
    TERRACOTTA: "#FCF2F0",
}


def _load_diagram_stats(repo_root: Path) -> dict[str, Any]:
    """Read live empirical metadata from committed files so diagram labels match disk."""
    sampling = json.loads(
        (repo_root / "data" / "sampling" / "manifest.json").read_text(encoding="utf-8")
    )
    frozen = json.loads(
        (repo_root / "data" / "frozen" / "manifest.json").read_text(encoding="utf-8")
    )
    audit = evaluate_audit_agreement(
        csv_a_path=repo_root / "data" / "audit" / "annotator_A_completed.csv",
        csv_b_path=repo_root / "data" / "audit" / "annotator_B_completed.csv",
        adjudicated_csv_path=repo_root / "data" / "audit" / "audit_adjudicated.csv",
        exclusions_out_path=None,
    )

    with (repo_root / "results" / "analysis" / "dose_response_summary.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        dose_rows = list(csv.DictReader(f))
    hard8 = next(
        r
        for r in dose_rows
        if r["model"] == "Qwen3-8B" and r["distractor_type"] == "hard_negative" and int(r["n"]) == 8
    )
    rand8 = next(
        r
        for r in dose_rows
        if r["model"] == "Qwen3-8B"
        and r["distractor_type"] == "random_length_matched"
        and int(r["n"]) == 8
    )
    h_tok = float(hard8["qwen3_ctx_tokens_mean"])
    r_tok = float(rand8["qwen3_ctx_tokens_mean"])
    tok_diff_pct = 100.0 * abs(h_tok - r_tok) / h_tok

    with (repo_root / "results" / "mac_run_log.csv").open("r", encoding="utf-8", newline="") as f:
        log_rows = list(csv.DictReader(f))
    n_units = len({r["unit_key"] for r in log_rows})
    n_gens = sum(int(r["newly_written"]) for r in log_rows)

    return {
        "paragraphs": int(sampling["raw_statistics"]["num_paragraphs"]),
        "articles": int(sampling["raw_statistics"]["num_articles"]),
        "main_n": int(frozen["counts"]["final_n"]),
        "pilot_n": int(sampling["split_counts"]["pilot"]),
        "reserve_n": int(sampling["split_counts"]["reserve"]),
        "audit_n": int(audit["n"]),
        "audit_kappa": float(audit["cohens_kappa"]),
        "tok_diff_pct": tok_diff_pct,
        "n_units": n_units,
        "n_gens": n_gens,
    }


def make_pipeline_diagram(
    repo_root: Path = REPO_ROOT,
    pdf_out: Path | None = None,
    preview_png_out: Path | None = None,
) -> tuple[Path, Path]:
    """Render and write `fig0_pipeline_architecture.pdf` and `scratch/fig0_preview.png`."""
    stats = _load_diagram_stats(repo_root)

    pdf_path = (pdf_out or (repo_root / "report" / "figures" / "fig0_pipeline_architecture.pdf")).resolve()
    png_path = (preview_png_out or (repo_root / "scratch" / "fig0_preview.png")).resolve()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    stages = [
        (
            "1. Data & Retrieval",
            OXFORD_NAVY,
            [
                "SQuAD 2.0 Dev (answerable)",
                f"{stats['paragraphs']:,} paras, {stats['articles']} articles",
                f"Stratified {stats['main_n']}/{stats['pilot_n']}/{stats['reserve_n']} split",
                "all-MiniLM-L6-v2 + FAISS",
                "Top-100 dense candidates",
            ],
        ),
        (
            "2. Validity Guards",
            SLATE_TEAL,
            [
                "Token-Sequence Leak Filter",
                "Excludes Gold-Span Leaks",
                f"Blind Double Audit ({stats['audit_n']} q)",
                f"$\\kappa = {stats['audit_kappa']:.2f}$ (8 exclusions)",
                f"2-Pass Input Freeze (N={stats['main_n']})",
            ],
        ),
        (
            "3. Controlled Contexts",
            FOREST,
            [
                "Hard Pool (Top-20, 3 seeds)",
                "Nested $n \\in \\{1, 2, 4, 8\\}$",
                "Progressive $\\pm 5/10/20\\%$ ctrl",
                f"Qwen3 tok diff: {stats['tok_diff_pct']:.2f}%",
                "Shared gold fraction $p \\in [0,1)$",
            ],
        ),
        (
            "4. Parity Execution",
            NEUTRAL_SLATE,
            [
                "4-bit MLX (q4_g64), greedy",
                "Max 32 new tokens, offline",
                "Qwen3-8B & Qwen3-4B",
                "Llama-3.1-8B-Instruct",
                f"{stats['n_units']} units = {stats['n_gens']:,} gens",
            ],
        ),
        (
            "5. Statistical Eval",
            TERRACOTTA,
            [
                "SQuAD EM & Token F1",
                "10,000 Paired Bootstrap",
                "95% CIs (seed 4207)",
                "H1 Decision Classes (i)-(v)",
                "Holm Contrasts & Flips",
            ],
        ),
    ]

    fig, ax = plt.subplots(figsize=(7.0, 2.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 38.0)
    ax.axis("off")

    # Layout constants
    n_stages = len(stages)
    margin_x = 0.6
    gap_x = 1.85
    card_w = (100.0 - 2.0 * margin_x - (n_stages - 1) * gap_x) / n_stages  # 18.28
    body_y = 5.4
    body_h = 24.4
    header_y = body_y + body_h - 0.3
    header_h = 6.2
    arrow_y = body_y + body_h * 0.50

    for idx, (title, accent, lines) in enumerate(stages):
        x0 = margin_x + idx * (card_w + gap_x)
        xc = x0 + card_w / 2.0

        # Body rounded container
        body_box = FancyBboxPatch(
            (x0, body_y),
            card_w,
            body_h,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            linewidth=1.05,
            edgecolor=accent,
            facecolor=STAGE_FILLS[accent],
            zorder=2,
        )
        ax.add_patch(body_box)

        # Header pill bar
        header_box = FancyBboxPatch(
            (x0, header_y),
            card_w,
            header_h,
            boxstyle="round,pad=0.0,rounding_size=1.1",
            linewidth=0.0,
            facecolor=accent,
            zorder=3,
        )
        ax.add_patch(header_box)

        # Stage header label
        ax.text(
            xc,
            header_y + header_h * 0.50,
            title,
            ha="center",
            va="center",
            fontsize=6.05,
            fontweight="bold",
            color="white",
            zorder=4,
        )

        # Vertically distributed body lines with generous padding
        top_text_y = body_y + body_h - 3.3
        step_y = 4.45
        for line_idx, line in enumerate(lines):
            y_pos = top_text_y - line_idx * step_y
            is_highlight = line_idx in (0, 4)
            ax.text(
                xc,
                y_pos,
                line,
                ha="center",
                va="center",
                fontsize=5.2,
                fontweight="semibold" if is_highlight else "normal",
                color="#1F2937",
                zorder=4,
            )

        # Connecting arrow to next stage
        if idx < n_stages - 1:
            x_start = x0 + card_w + 0.25
            x_end = x0 + card_w + gap_x - 0.25
            arrow = FancyArrowPatch(
                (x_start, arrow_y),
                (x_end, arrow_y),
                arrowstyle="-|>,head_length=4.0,head_width=2.6",
                linewidth=1.15,
                color=NEUTRAL_SLATE,
                zorder=5,
            )
            ax.add_patch(arrow)

    # Bottom provenance bar
    footer_box = FancyBboxPatch(
        (margin_x, 0.9),
        100.0 - 2.0 * margin_x,
        3.1,
        boxstyle="round,pad=0.0,rounding_size=0.8",
        linewidth=0.7,
        edgecolor="#CBD5E1",
        facecolor="#F8FAFC",
        zorder=2,
    )
    ax.add_patch(footer_box)
    ax.text(
        50.0,
        2.45,
        "Reproducibility Lock: git tag prereg-v1  |  Master Seed 4207  |  "
        "Read-Only Frozen Inputs & Append-Only Results Ledger (Apple M4 Pro, Offline MLX)",
        ha="center",
        va="center",
        fontsize=5.6,
        color="#334155",
        fontweight="medium",
        zorder=3,
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)

    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"CreationDate": None, "Producer": "DSAI4207-R1", "Creator": "DSAI4207-R1"},
    )
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
    )
    plt.close(fig)
    return pdf_path, png_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate vector pipeline architecture diagram (fig0_pipeline_architecture.pdf)."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--pdf-out", type=Path, default=None)
    parser.add_argument("--preview-png-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pdf_path, png_path = make_pipeline_diagram(
        repo_root=args.repo_root.resolve(),
        pdf_out=args.pdf_out,
        preview_png_out=args.preview_png_out,
    )
    print(f"[DIAGRAM OK] Vector PDF -> {pdf_path} | Preview PNG -> {png_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
