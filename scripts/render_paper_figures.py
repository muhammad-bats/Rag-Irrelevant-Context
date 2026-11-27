#!/usr/bin/env python3
"""Render publication-clean ACL paper vector figures (Phase R5A).

Reads strictly read-only from committed CSV tables under `results/analysis/`:
  - `dose_response_summary.csv`
  - `h1_primary_verdict.csv`
  - `exploratory_contrasts_holm.csv`

Writes publication-clean vector PDFs directly into `report/figures/` (without
hardcoded `"Figure N:"` suptitles, with tightened ACL two-column vertical aspect
ratios and zero label/threshold/zero-line/box occlusions):
  - `fig1_dose_response.pdf`
  - `fig1b_dose_response_f1.pdf`
  - `fig2_primary_h1_qwen3_8b.pdf`
  - `fig3_scale_and_family_contrasts.pdf`
  - `fig4_closed_book_stratification.pdf`

Optionally saves 300-DPI visual verification PNG previews strictly inside the
git-ignored `scratch/r5_fig_previews/` directory.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
from decimal import Decimal, ROUND_HALF_EVEN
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
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

CANONICAL_MODELS: tuple[str, ...] = ("Qwen3-8B", "Qwen3-4B", "Llama-3.1-8B-Instruct")

PAPER_FIGURE_PDFS: tuple[str, ...] = (
    "fig1_dose_response.pdf",
    "fig1b_dose_response_f1.pdf",
    "fig2_primary_h1_qwen3_8b.pdf",
    "fig3_scale_and_family_contrasts.pdf",
    "fig4_closed_book_stratification.pdf",
)

# Editorial Okabe-Ito colorblind-safe palette
COLOR_HARD = "#D55E00"      # Vermilion
COLOR_RANDOM = "#0072B2"    # Blue
COLOR_ORACLE = "#009E73"    # Bluish green
COLOR_CB = "#555555"        # Dark gray
COLOR_CORRECT = "#0072B2"   # Blue (Closed-book correct)
COLOR_WRONG = "#E69F00"     # Amber/Orange (Closed-book wrong)
COLOR_WRONG_TXT = "#8A5600"  # High-contrast dark amber for bar labels


def _configure_matplotlib() -> None:
    """Configure deterministic, ACL two-column legible publication styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 13.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10.2,
            "ytick.labelsize": 10.2,
            "legend.fontsize": 10.0,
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


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required analysis CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _round_dec(raw: str | float, digits: int = 2) -> Decimal:
    """Round using exact decimal half-to-even to prevent IEEE-754 double-rounding drift."""
    dec = Decimal(str(raw).strip())
    q = Decimal("1") if digits == 0 else Decimal("1." + "0" * digits)
    val = dec.quantize(q, rounding=ROUND_HALF_EVEN)
    if val == 0:
        return Decimal("0").quantize(q)
    return val


def _fmt_signed(raw: str | float, digits: int = 2) -> str:
    val = _round_dec(raw, digits)
    return f"{val:+.{digits}f}"


def _fmt_plain(raw: str | float, digits: int = 2) -> str:
    val = _round_dec(raw, digits)
    return f"{val:.{digits}f}"


def _fmt_holm_p(p_val: float, prefix: str = "p_Holm") -> str:
    """Format Holm p-value uniformly to 4 decimals with `<0.0001` floor."""
    v = float(p_val)
    if v < 0.0001:
        return f"{prefix}<0.0001"
    return f"{prefix}={v:.4f}"


def _save_figure(
    fig: plt.Figure,
    pdf_out_dir: Path,
    stem: str,
    preview_png_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Save deterministic vector PDF (and optional 300-DPI preview PNG)."""
    pdf_out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_out_dir / f"{stem}.pdf"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None, "Producer": "DSAI4207-R5A", "Creator": "DSAI4207-R5A"},
    )
    png_path: Path | None = None
    if preview_png_dir is not None:
        preview_png_dir.mkdir(parents=True, exist_ok=True)
        png_path = preview_png_dir / f"{stem}.png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pdf_path, png_path


def render_fig1_dose_response(
    dose_rows: Sequence[Mapping[str, str]],
    pdf_out_dir: Path,
    *,
    metric: str = "em",
    preview_png_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Render 3-panel dose-response curve (`fig1_dose_response` or `fig1b_dose_response_f1`)."""
    _configure_matplotlib()
    fig, axes = plt.subplots(1, len(CANONICAL_MODELS), figsize=(16.5, 4.55), sharey=True)

    by_key: dict[tuple[str, str, str, int], Mapping[str, str]] = {}
    for r in dose_rows:
        by_key[(r["model"], r["condition"], r["distractor_type"], int(r["n"]))] = r

    m_col = f"{metric}_pct"
    lo_col = f"{metric}_ci_low_pct"
    hi_col = f"{metric}_ci_high_pct"
    ylabel = "Exact Match (%)" if metric == "em" else "Token F1 (%)"
    stem = "fig1_dose_response" if metric == "em" else "fig1b_dose_response_f1"

    doses = [0, 1, 2, 4, 8]
    x_pos = np.array(doses, dtype=np.float64)

    for idx, (ax, model) in enumerate(zip(axes, CANONICAL_MODELS)):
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

        ax.plot(
            x_pos,
            rand_m_arr,
            color=COLOR_RANDOM,
            linestyle="--",
            marker="s",
            markersize=6.8,
            linewidth=2.3,
            label="Random (length-matched)" if idx == 0 else None,
        )
        ax.fill_between(x_pos, rand_lo_arr, rand_hi_arr, color=COLOR_RANDOM, alpha=0.16)

        ax.plot(
            x_pos,
            hard_m_arr,
            color=COLOR_HARD,
            linestyle="-",
            marker="o",
            markersize=7.2,
            linewidth=2.5,
            label="Hard Negative" if idx == 0 else None,
        )
        ax.fill_between(x_pos, hard_lo_arr, hard_hi_arr, color=COLOR_HARD, alpha=0.20)

        h8_row = by_key[(model, "rag", "hard_negative", 8)]
        gap_str = _fmt_signed(h8_row[f"gap_{metric}_pts"], 2)
        hdrop_str = _fmt_signed(h8_row[f"hard_drop_{metric}_pts"], 2)
        ax.annotate(
            f"n=8 gap: {gap_str} pts\nhard drop: {hdrop_str} pts",
            xy=(8.0, hard_m_arr[-1]),
            xytext=(3.5, max(cb_val + 5.5, hard_m_arr[-1] - 13.0)),
            fontsize=9.5,
            fontweight="bold",
            color="#222222",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#FFF8EE",
                "edgecolor": COLOR_HARD,
                "alpha": 0.92,
            },
            arrowprops={"arrowstyle": "->", "color": COLOR_HARD, "lw": 1.25},
        )

        ax.set_title(model, pad=8)
        ax.set_xlabel("Number of Distractors (n)")
        ax.set_xticks(doses)
        ax.set_xlim(-0.35, 8.45)
        if idx == 0:
            ax.set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save_figure(fig, pdf_out_dir, stem, preview_png_dir)


def render_fig2_primary_h1(
    h1_rows: Sequence[Mapping[str, str]],
    pdf_out_dir: Path,
    *,
    preview_png_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Render 2-panel primary H1 figure on Qwen3-8B at n=8 (`fig2_primary_h1_qwen3_8b`)."""
    _configure_matplotlib()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14.5, 5.05))

    by_metric = {r["metric"]: r for r in h1_rows}
    em_r = by_metric["exact_match"]
    f1_r = by_metric["token_f1"]

    # Panel A: Oracle, Random n=8, Hard Negative n=8 accuracies (EM & Token F1)
    cond_labels = ["Oracle\n(n=0)", "Random\n(n=8)", "Hard Negative\n(n=8)"]
    x = np.arange(len(cond_labels), dtype=np.float64)
    width = 0.35

    def _acc_triples(r: Mapping[str, str]) -> tuple[list[float], list[float], list[float], list[float]]:
        prefixes = ("oracle", "random_n8", "hard_n8")
        vals = [float(r[f"{p}_pct"]) for p in prefixes]
        los = [vals[i] - float(r[f"{p}_ci_low_pct"]) for i, p in enumerate(prefixes)]
        his = [float(r[f"{p}_ci_high_pct"]) - vals[i] for i, p in enumerate(prefixes)]
        hi_abs = [float(r[f"{p}_ci_high_pct"]) for p in prefixes]
        return vals, los, his, hi_abs

    em_vals, em_lo, em_hi, em_hi_abs = _acc_triples(em_r)
    f1_vals, f1_lo, f1_hi, f1_hi_abs = _acc_triples(f1_r)

    bars_em = ax_a.bar(
        x - width / 2,
        em_vals,
        width,
        yerr=[em_lo, em_hi],
        capsize=5,
        color=COLOR_HARD,
        alpha=0.88,
        edgecolor="#222222",
        error_kw={"lw": 1.7, "capthick": 1.7},
        label="Exact Match (Primary)",
    )
    bars_f1 = ax_a.bar(
        x + width / 2,
        f1_vals,
        width,
        yerr=[f1_lo, f1_hi],
        capsize=5,
        color=COLOR_RANDOM,
        alpha=0.82,
        hatch="//",
        edgecolor="#222222",
        error_kw={"lw": 1.7, "capthick": 1.7},
        label="Token F1 (Secondary)",
    )

    for b, v, hi_top in zip(bars_em, em_vals, em_hi_abs):
        ax_a.text(
            b.get_x() + b.get_width() / 2,
            hi_top + 1.1,
            f"{_fmt_plain(v, 2)}%",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
        )
    for b, v, hi_top in zip(bars_f1, f1_vals, f1_hi_abs):
        ax_a.text(
            b.get_x() + b.get_width() / 2,
            hi_top + 1.1,
            f"{_fmt_plain(v, 2)}%",
            ha="center",
            va="bottom",
            fontsize=9.3,
            fontweight="bold",
        )

    ax_a.set_title("Panel A: Qwen3-8B Accuracy at n=8 (N=500)", pad=8)
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(cond_labels)
    ax_a.set_ylim(0, 100)
    ax_a.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

    # Panel B: Paired contrasts (hard_drop, random_drop, gap) vs pre-registered thresholds
    c_keys = ("hard_drop", "random_drop", "gap")
    c_labels = ["Hard Drop\n(Oracle - Hard)", "Random Drop\n(Oracle - Random)", "Gap\n(Random - Hard)"]
    xc = np.arange(len(c_keys), dtype=np.float64)

    def _contrast_triples(r: Mapping[str, str]) -> tuple[list[float], list[float], list[float]]:
        vals = [float(r[f"{k}_pts"]) for k in c_keys]
        los = [vals[i] - float(r[f"{k}_ci_low_pts"]) for i, k in enumerate(c_keys)]
        his = [float(r[f"{k}_ci_high_pts"]) - vals[i] for i, k in enumerate(c_keys)]
        return vals, los, his

    em_c_vals, em_c_lo, em_c_hi = _contrast_triples(em_r)
    f1_c_vals, f1_c_lo, f1_c_hi = _contrast_triples(f1_r)

    ax_b.axhline(0.0, color="#222222", linewidth=1.2, zorder=1)
    ax_b.axhline(
        5.0,
        color=COLOR_HARD,
        linestyle="--",
        linewidth=1.8,
        zorder=2,
        label="H1 Hard-Drop Threshold (+5.0 pts)",
    )
    ax_b.axhline(
        3.0,
        color=COLOR_ORACLE,
        linestyle=":",
        linewidth=2.0,
        zorder=2,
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
        error_kw={"lw": 1.7, "capthick": 1.7},
        zorder=3,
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
        error_kw={"lw": 1.7, "capthick": 1.7},
        zorder=3,
        label="Token F1 Contrast [95% CI]",
    )

    halo = {"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}

    for b, k in zip(bars_c_em, c_keys):
        est_s = _fmt_signed(em_r[f"{k}_pts"], 2)
        lo_s = _fmt_signed(em_r[f"{k}_ci_low_pts"], 2)
        hi_s = _fmt_signed(em_r[f"{k}_ci_high_pts"], 2)
        hi_v = float(em_r[f"{k}_ci_high_pts"])
        bx = b.get_x() + b.get_width() / 2
        if k == "gap":
            # Lift slightly so EM Gap and offset Token F1 Gap labels have crisp vertical + horizontal clearance
            ax_b.annotate(
                f"{est_s}\n[{lo_s}, {hi_s}]",
                xy=(bx, hi_v + 0.10),
                xytext=(bx - 0.04, hi_v + 1.05),
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                bbox=halo,
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.85},
                zorder=6,
            )
        else:
            ax_b.text(
                bx,
                hi_v + 0.38,
                f"{est_s}\n[{lo_s}, {hi_s}]",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                bbox=halo,
                zorder=5,
            )

    for b, k in zip(bars_c_f1, c_keys):
        est_s = _fmt_signed(f1_r[f"{k}_pts"], 2)
        lo_s = _fmt_signed(f1_r[f"{k}_ci_low_pts"], 2)
        hi_s = _fmt_signed(f1_r[f"{k}_ci_high_pts"], 2)
        hi_v = float(f1_r[f"{k}_ci_high_pts"])
        bx = b.get_x() + b.get_width() / 2
        if hi_v <= 5.20:
            # Lift cleanly above the orange +5.0 pts dashed threshold line with a thin pointer
            x_shift = 0.06 if k == "gap" else 0.0
            y_txt = 5.45
            ax_b.annotate(
                f"{est_s}\n[{lo_s}, {hi_s}]",
                xy=(bx, hi_v + 0.12),
                xytext=(bx + x_shift, y_txt),
                ha="center",
                va="bottom",
                fontsize=8.6,
                bbox=halo,
                arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.9},
                zorder=5,
            )
        else:
            ax_b.text(
                bx,
                hi_v + 0.38,
                f"{est_s}\n[{lo_s}, {hi_s}]",
                ha="center",
                va="bottom",
                fontsize=8.6,
                bbox=halo,
                zorder=5,
            )

    dec_cls = em_r["decision_class"]
    h1_pass_str = "H1 Supported" if em_r["h1_met"].strip().lower() == "true" else "H1 Not Supported"
    box_text = (
        f"Decision Class {dec_cls}: {h1_pass_str}\n"
        f"Hard drop = {_fmt_signed(em_r['hard_drop_pts'], 2)} pts >= 5.0 (95% CI > 0)\n"
        f"Gap = {_fmt_signed(em_r['gap_pts'], 2)} pts >= 3.0 (95% CI > 0)"
    )
    ax_b.text(
        0.98,
        0.97,
        box_text,
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=9.1,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.40", "facecolor": "#E8F8F0", "edgecolor": COLOR_ORACLE, "lw": 1.6},
        zorder=6,
    )

    ax_b.set_title("Panel B: Paired Bootstrap Contrasts at n=8", pad=8)
    ax_b.set_ylabel("Accuracy Drop / Gap (Percentage Points)")
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels(c_labels)
    ax_b.set_ylim(-1.0, 16.5)
    ax_b.legend(loc="upper left", frameon=True, fontsize=8.8, edgecolor="#CCCCCC")

    fig.tight_layout()
    return _save_figure(fig, pdf_out_dir, "fig2_primary_h1_qwen3_8b", preview_png_dir)


def render_fig3_scale_and_family(
    exp_rows: Sequence[Mapping[str, str]],
    pdf_out_dir: Path,
    *,
    preview_png_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Render forest/interval plot of n=8 Scale and Family contrasts (`fig3_scale_and_family_contrasts`)."""
    _configure_matplotlib()
    fig, (ax_em, ax_f1) = plt.subplots(1, 2, figsize=(15.5, 5.45), sharey=True)

    primary_idx: dict[tuple[str, str], Mapping[str, str]] = {
        (r["metric"], r["contrast_id"]): r
        for r in exp_rows
        if r["row_type"] == "primary_n8_contrast"
    }

    contrast_order = [
        ("scale_gap", "Scale: Gap (Random - Hard)\n[Qwen3-4B - Qwen3-8B]"),
        ("scale_hard_drop", "Scale: Hard Drop\n[Qwen3-4B - Qwen3-8B]"),
        ("scale_random_drop", "Scale: Random Drop\n[Qwen3-4B - Qwen3-8B]"),
        ("family_gap", "Family: Gap (Random - Hard)\n[Qwen3-8B - Llama-3.1-8B]"),
        ("family_hard_drop", "Family: Hard Drop\n[Qwen3-8B - Llama-3.1-8B]"),
        ("family_random_drop", "Family: Random Drop\n[Qwen3-8B - Llama-3.1-8B]"),
    ]
    y_pos = np.arange(len(contrast_order), dtype=np.float64)[::-1]

    text_halo = {
        "boxstyle": "round,pad=0.14",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.88,
    }

    for idx, (ax, (metric_key, title_str, x_limits)) in enumerate(
        zip(
            (ax_em, ax_f1),
            (
                ("exact_match", "Panel A: Exact Match (Primary Metric)", (-18.5, 11.2)),
                ("token_f1", "Panel B: Token F1 (Secondary Metric)", (-12.5, 9.5)),
            ),
        )
    ):
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.5, zorder=1)
        ax.axhline(2.5, color="#888888", linestyle=":", linewidth=1.0, zorder=1)

        for y, (c_name, _) in zip(y_pos, contrast_order):
            row = primary_idx[(metric_key, c_name)]
            est = float(row["estimate_pts"])
            u_lo = float(row["ci_low_pts"])
            u_hi = float(row["ci_high_pts"])
            h_lo = float(row["holm_full_ci_low_pts"])
            h_hi = float(row["holm_full_ci_high_pts"])
            p_adj = float(row["holm_full_p_adj"])
            is_sig = row["holm_full_significant"].strip().lower() == "true"
            color = COLOR_HARD if c_name.startswith("scale_") else COLOR_RANDOM

            # Thin whisker + caps: Holm step-level CI (m=15)
            ax.errorbar(
                est,
                y,
                xerr=[[est - h_lo], [h_hi - est]],
                fmt="none",
                ecolor=color,
                elinewidth=1.5,
                capsize=5.5,
                capthick=1.5,
                alpha=0.78,
                zorder=2,
            )
            # Thick bar: unadjusted 95% CI
            ax.plot(
                [u_lo, u_hi],
                [y, y],
                color=color,
                linewidth=4.5,
                solid_capstyle="butt",
                zorder=3,
            )
            # Point estimate marker (diamond = Full Holm sig. m=15)
            ax.scatter(
                [est],
                [y],
                color="#FFFFFF",
                edgecolor=color,
                linewidth=2.3,
                s=72,
                zorder=4,
                marker="D" if is_sig else "o",
            )

            p_str = _fmt_holm_p(p_adj, prefix="p_Holm")
            sig_tag = f"* ({p_str})" if is_sig else f"({p_str})"
            est_s = _fmt_signed(row["estimate_pts"], 2)
            ulo_s = _fmt_signed(row["ci_low_pts"], 2)
            uhi_s = _fmt_signed(row["ci_high_pts"], 2)
            ax.text(
                est,
                y + 0.23,
                f"{est_s} pts [{ulo_s}, {uhi_s}] {sig_tag}",
                ha="center",
                va="bottom",
                fontsize=8.9,
                fontweight="bold" if is_sig else "normal",
                color="#111111",
                bbox=text_halo,
                zorder=6,
            )

        ax.set_title(title_str, pad=8)
        ax.set_xlabel("Contrast Difference at n=8 (Percentage Points)")
        ax.set_yticks(y_pos)
        if idx == 0:
            ax.set_yticklabels([lbl for _, lbl in contrast_order])
        ax.set_xlim(*x_limits)
        ax.set_ylim(-0.55, len(contrast_order) - 0.15)

    # Explicit, unambiguous legend handles
    legend_handles = [
        Line2D([0], [0], color="#333333", lw=4.5, label="Unadjusted 95% CI"),
        Line2D([0], [0], color="#333333", lw=1.5, marker="|", markersize=10, label="Holm step-level CI (m=15)"),
        Line2D(
            [0],
            [0],
            color="none",
            marker="D",
            markersize=7.5,
            markerfacecolor="white",
            markeredgecolor="#333333",
            markeredgewidth=2.0,
            label="Full Holm sig. (m=15)",
        ),
        Line2D(
            [0],
            [0],
            color="none",
            marker="o",
            markersize=7.5,
            markerfacecolor="white",
            markeredgecolor="#333333",
            markeredgewidth=2.0,
            label="Not Full Holm sig.",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return _save_figure(fig, pdf_out_dir, "fig3_scale_and_family_contrasts", preview_png_dir)


def render_fig4_closed_book_stratification(
    exp_rows: Sequence[Mapping[str, str]],
    pdf_out_dir: Path,
    *,
    preview_png_dir: Path | None = None,
) -> tuple[Path, Path | None]:
    """Render 3-panel closed-book stratification plot (`fig4_closed_book_stratification`).

    Moves per-panel metadata cleanly into subplot subtitles above the bars so zero
    text box ever occludes bar labels or error bars, and displays Core Gap (m=5)
    Holm p_adj (`p_Core=...`) matching Section 5.4 prose.
    """
    _configure_matplotlib()
    fig, axes = plt.subplots(1, len(CANONICAL_MODELS), figsize=(16.5, 4.75), sharey=True)

    within_idx: dict[str, Mapping[str, str]] = {
        r["contrast_id"]: r
        for r in exp_rows
        if r["row_type"] == "within_stratum_summary" and r["metric"] == "exact_match"
    }
    primary_idx: dict[str, Mapping[str, str]] = {
        r["contrast_id"]: r
        for r in exp_rows
        if r["row_type"] == "primary_n8_contrast" and r["metric"] == "exact_match"
    }

    metrics = ("hard_drop", "random_drop", "gap")
    m_labels = ["Hard Drop\n(Oracle - Hard)", "Random Drop\n(Oracle - Random)", "Gap\n(Random - Hard)"]
    x = np.arange(len(metrics), dtype=np.float64)
    width = 0.36

    for idx, (ax, model) in enumerate(zip(axes, CANONICAL_MODELS)):
        gap_row = primary_idx[f"{model}_stratified_gap"]
        n_corr = int(gap_row["n_correct"])
        n_wrong = int(gap_row["n_wrong"])
        ora_corr = float(within_idx[f"{model}_closed_book_correct_oracle"]["estimate_pts"])
        ora_wrong = float(within_idx[f"{model}_closed_book_wrong_oracle"]["estimate_pts"])

        corr_rows = [within_idx[f"{model}_closed_book_correct_{m}"] for m in metrics]
        wrong_rows = [within_idx[f"{model}_closed_book_wrong_{m}"] for m in metrics]

        corr_vals = [float(r["estimate_pts"]) for r in corr_rows]
        corr_lo = [corr_vals[i] - float(r["ci_low_pts"]) for i, r in enumerate(corr_rows)]
        corr_hi = [float(r["ci_high_pts"]) - corr_vals[i] for i, r in enumerate(corr_rows)]

        wrong_vals = [float(r["estimate_pts"]) for r in wrong_rows]
        wrong_lo = [wrong_vals[i] - float(r["ci_low_pts"]) for i, r in enumerate(wrong_rows)]
        wrong_hi = [float(r["ci_high_pts"]) - wrong_vals[i] for i, r in enumerate(wrong_rows)]

        ax.axhline(0.0, color="#222222", linewidth=1.2, zorder=1)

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
            zorder=3,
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
            zorder=3,
            label="Closed-Book Wrong (EM=0)" if idx == 0 else None,
        )

        for b, r in zip(b_corr, corr_rows):
            est_s = _fmt_signed(r["estimate_pts"], 1)
            hi_v = float(r["ci_high_pts"])
            ax.text(
                b.get_x() + b.get_width() / 2,
                max(hi_v, 0.0) + 0.75,
                est_s,
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=COLOR_CORRECT,
                zorder=5,
            )
        for b, r in zip(b_wrong, wrong_rows):
            est_s = _fmt_signed(r["estimate_pts"], 1)
            hi_v = float(r["ci_high_pts"])
            ax.text(
                b.get_x() + b.get_width() / 2,
                max(hi_v, 0.0) + 0.75,
                est_s,
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color=COLOR_WRONG_TXT,
                zorder=5,
            )

        delta_gap_s = _fmt_signed(gap_row["estimate_pts"], 2)
        p_core_s = _fmt_holm_p(float(gap_row["holm_core_gap_p_adj"]), prefix="p_Core")
        subtitle_txt = (
            f"Correct N={n_corr} (Oracle {ora_corr:.1f}%)  |  Wrong N={n_wrong} (Oracle {ora_wrong:.1f}%)\n"
            f"\u0394Gap (Wrong\u2212Corr): {delta_gap_s} pts ({p_core_s})"
        )

        # Place model header + metadata subtitle cleanly above the plot frame (zero bar overlap)
        ax.text(
            0.5,
            1.155,
            f"{model} (n=8)",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=12.4,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            0.5,
            1.02,
            subtitle_txt,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#222222",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#F8F9FA",
                "edgecolor": "#D0D7DE",
                "lw": 0.85,
            },
        )

        ax.set_xticks(x)
        ax.set_xticklabels(m_labels)
        ax.set_ylim(-10.0, 43.0)
        if idx == 0:
            ax.set_ylabel("EM Drop / Gap (Percentage Points)", fontsize=11.0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=True,
        edgecolor="#CCCCCC",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    return _save_figure(fig, pdf_out_dir, "fig4_closed_book_stratification", preview_png_dir)


def render_all(
    repo_root: Path = REPO_ROOT,
    pdf_out_dir: Path | None = None,
    preview_png_dir: Path | None = None,
) -> dict[str, Path]:
    """Read `results/analysis/*.csv` read-only and render all 5 paper PDFs."""
    root = repo_root.resolve()
    analysis_dir = root / "results" / "analysis"
    out_pdfs = (pdf_out_dir or (root / "report" / "figures")).resolve()
    out_pngs = preview_png_dir.resolve() if preview_png_dir is not None else None

    dose_rows = _read_csv_rows(analysis_dir / "dose_response_summary.csv")
    h1_rows = _read_csv_rows(analysis_dir / "h1_primary_verdict.csv")
    exp_rows = _read_csv_rows(analysis_dir / "exploratory_contrasts_holm.csv")

    rendered: dict[str, Path] = {}
    p1, _ = render_fig1_dose_response(dose_rows, out_pdfs, metric="em", preview_png_dir=out_pngs)
    rendered[p1.name] = p1
    p1b, _ = render_fig1_dose_response(dose_rows, out_pdfs, metric="f1", preview_png_dir=out_pngs)
    rendered[p1b.name] = p1b
    p2, _ = render_fig2_primary_h1(h1_rows, out_pdfs, preview_png_dir=out_pngs)
    rendered[p2.name] = p2
    p3, _ = render_fig3_scale_and_family(exp_rows, out_pdfs, preview_png_dir=out_pngs)
    rendered[p3.name] = p3
    p4, _ = render_fig4_closed_book_stratification(exp_rows, out_pdfs, preview_png_dir=out_pngs)
    rendered[p4.name] = p4
    return rendered


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render publication-clean ACL vector PDFs into report/figures/ from results/analysis/*.csv."
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--pdf-out-dir", type=Path, default=None)
    parser.add_argument(
        "--preview-png-dir",
        type=Path,
        default=REPO_ROOT / "scratch" / "r5_fig_previews",
        help="Directory for 300-DPI PNG visual verification previews (git-ignored scratch/).",
    )
    parser.add_argument(
        "--no-previews",
        action="store_true",
        help="Skip writing 300-DPI preview PNGs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    png_dir = None if args.no_previews else args.preview_png_dir
    rendered = render_all(
        repo_root=args.repo_root,
        pdf_out_dir=args.pdf_out_dir,
        preview_png_dir=png_dir,
    )
    print(
        f"[PAPER FIGURES OK] Rendered {len(rendered)} vector PDFs -> "
        f"{next(iter(rendered.values())).parent}"
        + (f" | 300-DPI previews -> {png_dir.resolve()}" if png_dir is not None else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
