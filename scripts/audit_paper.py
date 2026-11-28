#!/usr/bin/env python3
"""Automated QA auditor for the ACL ARR paper under `report/` (Phase R1).

Enforces all paper authoring guardrails:
  (a) Macro syntax & coverage: valid letter-only names in `generated/macros.tex`,
      manifest consistency, and every custom `\\MacroName` used in `sections/*.tex`
      is defined in `macros.tex`.
  (b) Hardcoded-number detector: flags hardcoded decimals, percentages, p-values,
      comma-formatted empirical counts, or signed point deltas in `sections/*.tex`
      outside comments, LaTeX references/citations, layout dimensions, and
      whitelisted structural constants.
  (c) Citation check: every `\\cite*` key in `report/` exists in `report/custom.bib`.
  (d) Reference & asset check: every `\\ref{}` / `\\eqref{}` / `\\pageref{}` matches a
      `\\label{}`; in `--strict` mode, every figure PDF in `report/figures/` and
      every table `.tex` in `report/generated/tables/` is referenced.
  (e) Cleanliness & privacy check: in `--strict` mode, zero `TODO`/`TBD`/`XXX`/`FIXME`
      markers; ALWAYS zero student IDs (`[0-9]{8}[A-Z]`), PolyU emails, or HF tokens
      anywhere under `report/`.
  (f) Repository invariant check: invokes `scripts/check_invariants.py`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_invariants import check_invariants  # noqa: E402

# Standard LaTeX / math / symbol commands starting with an uppercase letter
STANDARD_LATEX_UPPER_COMMANDS: frozenset[str] = frozenset(
    {
        "LaTeX",
        "TeX",
        "Delta",
        "Gamma",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Upsilon",
        "Phi",
        "Psi",
        "Omega",
        "Leftarrow",
        "Rightarrow",
        "Leftrightarrow",
        "Longleftarrow",
        "Longrightarrow",
        "Longleftrightarrow",
        "Uparrow",
        "Downarrow",
        "Updownarrow",
        "Big",
        "Bigg",
        "Bigl",
        "Bigr",
        "Biggl",
        "Biggr",
        "Pr",
        "Re",
        "Im",
        "AA",
        "AE",
        "OE",
        "NG",
        "DH",
        "DJ",
        "TH",
        "SS",
        "S",
        "P",
        "O",
        "L",
        "H",
        "C",
        "G",
        "U",
        "I",
        "J",
        "Bbbk",
        "Box",
        "Diamond",
        "Finv",
        "Game",
        "Join",
        "Leadsto",
        "Lleftarrow",
        "Lsh",
        "Rrightarrow",
        "Rsh",
        "Subset",
        "Supset",
        "Vdash",
        "Vvdash",
        "URL",
        "TODO",
        "TBD",
        "FIXME",
        "XXX",
    }
)

# Macro definition regex (captures invalid names containing digits/underscores too)
NEWCOMMAND_RE = re.compile(r"\\(?:re)?newcommand\*?\s*\{\\([^}]+)\}")
PURE_ALPHA_RE = re.compile(r"^[A-Za-z]+$")

# Custom uppercase macro invocation in prose (at least 2 chars to skip single-letter accents like \S)
CUSTOM_MACRO_USE_RE = re.compile(r"(?<!\\)\\([A-Z][A-Za-z0-9_]+)\b")

# Citation command regex (supports optional [pre][post] arguments)
CITE_CMD_RE = re.compile(
    r"\\(?:cite|citet|citep|citealp|citealt|citeauthor|citeyear|citeyearpar|newcite|shortcite|citeposs)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]+)\}"
)

BIB_ENTRY_RE = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,")
LABEL_RE = re.compile(r"\\label\{([^}]+)\}")
REF_RE = re.compile(r"\\(?:eq|page)?ref\{([^}]+)\}")
INCLUDEGRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")

STUB_MARKER_RE = re.compile(r"\b(?:TODO|TBD|XXX|FIXME)\b")

# Privacy regexes constructed dynamically so this script never self-matches literal tokens
STUDENT_ID_RE = re.compile(r"\b[0-9]{8}[A-Z]\b")
POLYU_EMAIL_RE = re.compile(r"@[A-Za-z0-9._-]*" + r"polyu\.hk", re.IGNORECASE)
HF_TOKEN_RE = re.compile(r"\b" + "hf_" + r"[A-Za-z0-9]{20,}\b")

# Hardcoded-number detection regexes (applied after stripping comments, commands, and structural constants)
HARDCODED_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+\.\d+(?![A-Za-z0-9_.])")
HARDCODED_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?\s*\\%")
HARDCODED_PVAL_RE = re.compile(r"\bp(?:_\{?\\text\{?adj\}?\}?)?\s*[<=>]\s*0?\.\d+", re.IGNORECASE)
HARDCODED_COMMA_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])\d{1,3},\d{3}(?![A-Za-z0-9_])")
HARDCODED_SIGNED_PTS_RE = re.compile(
    r"[+-]\d+(?:\.\d+)?\s*(?:pts|pp|percentage\s+points?)\b", re.IGNORECASE
)

# Whitelisted structural/model/dataset/layout constants scrubbed before hardcoded-number checks
STRUCTURAL_WHITELIST_RES: tuple[re.Pattern[str], ...] = (
    # Dataset, model, and license version identifiers
    re.compile(r"\bSQuAD\s+v?2\.0\b", re.IGNORECASE),
    re.compile(r"\bLlama-?3\.1(?:-8B(?:-Instruct)?)?\b"),
    re.compile(r"\bQwen3-(?:4B|8B)\b"),
    re.compile(r"\ball-MiniLM-L6-v2\b"),
    re.compile(r"\bCC\s+BY-SA\s+4\.0\b", re.IGNORECASE),
    re.compile(r"\bApache(?:\s+License)?\s+2\.0\b", re.IGNORECASE),
    re.compile(r"\bPython\s+3\.12\b"),
    re.compile(r"\bmlx(?:-lm)?\s*==?\s*0\.32\.[24]\b"),
    re.compile(r"\b4-bit\b", re.IGNORECASE),
    re.compile(r"\bq4_g64\b"),
    # LaTeX dimensions & numeric layout options (e.g., 0.95\textwidth, 1.0\linewidth, 11pt, 2.5cm)
    re.compile(
        r"\d+(?:\.\d+)?\s*(?:\\textwidth|\\linewidth|\\columnwidth|\\textheight|pt|em|ex|cm|mm|in|bp)\b"
    ),
    # Explicit structural rule / parameter notations (e.g., <=10 words, >10-word, max 32 tokens)
    re.compile(r"(?:<=|>=|\\le|\\leq|\\ge|\\geq|>|<)\s*10(?:-word|\s+words?)\b", re.IGNORECASE),
    re.compile(r"\bmax(?:imum)?\s+32\s+(?:new\s+)?tokens?\b", re.IGNORECASE),
)

# LaTeX command wrappers whose arguments are structural identifiers (not empirical prose)
STRIP_COMMAND_ARGS_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\\label\{[^}]*\}"),
    re.compile(r"\\(?:eq|page)?ref\{[^}]*\}"),
    CITE_CMD_RE,
    re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}"),
    re.compile(r"\\(?:input|include)\{[^}]*\}"),
    re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?"),
    re.compile(r"\\(?:vspace|hspace)\*?\{[^}]*\}"),
    re.compile(r"\\setlength\{[^}]*\}\{[^}]*\}"),
    re.compile(r"\\url\{[^}]*\}"),
    re.compile(r"\\href\{[^}]*\}"),
)


def strip_latex_comment(line: str) -> str:
    """Remove unescaped `%` LaTeX comments from a single line."""
    i = 0
    while i < len(line):
        if line[i] == "%":
            # Count consecutive preceding backslashes
            bs = 0
            j = i - 1
            while j >= 0 and line[j] == "\\":
                bs += 1
                j -= 1
            if bs % 2 == 0:
                return line[:i]
        i += 1
    return line


def _section_tex_files(report_dir: Path) -> list[Path]:
    sec_dir = report_dir / "sections"
    if not sec_dir.exists():
        return []
    return sorted(sec_dir.glob("*.tex"))


def _rel_display(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def check_macros(report_dir: Path) -> tuple[list[str], set[str]]:
    """(a) Verify valid letter-only macros in macros.tex, manifest parity, and usage in sections."""
    errors: list[str] = []
    defined: set[str] = set()
    macros_tex = report_dir / "generated" / "macros.tex"
    manifest_json = report_dir / "generated" / "macros_manifest.json"

    if not macros_tex.exists():
        errors.append(f"{_rel_display(macros_tex, report_dir)}:0: [MACROS] Missing macros.tex")
        return errors, defined

    for line_no, raw_line in enumerate(macros_tex.read_text(encoding="utf-8").splitlines(), start=1):
        code = strip_latex_comment(raw_line)
        for m in NEWCOMMAND_RE.finditer(code):
            name = m.group(1)
            if not PURE_ALPHA_RE.fullmatch(name):
                errors.append(
                    f"{_rel_display(macros_tex, report_dir)}:{line_no}: [MACROS] "
                    f"Invalid macro name '\\{name}' (must contain ASCII letters [A-Za-z]+ only)"
                )
            elif name in defined:
                errors.append(
                    f"{_rel_display(macros_tex, report_dir)}:{line_no}: [MACROS] "
                    f"Duplicate macro definition '\\{name}'"
                )
            else:
                defined.add(name)

    if not defined:
        errors.append(
            f"{_rel_display(macros_tex, report_dir)}:1: [MACROS] No macros defined in macros.tex"
        )

    if manifest_json.exists():
        try:
            manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
            m_keys = set(manifest.get("macros", {}).keys())
            missing_in_manifest = sorted(defined - m_keys)
            extra_in_manifest = sorted(m_keys - defined)
            if missing_in_manifest:
                errors.append(
                    f"{_rel_display(manifest_json, report_dir)}:1: [MACROS] "
                    f"Macros in macros.tex missing from manifest: {missing_in_manifest[:5]}"
                )
            if extra_in_manifest:
                errors.append(
                    f"{_rel_display(manifest_json, report_dir)}:1: [MACROS] "
                    f"Extra macros in manifest absent from macros.tex: {extra_in_manifest[:5]}"
                )
        except json.JSONDecodeError as exc:
            errors.append(
                f"{_rel_display(manifest_json, report_dir)}:1: [MACROS] Invalid JSON: {exc}"
            )
    else:
        errors.append(
            f"{_rel_display(manifest_json, report_dir)}:0: [MACROS] Missing macros_manifest.json"
        )

    # Check every custom uppercase macro used in report/sections/*.tex
    for tex_path in _section_tex_files(report_dir):
        rel = _rel_display(tex_path, report_dir)
        for line_no, raw_line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
            code = strip_latex_comment(raw_line)
            for m in CUSTOM_MACRO_USE_RE.finditer(code):
                cmd = m.group(1)
                if cmd in STANDARD_LATEX_UPPER_COMMANDS:
                    continue
                if cmd not in defined:
                    errors.append(
                        f"{rel}:{line_no}: [MACROS] Undefined custom macro '\\{cmd}' "
                        f"(not found in generated/macros.tex)"
                    )

    return errors, defined


def check_hardcoded_numbers(report_dir: Path) -> list[str]:
    """(b) Flag hardcoded decimals, percentages, p-values, comma-counts, or signed point deltas in prose."""
    errors: list[str] = []
    for tex_path in _section_tex_files(report_dir):
        rel = _rel_display(tex_path, report_dir)
        for line_no, raw_line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
            code = strip_latex_comment(raw_line)
            if not code.strip():
                continue

            scrubbed = code
            for pat in STRIP_COMMAND_ARGS_RES:
                scrubbed = pat.sub(" ", scrubbed)
            for pat in STRUCTURAL_WHITELIST_RES:
                scrubbed = pat.sub(" ", scrubbed)

            # Check p-values first (may overlap decimal regex)
            pval_matches = list(HARDCODED_PVAL_RE.finditer(scrubbed))
            for m in pval_matches:
                errors.append(
                    f"{rel}:{line_no}: [NUMBERS] Hardcoded p-value {m.group(0)!r}; use a macro from macros.tex"
                )
            scrubbed_no_p = HARDCODED_PVAL_RE.sub(" ", scrubbed)

            # Check percentages
            pct_matches = list(HARDCODED_PERCENT_RE.finditer(scrubbed_no_p))
            for m in pct_matches:
                errors.append(
                    f"{rel}:{line_no}: [NUMBERS] Hardcoded percentage {m.group(0)!r}; use a macro from macros.tex"
                )
            scrubbed_no_pct = HARDCODED_PERCENT_RE.sub(" ", scrubbed_no_p)

            # Check signed point deltas
            for m in HARDCODED_SIGNED_PTS_RE.finditer(scrubbed_no_pct):
                errors.append(
                    f"{rel}:{line_no}: [NUMBERS] Hardcoded point delta {m.group(0)!r}; use a macro from macros.tex"
                )
            scrubbed_no_pts = HARDCODED_SIGNED_PTS_RE.sub(" ", scrubbed_no_pct)

            # Check remaining decimals
            for m in HARDCODED_DECIMAL_RE.finditer(scrubbed_no_pts):
                errors.append(
                    f"{rel}:{line_no}: [NUMBERS] Hardcoded decimal {m.group(0)!r}; use a macro from macros.tex"
                )

            # Check comma-formatted empirical integers (e.g. 39,000, 10,000)
            for m in HARDCODED_COMMA_NUM_RE.finditer(scrubbed_no_pts):
                errors.append(
                    f"{rel}:{line_no}: [NUMBERS] Hardcoded count {m.group(0)!r}; use a macro from macros.tex"
                )

    return errors


def parse_bib_keys(bib_path: Path) -> set[str]:
    """Extract all BibTeX entry keys from `custom.bib`."""
    keys: set[str] = set()
    if not bib_path.exists():
        return keys
    text = bib_path.read_text(encoding="utf-8")
    for m in BIB_ENTRY_RE.finditer(text):
        entry_type = m.group(1).strip().lower()
        if entry_type in ("comment", "preamble", "string"):
            continue
        keys.add(m.group(2).strip())
    return keys


def check_citations(report_dir: Path) -> list[str]:
    """(c) Verify every citation key in `report/` exists in `report/custom.bib`."""
    errors: list[str] = []
    bib_path = report_dir / "custom.bib"
    if not bib_path.exists():
        errors.append(f"{_rel_display(bib_path, report_dir)}:0: [CITATIONS] Missing custom.bib")
        return errors
    bib_keys = parse_bib_keys(bib_path)

    tex_files = [report_dir / "main.tex", *_section_tex_files(report_dir)]
    for tex_path in tex_files:
        if not tex_path.exists():
            continue
        rel = _rel_display(tex_path, report_dir)
        for line_no, raw_line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
            code = strip_latex_comment(raw_line)
            for m in CITE_CMD_RE.finditer(code):
                raw_keys = m.group(1)
                for key in (k.strip() for k in raw_keys.split(",") if k.strip()):
                    if key not in bib_keys:
                        errors.append(
                            f"{rel}:{line_no}: [CITATIONS] Missing BibTeX key {key!r} (not in custom.bib)"
                        )
    return errors


def check_references_and_assets(report_dir: Path, *, strict: bool) -> list[str]:
    """(d) Verify all \\ref match a \\label, and in strict mode verify all figures/tables are referenced."""
    errors: list[str] = []
    labels: set[str] = set()
    tex_prose_files = [p for p in [report_dir / "main.tex", *_section_tex_files(report_dir)] if p.exists()]
    table_dir = report_dir / "generated" / "tables"
    table_files = sorted(table_dir.glob("*.tex")) if table_dir.exists() else []

    # Collect all labels across main.tex, sections/*.tex, and generated/tables/*.tex
    for tex_path in [*tex_prose_files, *table_files]:
        for raw_line in tex_path.read_text(encoding="utf-8").splitlines():
            code = strip_latex_comment(raw_line)
            for m in LABEL_RE.finditer(code):
                labels.add(m.group(1).strip())

    referenced_figs: set[str] = set()
    referenced_inputs: set[str] = set()

    for tex_path in tex_prose_files:
        rel = _rel_display(tex_path, report_dir)
        for line_no, raw_line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
            code = strip_latex_comment(raw_line)
            for m in REF_RE.finditer(code):
                ref_key = m.group(1).strip()
                if ref_key not in labels:
                    errors.append(
                        f"{rel}:{line_no}: [REFS] Dangling reference '\\ref{{{ref_key}}}' "
                        f"(no matching \\label)"
                    )
            for m in INCLUDEGRAPHICS_RE.finditer(code):
                inc = m.group(1).strip()
                referenced_figs.add(Path(inc).name)
                referenced_figs.add(Path(inc).stem)
            for m in INPUT_RE.finditer(code):
                inp = m.group(1).strip()
                referenced_inputs.add(Path(inp).name)
                referenced_inputs.add(Path(inp).stem)

    if strict:
        fig_dir = report_dir / "figures"
        if fig_dir.exists():
            for pdf_path in sorted(fig_dir.glob("*.pdf")):
                if pdf_path.name not in referenced_figs and pdf_path.stem not in referenced_figs:
                    errors.append(
                        f"{_rel_display(pdf_path, report_dir)}:0: [ASSETS] "
                        f"Figure PDF {pdf_path.name!r} is not included via \\includegraphics"
                    )
        for tpath in table_files:
            if tpath.name not in referenced_inputs and tpath.stem not in referenced_inputs:
                errors.append(
                    f"{_rel_display(tpath, report_dir)}:0: [ASSETS] "
                    f"Generated table {tpath.name!r} is not included via \\input"
                )

    return errors


def check_cleanliness_and_privacy(report_dir: Path, *, strict: bool) -> list[str]:
    """(e) Always enforce zero student IDs / PolyU emails / HF tokens; in strict mode zero TODO/TBD/XXX/FIXME."""
    errors: list[str] = []
    text_suffixes = {".tex", ".bib", ".md", ".json", ".txt", ".sty", ".cls", ".bst"}

    for path in sorted(report_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in text_suffixes:
            continue
        rel = _rel_display(path, report_dir)
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if STUDENT_ID_RE.search(line):
                errors.append(f"{rel}:{line_no}: [PRIVACY] Student ID pattern detected")
            if POLYU_EMAIL_RE.search(line):
                errors.append(f"{rel}:{line_no}: [PRIVACY] PolyU email pattern detected")
            if HF_TOKEN_RE.search(line):
                errors.append(f"{rel}:{line_no}: [PRIVACY] Hugging Face token pattern detected")

    if strict:
        prose_files = [p for p in [report_dir / "main.tex", *_section_tex_files(report_dir)] if p.exists()]
        for tex_path in prose_files:
            rel = _rel_display(tex_path, report_dir)
            for line_no, line in enumerate(tex_path.read_text(encoding="utf-8").splitlines(), start=1):
                m = STUB_MARKER_RE.search(line)
                if m:
                    errors.append(
                        f"{rel}:{line_no}: [CLEANLINESS] Unresolved marker {m.group(0)!r} in strict mode"
                    )

    return errors


def audit_paper(
    report_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    strict: bool = True,
    run_invariants: bool = True,
) -> dict[str, Any]:
    """Run all paper QA checks and return structured summary + error list."""
    report_dir = report_dir.resolve()
    errors: list[str] = []

    macro_errors, defined_macros = check_macros(report_dir)
    errors.extend(macro_errors)
    errors.extend(check_hardcoded_numbers(report_dir))
    errors.extend(check_citations(report_dir))
    errors.extend(check_references_and_assets(report_dir, strict=strict))
    errors.extend(check_cleanliness_and_privacy(report_dir, strict=strict))

    if run_invariants:
        inv_errors = check_invariants(repo_root=repo_root.resolve())
        for err in inv_errors:
            errors.append(f"repo:0: [INVARIANTS] {err}")

    return {
        "ok": len(errors) == 0,
        "strict": strict,
        "macro_count": len(defined_macros),
        "section_count": len(_section_tex_files(report_dir)),
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated QA auditor for the ACL ARR paper (macros, numbers, citations, refs, privacy, invariants)."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--strict",
        action="store_true",
        help="Strict publication gate (default): forbids TODO/TBD/XXX/FIXME and requires all figures/tables referenced.",
    )
    mode.add_argument(
        "--allow-stubs",
        action="store_true",
        help="Skeleton/draft mode: permits TODO markers and unreferenced figures/tables, while strictly enforcing macros, numbers, citations, refs, privacy, and invariants.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPO_ROOT / "report",
        help="Path to the report/ directory (default: <repo-root>/report).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root for invariant verification (default: project root).",
    )
    parser.add_argument(
        "--skip-invariants",
        action="store_true",
        help="Skip repository invariant check (intended for synthetic isolated tmp_path tests only).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    strict_mode = not args.allow_stubs
    result = audit_paper(
        report_dir=args.report_dir,
        repo_root=args.repo_root,
        strict=strict_mode,
        run_invariants=not args.skip_invariants,
    )
    if not result["ok"]:
        for err in result["errors"]:
            print(f"[PAPER AUDIT FAIL] {err}", file=sys.stderr)
        print(
            f"[PAPER AUDIT FAIL] {len(result['errors'])} issue(s) found "
            f"(mode={'strict' if strict_mode else 'allow-stubs'}).",
            file=sys.stderr,
        )
        return 1

    mode_label = "strict" if strict_mode else "allow-stubs"
    inv_label = "invariants OK" if not args.skip_invariants else "invariants skipped"
    print(
        f"[PAPER AUDIT OK] mode={mode_label} | {result['macro_count']} macros | "
        f"{result['section_count']} sections | macros, numbers, citations, refs, privacy, and {inv_label} passed."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
