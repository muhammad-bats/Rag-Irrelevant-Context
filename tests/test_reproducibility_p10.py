"""Reproducibility, cleanup, Makefile, README, and privacy audit tests for P10.

Verifies:
1. `Tasks_Chan/` has been removed from the working tree and no active script or test
   imports or references `Tasks_Chan`.
2. `README.md` contains all 5 mandatory DSAI 4207 reproducibility sections, the
   `unsloth/Meta-Llama-3.1-8B-Instruct` community mirror & license disclosure,
   the AI-tool disclosure (Claude + Gemini Argon 4 via Antigravity IDE), exact
   data/model SHA-256 / commit digests, and exact empirical numbers matching
   `results/analysis/analysis_report.md`.
3. `Makefile` defines `.PHONY` and target rules for `check_env`, `invariants`,
   `test`, `build_inputs`, `pilot`, `grid`, and `figures`.
4. `scripts/fresh_clone_check.sh` exists, has valid bash syntax, and enforces
   offline execution (`HF_HUB_OFFLINE=1`) across `check_env`, `invariants`,
   `test`, and `figures`.
5. Privacy grep across all git-tracked files finds zero matches for student IDs
   (`[0-9]{8}[A-Z]`), PolyU email addresses (`@.*polyu\\.hk`), or Hugging Face
   tokens (`hf_[A-Za-z0-9]{20,}`).
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
MAKEFILE_PATH = REPO_ROOT / "Makefile"
ANALYSIS_REPORT_PATH = REPO_ROOT / "results" / "analysis" / "analysis_report.md"
FRESH_CLONE_SCRIPT = REPO_ROOT / "scripts" / "fresh_clone_check.sh"
THIS_TEST_REL = "tests/test_reproducibility_p10.py"


def _git_tracked_files() -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
        capture_output=True,
        text=False,
        check=True,
    )
    return [p for p in proc.stdout.decode("utf-8").split("\0") if p]


def test_tasks_chan_purged_and_unreferenced() -> None:
    """`Tasks_Chan/` must not exist in the working tree or be referenced by active scripts/tests."""
    legacy_dir = REPO_ROOT / ("Tasks_" + "Chan")
    assert not legacy_dir.exists(), f"Legacy directory still exists on disk: {legacy_dir}"

    tracked = _git_tracked_files()
    legacy_prefix = "Tasks_" + "Chan/"
    tracked_legacy = [p for p in tracked if p.startswith(legacy_prefix)]
    assert tracked_legacy == [], f"Legacy files still tracked by git: {tracked_legacy}"

    token = "Tasks_" + "Chan"
    offenders: list[str] = []
    for rel in tracked:
        if rel == THIS_TEST_REL:
            continue
        if not (rel.startswith("src/") or rel.startswith("scripts/") or rel.startswith("tests/")):
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if token in text:
            offenders.append(rel)
    assert offenders == [], f"Active code/tests still reference {token}: {offenders}"


def test_readme_contains_all_required_sections_disclosures_and_exact_numbers() -> None:
    """`README.md` covers all 5 reproducibility sections, disclosures, and exact report numbers."""
    assert README_PATH.exists(), "README.md is missing"
    assert ANALYSIS_REPORT_PATH.exists(), "results/analysis/analysis_report.md is missing"

    readme = README_PATH.read_text(encoding="utf-8")
    report = ANALYSIS_REPORT_PATH.read_text(encoding="utf-8")

    # 1. All 5 mandatory reproducibility sections
    required_headings = (
        "How to Install Dependencies",
        "How to Obtain the Data",
        "How to Reproduce the Main Experiment",
        "How to Reproduce the Main Results, Tables, and Figures",
        "Pretrained Models, Licences, & Provenance",
        "Repository Structure",
        "Responsible Use & AI-Tool Disclosure",
    )
    for heading in required_headings:
        assert heading in readme, f"README.md missing required section heading: {heading!r}"

    # 2. Key environment, data, pipeline, and provenance items
    required_tokens = (
        "environment.yml",
        "requirements.txt",
        "requirements-mac.txt",
        "mlx==0.32.4",
        "mlx-lm==0.32.2",
        "src/omp_guard.py",
        "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
        "CC BY-SA 4.0",
        "prereg-v1",
        "make check_env",
        "make build_inputs",
        "make pilot",
        "make grid",
        "make figures",
        "make invariants",
        "make test",
        "scripts/fresh_clone_check.sh",
        "caffeinate -i",
        "HF_HUB_OFFLINE=1",
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
        "unsloth/Meta-Llama-3.1-8B-Instruct",
        "a2856192dd7c25b842431f39c179a6c2c2f627d1",
        "Llama 3.1 Community License",
        "--q-bits 4",
        "--q-group-size 64",
    )
    for tok in required_tokens:
        assert tok in readme, f"README.md missing required reproducibility token: {tok!r}"

    # 3. Llama mirror disclosure & AI-tool disclosure
    assert "declined" in readme.lower() and "unsloth/Meta-Llama-3.1-8B-Instruct" in readme
    assert "Claude" in readme and "Anthropic" in readme
    assert "Gemini Argon 4" in readme and "Antigravity IDE" in readme

    # 4. Exact empirical numbers must exist in BOTH analysis_report.md and README.md
    exact_empirical_strings = (
        # Qwen3-8B H1 primary verdict & dose-response
        "71.00 [66.80, 75.00]",
        "63.20 [59.27, 67.07]",
        "67.13 [63.20, 70.87]",
        "+7.80 [+4.73, +10.93]",
        "+3.87 [+0.87, +6.87]",
        "+3.93 [+2.00, +6.00]",
        "10.40 [7.80, 13.20]",
        # Qwen3-4B scale contrast
        "9.80 [7.20, 12.40]",
        "65.40 [61.20, 69.60]",
        "54.67 [50.60, 58.60]",
        "62.53 [58.53, 66.40]",
        "+10.73 [+7.40, +14.00]",
        "+2.87 [-0.07, +5.67]",
        "+7.87 [+5.47, +10.33]",
        # Llama-3.1-8B-Instruct family contrast
        "13.00 [10.20, 16.00]",
        "68.80 [64.80, 72.80]",
        "51.80 [47.93, 55.67]",
        "54.60 [50.67, 58.47]",
        "+17.00 [+13.67, +20.40]",
        "+14.20 [+11.00, +17.47]",
        "+2.80 [+0.47, +5.13]",
        # Exploratory contrasts
        "-9.20",
        "-10.33",
        "+3.54",
    )
    for num_str in exact_empirical_strings:
        assert num_str in report, (
            f"Sanity check failed: {num_str!r} not found in results/analysis/analysis_report.md"
        )
        assert num_str in readme, (
            f"README.md missing exact empirical number {num_str!r} from analysis_report.md"
        )


def test_makefile_defines_all_required_targets() -> None:
    """`Makefile` defines `.PHONY` and rules for all 7 required targets."""
    assert MAKEFILE_PATH.exists(), "Makefile is missing"
    makefile_text = MAKEFILE_PATH.read_text(encoding="utf-8")

    required_targets = (
        "check_env",
        "invariants",
        "test",
        "build_inputs",
        "pilot",
        "grid",
        "figures",
    )

    phony_lines = [
        line for line in makefile_text.splitlines() if line.strip().startswith(".PHONY:")
    ]
    assert phony_lines, "Makefile is missing a .PHONY declaration"
    phony_combined = " ".join(phony_lines)

    for target in required_targets:
        assert re.search(rf"\b{re.escape(target)}\b", phony_combined), (
            f"Target {target!r} missing from .PHONY in Makefile"
        )
        assert re.search(rf"(?m)^{re.escape(target)}\s*:", makefile_text), (
            f"Target rule '{target}:' missing from Makefile"
        )

    # Verify target command wiring
    assert "scripts/check_env.py" in makefile_text
    assert "scripts/check_invariants.py" in makefile_text
    assert "pytest" in makefile_text
    assert "scripts/make_sampling_frame.py" in makefile_text
    assert "scripts/retrieve_hard_candidates.py" in makefile_text
    assert "scripts/build_inputs.py" in makefile_text
    assert "scripts/freeze_inputs.py" in makefile_text
    assert "scripts/run_units.py" in makefile_text
    assert "scripts/evaluate_pilot.py" in makefile_text
    assert "scripts/run_grid.py --ranks R1 R2 R3 R4 R5" in makefile_text
    assert "scripts/run_analysis.py" in makefile_text


def test_fresh_clone_check_script_exists_and_valid_syntax() -> None:
    """`scripts/fresh_clone_check.sh` exists, is valid bash, and invokes all 4 targets offline."""
    assert FRESH_CLONE_SCRIPT.exists(), f"Missing {FRESH_CLONE_SCRIPT}"
    script_text = FRESH_CLONE_SCRIPT.read_text(encoding="utf-8")

    for required in (
        "mktemp -d",
        "prereg-v1",
        "HF_HUB_OFFLINE=1",
        "make check_env",
        "make invariants",
        "make test",
        "make figures",
        "[FRESH CLONE CHECK OK]",
    ):
        assert required in script_text, (
            f"scripts/fresh_clone_check.sh missing required snippet: {required!r}"
        )

    proc = subprocess.run(
        ["bash", "-n", str(FRESH_CLONE_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed on fresh_clone_check.sh: {proc.stderr}"


def test_privacy_audit_zero_matches_across_git_tracked_files() -> None:
    """Assert zero student IDs, PolyU emails, or HF tokens in any git-tracked file."""
    # Construct patterns dynamically so this test file itself never self-matches literal tokens.
    student_id_pat = re.compile(r"\b[0-9]{8}[A-Z]\b")
    polyu_email_pat = re.compile(r"@[A-Za-z0-9._-]*" + r"polyu\.hk", re.IGNORECASE)
    hf_token_pat = re.compile(r"\b" + "hf_" + r"[A-Za-z0-9]{20,}\b")

    violations: list[str] = []
    for rel in _git_tracked_files():
        if rel == THIS_TEST_REL:
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            # Exclude UTC timestamp run IDs of the form grid_YYYYMMDDTHHMMSSZ_<hex>
            scrubbed_line = re.sub(r"grid_20[0-9]{6}T[0-9]{6}Z_[0-9a-f]{8}", "", line)
            if student_id_pat.search(scrubbed_line):
                violations.append(f"{rel}:{line_no}: student_id pattern match")
            if polyu_email_pat.search(line):
                violations.append(f"{rel}:{line_no}: polyu.hk email pattern match")
            if hf_token_pat.search(line):
                violations.append(f"{rel}:{line_no}: Hugging Face token pattern match")

    assert violations == [], f"Privacy audit found forbidden patterns: {violations}"
