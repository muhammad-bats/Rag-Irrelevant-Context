#!/usr/bin/env bash
# Automated fresh-clone reproducibility verifier (P10, Rule R8).
# Clones the local repository into a temporary directory where git-ignored
# data/raw/, models/, and scratch/ are absent, ensures the prereg-v1 tag is
# present, activates/uses the 'rag' conda environment with HF_HUB_OFFLINE=1,
# and runs:
#   1. make check_env
#   2. make invariants
#   3. make test
#   4. make figures
# Cleans up the temporary directory on exit and prints [FRESH CLONE CHECK OK].

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/rag_study_fresh_clone.XXXXXX")"
CLONE_DIR="${TMP_ROOT}/repo"

cleanup() {
    if [[ -n "${TMP_ROOT:-}" && -d "${TMP_ROOT}" ]]; then
        rm -rf "${TMP_ROOT}"
    fi
}
trap cleanup EXIT

echo "[fresh_clone_check] Cloning local repository into ${CLONE_DIR} ..."
git clone --quiet --no-hardlinks "${REPO_ROOT}" "${CLONE_DIR}"

# Ensure current branch/HEAD and the prereg-v1 tag are present in the fresh clone.
CURRENT_HEAD="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
git -C "${CLONE_DIR}" checkout --quiet "${CURRENT_HEAD}"
git -C "${CLONE_DIR}" fetch --tags --quiet "${REPO_ROOT}"

if ! git -C "${CLONE_DIR}" rev-parse -q --verify "refs/tags/prereg-v1" >/dev/null; then
    echo "ERROR: Tag 'prereg-v1' is missing in fresh clone." >&2
    exit 1
fi

# If the working tree has uncommitted staged/unstaged changes (e.g., during pre-commit
# verification), mirror tracked/working-tree files into the clone while keeping
# git-ignored data/raw/, models/, and scratch/ strictly absent.
if [[ -n "$(git -C "${REPO_ROOT}" status --porcelain)" ]]; then
    echo "[fresh_clone_check] Syncing uncommitted working-tree changes into fresh clone ..."
    while IFS= read -r -d '' entry; do
        status="${entry:0:2}"
        rel_path="${entry:3}"
        if [[ "${status}" == *"D"* ]]; then
            git -C "${CLONE_DIR}" rm -rf --quiet --ignore-unmatch "${rel_path}" || true
            rm -rf "${CLONE_DIR}/${rel_path}"
            rmdir "$(dirname "${CLONE_DIR}/${rel_path}")" 2>/dev/null || true
        elif [[ -e "${REPO_ROOT}/${rel_path}" ]]; then
            mkdir -p "$(dirname "${CLONE_DIR}/${rel_path}")"
            cp -R "${REPO_ROOT}/${rel_path}" "${CLONE_DIR}/${rel_path}"
        fi
    done < <(git -C "${REPO_ROOT}" status --porcelain -z)
fi

# Explicitly verify that git-ignored directories are absent in the fresh clone.
rm -rf "${CLONE_DIR}/data/raw" "${CLONE_DIR}/models" "${CLONE_DIR}/scratch"
if [[ -e "${CLONE_DIR}/data/raw" || -e "${CLONE_DIR}/models" ]]; then
    echo "ERROR: data/raw or models exists in fresh clone." >&2
    exit 1
fi

# Activate or resolve the 'rag' conda environment.
if [[ "${CONDA_DEFAULT_ENV:-}" != "rag" ]]; then
    CONDA_BASE=""
    if command -v conda >/dev/null 2>&1; then
        CONDA_BASE="$(conda info --base 2>/dev/null || true)"
    fi
    if [[ -z "${CONDA_BASE}" && -d "${HOME}/miniforge3" ]]; then
        CONDA_BASE="${HOME}/miniforge3"
    elif [[ -z "${CONDA_BASE}" && -d "${HOME}/miniconda3" ]]; then
        CONDA_BASE="${HOME}/miniconda3"
    elif [[ -z "${CONDA_BASE}" && -d "/opt/homebrew/Caskroom/miniforge/base" ]]; then
        CONDA_BASE="/opt/homebrew/Caskroom/miniforge/base"
    fi
    if [[ -n "${CONDA_BASE}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "${CONDA_BASE}/etc/profile.d/conda.sh"
        conda activate rag
    elif [[ -n "${CONDA_BASE}" && -d "${CONDA_BASE}/envs/rag/bin" ]]; then
        export PATH="${CONDA_BASE}/envs/rag/bin:${PATH}"
        export CONDA_DEFAULT_ENV="rag"
        export CONDA_PREFIX="${CONDA_BASE}/envs/rag"
    fi
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "rag" ]]; then
    echo "ERROR: Could not activate 'rag' conda environment." >&2
    exit 1
fi

unset KMP_DUPLICATE_LIB_OK || true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "${CLONE_DIR}"

echo "[fresh_clone_check] 1/4 Running 'make check_env' ..."
make check_env

echo "[fresh_clone_check] 2/4 Running 'make invariants' ..."
make invariants

echo "[fresh_clone_check] 3/4 Running 'make test' ..."
make test

echo "[fresh_clone_check] 4/4 Running 'make figures' ..."
make figures

# Verify all expected analysis outputs exist and are non-empty after 'make figures'.
REQUIRED_OUTPUTS=(
    "results/analysis/dose_response_summary.csv"
    "results/analysis/h1_primary_verdict.csv"
    "results/analysis/exploratory_contrasts_holm.csv"
    "results/analysis/mechanism_diagnostics.csv"
    "results/analysis/flipped_items.csv"
    "results/analysis/flipped_items_review.md"
    "results/analysis/analysis_report.md"
    "results/analysis/fig1_dose_response.png"
    "results/analysis/fig1_dose_response.pdf"
    "results/analysis/fig1b_dose_response_f1.png"
    "results/analysis/fig1b_dose_response_f1.pdf"
    "results/analysis/fig2_primary_h1_qwen3_8b.png"
    "results/analysis/fig2_primary_h1_qwen3_8b.pdf"
    "results/analysis/fig3_scale_and_family_contrasts.png"
    "results/analysis/fig3_scale_and_family_contrasts.pdf"
    "results/analysis/fig4_closed_book_stratification.png"
    "results/analysis/fig4_closed_book_stratification.pdf"
)

for rel in "${REQUIRED_OUTPUTS[@]}"; do
    if [[ ! -s "${CLONE_DIR}/${rel}" ]]; then
        echo "ERROR: Expected non-empty analysis output missing in fresh clone: ${rel}" >&2
        exit 1
    fi
done

echo "[FRESH CLONE CHECK OK]"
