#!/usr/bin/env bash
# Sync report/ cleanly to a sibling Overleaf Git mirror after passing audit_paper.py.
# Usage:
#   bash scripts/sync_overleaf.sh ["optional commit message"]
# Environment variables:
#   OVERLEAF_DIR  Path to Overleaf Git mirror (default: ../rag-study-overleaf)
#   AUDIT_FLAG    Flag passed to scripts/audit_paper.py (default: --allow-stubs)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

COMMIT_MSG="${1:-sync: update ACL report from report/acl-paper}"
OVERLEAF_DIR="${OVERLEAF_DIR:-$REPO_ROOT/../rag-study-overleaf}"
AUDIT_FLAG="${AUDIT_FLAG:---allow-stubs}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "rag" ]]; then
  echo "ERROR: Conda environment 'rag' is not active (CONDA_DEFAULT_ENV='${CONDA_DEFAULT_ENV:-}')." >&2
  echo "Activate it first with: conda activate rag" >&2
  exit 1
fi

if [[ ! -d "$OVERLEAF_DIR" || ! -d "$OVERLEAF_DIR/.git" ]]; then
  echo "ERROR: Overleaf Git mirror directory not found (or not a git repo): $OVERLEAF_DIR" >&2
  echo "" >&2
  echo "One-time setup instructions:" >&2
  echo "  1. Open your Overleaf project -> Menu -> Git -> copy the clone URL." >&2
  echo "  2. Clone it into the sibling mirror directory:" >&2
  echo "       git clone <OVERLEAF_GIT_URL> \"$OVERLEAF_DIR\"" >&2
  echo "  3. Re-run this script (or override the path via OVERLEAF_DIR=/path/to/mirror)." >&2
  exit 1
fi

echo "[OVERLEAF SYNC] Running paper audit ($AUDIT_FLAG)..."
HF_HUB_OFFLINE=1 python scripts/audit_paper.py "$AUDIT_FLAG"

echo "[OVERLEAF SYNC] Pulling latest commits from Overleaf ($OVERLEAF_DIR)..."
git -C "$OVERLEAF_DIR" pull --ff-only

echo "[OVERLEAF SYNC] Syncing report/ -> $OVERLEAF_DIR/..."
rsync -av --delete \
  --exclude='.git' \
  --exclude='.DS_Store' \
  --exclude='REPORT_RULES.md' \
  --exclude='OUTLINE.md' \
  --exclude='generated/macros_manifest.json' \
  report/ "$OVERLEAF_DIR/"

git -C "$OVERLEAF_DIR" add -A
if git -C "$OVERLEAF_DIR" diff --cached --quiet; then
  echo "[OVERLEAF SYNC OK] No changes detected; Overleaf mirror is already up to date."
  exit 0
fi

git -C "$OVERLEAF_DIR" commit -m "$COMMIT_MSG"
git -C "$OVERLEAF_DIR" push
echo "[OVERLEAF SYNC OK] Synced report/ -> $OVERLEAF_DIR and pushed."
