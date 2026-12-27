#!/usr/bin/env bash
# Durable storage for forecasts: the "prediction-records" branch.
#
#   scripts/record_store.sh load   copy stored records into the working tree
#   scripts/record_store.sh save   commit new records (existing ones can't change)
#
# Used by .github/workflows/predict.yml. The branch holds only our own forecasts,
# the download manifest and the run status: never raw data or models.
set -euo pipefail

BRANCH=prediction-records
STORE=.record-store
LOCAL=reports/predictions

load() {
  if git ls-remote --exit-code --heads origin "$BRANCH" > /dev/null; then
    git fetch --quiet origin "$BRANCH"
    git worktree add --quiet -B "$BRANCH" "$STORE" FETCH_HEAD
  else
    git worktree add --quiet --orphan -b "$BRANCH" "$STORE"
  fi
  mkdir -p "$LOCAL/records" "$STORE/records"
  cp -R "$STORE/records/." "$LOCAL/records/"
}

save() {
  cp -R "$LOCAL/records/." "$STORE/records/"
  cp "$LOCAL/last_refresh.json" data/raw/download_manifest.json "$STORE/"
  cd "$STORE"
  git add -A
  if [ -n "$(git diff --cached --name-only --diff-filter=MRT -- records)" ] ||
     [ -n "$(git diff --cached --name-only --diff-filter=D -- records)" ]; then
    echo "An existing forecast was changed or removed: nothing is stored." >&2
    exit 1
  fi
  if git diff --cached --quiet; then
    echo "Nothing new to store."
    return
  fi
  git commit --quiet -m "Forecasts $(date -u +%Y-%m-%dT%H:%MZ)"
  git push --quiet origin "$BRANCH"
}

case "${1:-}" in
  load | save) "$1" ;;
  *) echo "usage: $0 load|save" >&2; exit 2 ;;
esac
