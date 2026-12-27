#!/usr/bin/env bash
# Daily job on the server: refresh, then back up the forecast records.
# Records can't be recreated, so they are backed up even if the refresh failed.
set -uo pipefail
cd "$(dirname "$0")/.."

docker compose run --rm -T refresh
status=$?

mkdir -p backups
file="backups/predictions-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
if docker compose run --rm -T refresh tar cz -C reports/predictions . > "$file.part"; then
  mv "$file.part" "$file"
  echo "Backed up to $file"
else
  echo "Backup failed" >&2
  status=1
fi
exit "$status"
