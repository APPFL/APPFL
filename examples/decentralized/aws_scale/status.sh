#!/usr/bin/env bash
# One line per agent: running or not, and the last line of its log.
#   ./status.sh <run>
set -uo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./status.sh <run>}
need_hosts "$RUN"
D="$(run_dir "$RUN")"

status_one() {
  # shellcheck disable=SC2046
  ssh $(ssh_opts "$RUN") "$REMOTE_USER@$2" "
    if pgrep -f '[r]un_site.py' > /dev/null; then s=running; else s=stopped; fi
    echo \"\$s | \$(grep -v '^\s*$' ~/adko_run.log 2>/dev/null | tail -1 | cut -c1-150)\""
}
each_host "$RUN" status_one > /dev/null || true
while IFS=$'\t' read -r idx _rest; do
  printf 'agent-%-4s %s\n' "$idx" "$(cat "$D/logs/status_one-$idx.out")"
done < "$D/hosts.tsv"
