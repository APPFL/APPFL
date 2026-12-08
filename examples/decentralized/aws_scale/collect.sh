#!/usr/bin/env bash
# Copy every agent's log to runs/<run>/agent_logs/agent-<i>.log.
#   ./collect.sh <run>
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./collect.sh <run>}
need_hosts "$RUN"
D="$(run_dir "$RUN")"
mkdir -p "$D/agent_logs"

collect_one() {
  # shellcheck disable=SC2046
  scp $(ssh_opts "$RUN") "$REMOTE_USER@$2:adko_run.log" "$D/agent_logs/agent-$1.log"
}
each_host "$RUN" collect_one
echo "next: python analyze.py $RUN --tau <target>"
