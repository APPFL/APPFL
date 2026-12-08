#!/usr/bin/env bash
# Stop the ADKO site on every agent of a run (the instances keep running).
#   ./stop.sh <run>
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./stop.sh <run>}
need_hosts "$RUN"

stop_one() {
  # shellcheck disable=SC2046
  ssh $(ssh_opts "$RUN") "$REMOTE_USER@$2" "pkill -f '[r]un_site.py' && echo stopped || echo 'was not running'"
}
each_host "$RUN" stop_one
