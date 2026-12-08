#!/usr/bin/env bash
# Start the ADKO site on every agent of a run, in the background. Output: ~/adko_run.log on each.
#   ./start.sh <run>
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./start.sh <run>}
need_hosts "$RUN"

start_one() {
  # shellcheck disable=SC2046
  ssh $(ssh_opts "$RUN") "$REMOTE_USER@$2" "
    if pgrep -f '[r]un_site.py' > /dev/null; then echo 'already running'; exit 1; fi
    cd ~/$REMOTE_APPFL/examples
    set -a; . ~/.gc_client.env; set +a
    . ~/$REMOTE_VENV/bin/activate
    site=run_site; setsid nohup python -u decentralized/grpc/\$site.py --config ~/adko_node.yaml > ~/adko_run.log 2>&1 < /dev/null &
    sleep 2; pgrep -f '[r]un_site.py' > /dev/null && echo started"
}
each_host "$RUN" start_one
echo "watch it with: ./status.sh $RUN"
