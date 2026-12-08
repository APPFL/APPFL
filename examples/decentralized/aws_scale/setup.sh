#!/usr/bin/env bash
# Prepare every agent of a run: check out the branch, copy its config and the Globus client
# credentials. Safe to repeat, e.g. after editing the configs.
#   ./setup.sh <run>
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./setup.sh <run>}
need_hosts "$RUN"
D="$(run_dir "$RUN")"
[[ -d "$D/configs" ]] || { echo "no configs yet: python make_configs.py $RUN"; exit 1; }
[[ -f "$GC_CLIENT_ENV" ]] || { echo "missing $GC_CLIENT_ENV (GLOBUS_COMPUTE_CLIENT_ID / _SECRET)"; exit 1; }

setup_one() {
  local idx=$1 ip=$2
  # shellcheck disable=SC2046
  scp $(ssh_opts "$RUN") "$D/configs/node_$idx.yaml" "$REMOTE_USER@$ip:adko_node.yaml"
  # shellcheck disable=SC2046
  scp $(ssh_opts "$RUN") "$GC_CLIENT_ENV" "$REMOTE_USER@$ip:.gc_client.env"
  # shellcheck disable=SC2046
  ssh $(ssh_opts "$RUN") "$REMOTE_USER@$ip" "set -e
    chmod 600 ~/.gc_client.env
    cd ~/$REMOTE_APPFL
    git fetch -q origin $BRANCH
    git checkout -q $BRANCH
    git pull -q --ff-only origin $BRANCH
    git log --oneline -1
    free -m | awk '/Mem:/ { print \"memory MB:\", \$2 }'"
}
each_host "$RUN" setup_one
echo "commits on the agents (should all match):"
grep -h -v '^memory' "$D"/logs/setup_one-*.out | sort | uniq -c
echo "next: ./check_endpoint.sh $RUN   then   ./start.sh $RUN"
