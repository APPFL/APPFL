#!/usr/bin/env bash
# Terminate every instance tagged Experiment=adko-<run>. Collect the logs first.
#   ./teardown.sh <run>
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./teardown.sh <run>}
IDS=$(aws_ ec2 describe-instances \
  --filters "Name=tag:Experiment,Values=adko-$RUN" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text)
[[ -n "$IDS" ]] || { echo "no instances tagged Experiment=adko-$RUN in $AWS_REGION"; exit 0; }
echo "will terminate $(echo "$IDS" | wc -w | tr -d ' ') instances: $IDS"
read -r -p "type the run name ($RUN) to confirm: " answer
[[ "$answer" == "$RUN" ]] || { echo "not confirmed; nothing terminated"; exit 1; }
# shellcheck disable=SC2086
aws_ ec2 terminate-instances --instance-ids $IDS --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
mv "$(run_dir "$RUN")/hosts.tsv" "$(run_dir "$RUN")/hosts.terminated.tsv" 2>/dev/null || true
