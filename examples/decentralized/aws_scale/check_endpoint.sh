#!/usr/bin/env bash
# Before starting a run: from agent 0, log in with the client credentials and run one tiny task
# on the endpoint named in agent 0's config. Prints the identity and the endpoint's worker host.
#   ./check_endpoint.sh <run>
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./check_endpoint.sh <run>}
need_hosts "$RUN"
IP=$(awk -F'\t' '$1 == 0 { print $4 }' "$(run_dir "$RUN")/hosts.tsv")

# shellcheck disable=SC2046
ssh $(ssh_opts "$RUN") "$REMOTE_USER@$IP" "set -a; . ~/.gc_client.env; set +a
  . ~/$REMOTE_VENV/bin/activate
  python - <<'EOF'
from omegaconf import OmegaConf
from globus_compute_sdk import Client, Executor
from globus_compute_sdk.serialize import CombinedCode

def where():
    import socket, torch
    return socket.gethostname(), torch.cuda.device_count()

endpoint = OmegaConf.load('adko_node.yaml').evaluator_configs.remote.endpoint_id
client = Client(code_serialization_strategy=CombinedCode())
import os
print('identity :', os.environ['GLOBUS_COMPUTE_CLIENT_ID'] + '@clients.auth.globus.org (client credentials, accepted)')
print('endpoint :', endpoint)
with Executor(endpoint_id=endpoint, client=client) as gce:
    print('worker   : %s, visible GPUs: %d' % gce.submit(where).result(timeout=1800))
EOF"
