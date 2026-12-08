# Settings shared by every script in this folder. Each can be overridden from the environment,
# e.g.  INSTANCE_TYPE=t3.medium ./launch.sh s16 16
: "${AWS_PROFILE:=default}"
: "${AWS_REGION:=us-east-1}"
: "${AMI_ID:=ami-049ee1f25f5634722}"            # adko-agent-template: ~/APPFL + ~/venvs/appfl (Python 3.12, SDK 4.20.0)
: "${INSTANCE_TYPE:=t3.small}"
: "${KEY_NAME:=appflx-server}"
: "${PEM:=/Users/zilinghan/Documents/projects/appfl/aws/appflx-server.pem}"
: "${SECURITY_GROUP:=appflx_SG_useast1}"        # must allow inbound TCP 22 (ssh) and 50051 (gRPC)
: "${BRANCH:=daisy/demo-setup}"
# Local file with the Globus client credentials, copied to every agent. Not in git.
#   export GLOBUS_COMPUTE_CLIENT_ID="..."
#   export GLOBUS_COMPUTE_CLIENT_SECRET="..."
: "${GC_CLIENT_ENV:=/Users/zilinghan/Documents/projects/appfl/aws/gc_client.env}"

REMOTE_USER=ubuntu
REMOTE_APPFL=APPFL          # relative to the remote home directory
REMOTE_VENV=venvs/appfl

SCALE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_dir() { echo "$SCALE_DIR/runs/$1"; }

aws_() { aws --profile "$AWS_PROFILE" --region "$AWS_REGION" "$@"; }

ssh_opts() {
  echo -i "$PEM" -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new \
    -o UserKnownHostsFile="$(run_dir "$1")/known_hosts" -o LogLevel=ERROR
}

# each_host <run> <function>: call `<function> <index> <public ip>` for every agent, all in parallel.
# Each call's output goes to runs/<run>/logs/<function>-<index>.out; returns the number that failed.
each_host() {
  local run=$1 fn=$2 dir pids=() idxs=() fail=0 i
  dir="$(run_dir "$run")"
  mkdir -p "$dir/logs"
  while IFS=$'\t' read -r idx _region _iid pub _priv; do
    "$fn" "$idx" "$pub" > "$dir/logs/$fn-$idx.out" 2>&1 &
    pids+=($!); idxs+=("$idx")
  done < "$dir/hosts.tsv"
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      fail=$((fail + 1)); echo "  agent-${idxs[$i]}: FAILED (see logs/$fn-${idxs[$i]}.out)"
    fi
  done
  echo "$fn: $(( ${#pids[@]} - fail )) ok, $fail failed"
  return "$fail"
}

need_hosts() {
  [[ -f "$(run_dir "$1")/hosts.tsv" ]] || { echo "no runs/$1/hosts.tsv; run ./launch.sh $1 <N> first" >&2; exit 1; }
}
