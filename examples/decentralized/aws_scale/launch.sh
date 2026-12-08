#!/usr/bin/env bash
# Start N agent instances from the ADKO AMI and record them in runs/<run>/hosts.tsv.
#   ./launch.sh <run> <N>          e.g.  ./launch.sh s16 16
# hosts.tsv columns: agent index (= AMI launch index), region, instance id, public ip, private ip.
set -euo pipefail
source "$(dirname "$0")/config.sh"

RUN=${1:?usage: ./launch.sh <run> <N>}
N=${2:?usage: ./launch.sh <run> <N>}
D="$(run_dir "$RUN")"
[[ -e "$D/hosts.tsv" ]] && { echo "$D/hosts.tsv already exists: pick another run name, or ./teardown.sh $RUN first"; exit 1; }
mkdir -p "$D/logs"

SG_ID=$(aws_ ec2 describe-security-groups --filters "Name=group-name,Values=$SECURITY_GROUP" \
  --query 'SecurityGroups[0].GroupId' --output text)
[[ "$SG_ID" == sg-* ]] || { echo "security group $SECURITY_GROUP not found in $AWS_REGION"; exit 1; }
VPC_ID=$(aws_ ec2 describe-security-groups --group-ids "$SG_ID" --query 'SecurityGroups[0].VpcId' --output text)
# A subnet of that VPC that hands out public IPs; set SUBNET_ID to choose one yourself.
SUBNET_ID=${SUBNET_ID:-$(aws_ ec2 describe-subnets \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=map-public-ip-on-launch,Values=true" \
  --query 'Subnets[0].SubnetId' --output text)}
[[ "$SUBNET_ID" == subnet-* ]] || { echo "no public subnet found in $VPC_ID; set SUBNET_ID"; exit 1; }
echo "launching $N x $INSTANCE_TYPE from $AMI_ID in $AWS_REGION ($SUBNET_ID, $SG_ID)"

# --count N is all-or-nothing: either every instance starts, or none does.
IDS=$(aws_ ec2 run-instances --image-id "$AMI_ID" --count "$N" --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" \
  --network-interfaces "DeviceIndex=0,SubnetId=$SUBNET_ID,Groups=$SG_ID,AssociatePublicIpAddress=true" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=adko-$RUN},{Key=Experiment,Value=adko-$RUN}]" \
  --query 'Instances[].InstanceId' --output text)
echo "$IDS" | tr '\t' '\n' > "$D/instance_ids.txt"
echo "started: $(wc -l < "$D/instance_ids.txt" | tr -d ' ') instances; waiting until they are running"

# shellcheck disable=SC2086
aws_ ec2 wait instance-running --instance-ids $IDS
# shellcheck disable=SC2086
aws_ ec2 describe-instances --instance-ids $IDS \
  --query 'Reservations[].Instances[].[AmiLaunchIndex,InstanceId,PublicIpAddress,PrivateIpAddress]' --output text \
  | sort -n | awk -v r="$AWS_REGION" 'BEGIN { OFS = "\t" } { print $1, r, $2, $3, $4 }' > "$D/hosts.tsv"

while IFS=$'\t' read -r idx _r iid _pub _priv; do
  aws_ ec2 create-tags --resources "$iid" --tags "Key=Name,Value=adko-$RUN-$idx" "Key=AgentIndex,Value=$idx"
done < "$D/hosts.tsv"
cat "$D/hosts.tsv"

# sshd comes up a little after "running".
wait_ssh() {
  local t
  for t in $(seq 1 30); do
    # shellcheck disable=SC2046
    ssh $(ssh_opts "$RUN") "$REMOTE_USER@$2" true 2>/dev/null && return 0
    sleep 10
  done
  return 1
}
each_host "$RUN" wait_ssh
echo "next: python make_configs.py $RUN   then   ./setup.sh $RUN"
