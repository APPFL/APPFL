# ADKO scaling runs on AWS EC2

N ADKO agents, one per EC2 instance, in a ring where each agent's neighbors are a fixed fraction
(25%) of all agents: i ± 1 … i ± N/8. Every training run goes to one Globus Compute endpoint.
The question is accuracy against N, not latency: with more agents (and so more neighbors), do
agents reach a target accuracy in fewer rounds, or end with better accuracy?

Fair comparison across N: every agent has the same data budget (an IID shard of 8,000 CIFAR-10
images, 6,400 train / 1,600 validation), the same training budget (20 rounds of one 10-epoch
training run) and the same threshold. Agent i's shard is the same in every run size.

## One-time setup

- **AWS CLI** working on this laptop for profile `default` (`aws sts get-caller-identity`).
- **Globus client credentials** in `/Users/zilinghan/Documents/projects/appfl/aws/gc_client.env`
  (`chmod 600`, never in git):

      export GLOBUS_COMPUTE_CLIENT_ID="..."
      export GLOBUS_COMPUTE_CLIENT_SECRET="..."

- **Endpoint** started on Polaris with the same two variables, so the client identity owns it
  (`f6194403-0c4a-4254-8b8f-d36c55ca5f9c`), with `max_workers_per_node: 8` and
  `available_accelerators: 8` (two tasks per A100).
- Paths and names are in `config.sh`; override any of them from the environment.

## A run

    cd examples/decentralized/aws_scale
    ./launch.sh s16 16                  # 16 x t3.small from the AMI -> runs/s16/hosts.tsv
    python make_configs.py s16          # runs/s16/configs/node_<i>.yaml (--tau, --rounds, ...)
    ./setup.sh s16                      # branch, config and credentials onto every agent
    ./check_endpoint.sh s16             # one tiny task from agent 0: identity + endpoint OK
    ./start.sh s16
    ./status.sh s16                     # repeat until every agent says "stopped"
    ./collect.sh s16
    python analyze.py s16 --tau 0.45
    ./teardown.sh s16                   # terminates the instances (asks to confirm)

`./stop.sh s16` stops the agents without terminating the instances; fix the configs with
`make_configs.py` and `./setup.sh`, then `./start.sh` again.

Compare run sizes with `python analyze.py s16 s32 --tau 0.45 --plot`.

## Notes

- Agents reach each other on their public IPs, port 50051, which `appflx_SG_useast1` allows.
  That also works across regions later; `hosts.tsv` already records each agent's region.
- `runs/` (hosts, configs, logs) stays out of git.
- 128 agents x 2 vCPUs = 256 vCPUs against the account's on-demand quota (267, of which some
  is in use): request more before that run.
