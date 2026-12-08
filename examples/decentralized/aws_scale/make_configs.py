"""Write one ADKO site config per agent of a scaling run, from runs/<run>/hosts.tsv.

Every agent of every run size gets the same problem, so runs of different N compare fairly:

- the same per-agent data: an IID shard of ``--shard-size`` CIFAR-10 training images. Shards
  are drawn one after another from one seeded RNG, so agent i's shard is identical whatever N
  is (the 16-agent run is the first 16 agents of the 128-agent run). Shards may overlap; agents
  never exchange data, so that does not leak anything between them;
- the same budget: ``--rounds`` rounds, one ``--n-epochs`` training run per round;
- a ring with a fixed fraction of the agents as neighbors: agent i talks to i +- 1 .. i +- k,
  k = connectivity * N / 2 (N=16: 4 neighbors, N=32: 8, N=128: 32).

    python make_configs.py s16                     # after ./launch.sh s16 16
    python make_configs.py s16 --tau 0.45 --rounds 20
"""

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "resources/configs/cifar10/anl_isu/node_0.yaml"

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("--connectivity", type=float, default=0.25)
parser.add_argument("--shard-size", type=int, default=8000)
parser.add_argument("--n-epochs", type=int, default=10, help="training epochs per evaluation")
parser.add_argument("--rounds", type=int, default=20)
parser.add_argument("--tau", type=float, default=0.40, help="ADKO success threshold")
parser.add_argument(
    "--scale", type=float, default=None, help="token advantage = |accuracy - tau| / scale (base config: 0.5)"
)
parser.add_argument("--gamma", type=float, default=None, help="weight on peers' failures (base config: 32)")
parser.add_argument("--sigma-s", type=float, default=None, help="similarity bandwidth (base config: 0.5)")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--endpoint", default="f6194403-0c4a-4254-8b8f-d36c55ca5f9c")
parser.add_argument(
    "--endpoint-appfl",
    default="/eagle/tpc/zilinghan/appfl/APPFL",
    help="the APPFL checkout as the endpoint sees it",
)
parser.add_argument(
    "--data-dir", default="/eagle/tpc/zilinghan/appfl/APPFL/examples/datasets/RawData"
)
parser.add_argument(
    "--wait-hours",
    type=float,
    default=4.0,
    help="how long an agent waits for one evaluation, and for a peer, before giving up",
)
parser.add_argument(
    "--peer-ip",
    choices=["public", "private"],
    default="public",
    help="private works only when every agent is in one VPC",
)
args = parser.parse_args()

run_dir = HERE / "runs" / args.run
hosts = []
for line in (run_dir / "hosts.tsv").read_text().splitlines():
    idx, region, iid, pub, priv = line.split("\t")
    hosts.append({"index": int(idx), "region": region, "instance": iid, "public": pub, "private": priv})
hosts.sort(key=lambda h: h["index"])
n = len(hosts)
assert [h["index"] for h in hosts] == list(range(n)), "hosts.tsv must hold indices 0..N-1"

k = round(args.connectivity * n)
if k % 2:
    raise SystemExit(f"connectivity {args.connectivity} x N {n} = {k} neighbors; a symmetric ring needs an even number")
half = min(k // 2, (n - 1) // 2)


def ring(i):
    near = {(i + d) % n for d in range(1, half + 1)} | {(i - d) % n for d in range(1, half + 1)}
    return sorted(near - {i})


base = OmegaConf.load(BASE)
out_dir = run_dir / "configs"
out_dir.mkdir(parents=True, exist_ok=True)
for h in hosts:
    i = h["index"]
    cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=False))
    cfg.node_id = f"agent-{i}"
    cfg.seed = args.seed
    cfg.node_index = i
    cfg.num_epochs = args.rounds
    cfg.logging_output_dirname = f"./output/{args.run}"
    peers = ring(i)
    cfg.neighbors = {
        "mode": "explicit",
        "send_to": [f"agent-{j}" for j in peers],
        "recv_from": [{"node_id": f"agent-{j}", "server_uri": f"{hosts[j][args.peer_ip]}:50051"} for j in peers],
    }
    wait = int(args.wait_hours * 3600)
    cfg.comm_configs.grpc_configs.connect_timeout = wait
    cfg.comm_configs.grpc_configs.wait_timeout = wait
    cfg.algorithm_configs.baseline.baseline_kwargs.threshold = args.tau
    if args.scale is not None:
        cfg.algorithm_configs.baseline.baseline_kwargs.scale = args.scale
    if args.gamma is not None:
        cfg.algorithm_configs.weights.gamma = args.gamma
    if args.sigma_s is not None:
        cfg.algorithm_configs.weights.sigma_s = args.sigma_s
    cfg.space_configs.space_kwargs.agent_index = i
    cfg.space_configs.space_kwargs.num_agents = n
    remote = cfg.evaluator_configs.remote
    remote.endpoint_id = args.endpoint
    remote.timeout = wait
    remote.evaluator_path = f"{args.endpoint_appfl}/examples/decentralized/resources/evaluator/cifar10_nas.py"
    remote.evaluator_kwargs.data_dir = args.data_dir
    remote.evaluator_kwargs.download = False
    remote.evaluator_kwargs.n_epochs = args.n_epochs
    remote.evaluator_kwargs.shard_size = args.shard_size
    OmegaConf.save(cfg, out_dir / f"node_{i}.yaml")

summary = {
    "run": args.run,
    "num_agents": n,
    "neighbors_per_agent": 2 * half,
    "connectivity": args.connectivity,
    "shard_size": args.shard_size,
    "n_epochs": args.n_epochs,
    "rounds": args.rounds,
    "tau": args.tau,
    # What the agents actually run with, base config included, so two runs can be told apart.
    "scale": float(cfg.algorithm_configs.baseline.baseline_kwargs.scale),
    "weights": OmegaConf.to_container(cfg.algorithm_configs.weights),
    "wait_hours": args.wait_hours,
    "seed": args.seed,
    "endpoint": args.endpoint,
    "regions": sorted({h["region"] for h in hosts}),
}
(run_dir / "experiment.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"agent-0 neighbors: {ring(0)}")
print(f"wrote {n} configs to {out_dir}")
