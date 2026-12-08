"""Summarize scaling runs from the collected agent logs (runs/<run>/agent_logs/agent-*.log).

For each run, from each agent's per-round "Best" column (its best validation accuracy so far):
  (1) mean, min and max best accuracy over all agents after every round;
  (2) for every agent, the first round its best reached --tau ("rounds to target"; 1-based, i.e.
      the number of training runs it took), and how many agents never reached it.

    python analyze.py s16 --tau 0.45
    python analyze.py s16 s32 --tau 0.45 --plot      # compare run sizes; writes runs/compare.png
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROW = re.compile(r"agent-(\d+)\]:\s+(\d+)\s+(\S+)\s+([0-9.]+)\s")

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+")
parser.add_argument("--tau", type=float, required=True, help="target accuracy")
parser.add_argument("--plot", action="store_true", help="needs matplotlib")
args = parser.parse_args()


def load(run):
    best = {}  # agent -> {round: best so far}
    for path in sorted((HERE / "runs" / run / "agent_logs").glob("agent-*.log")):
        for line in path.read_text(errors="replace").splitlines():
            m = ROW.search(line)
            if m:
                best.setdefault(int(m[1]), {})[int(m[2])] = float(m[4])
    if not best:
        raise SystemExit(f"no round lines in runs/{run}/agent_logs; run ./collect.sh {run} first")
    return best


curves = {}
for run in args.runs:
    best = load(run)
    exp_path = HERE / "runs" / run / "experiment.json"
    exp = json.loads(exp_path.read_text()) if exp_path.exists() else {}
    n_expected = exp.get("num_agents", len(best))
    rounds = sorted({r for b in best.values() for r in b})
    out = HERE / "runs" / run / "analysis"
    out.mkdir(exist_ok=True)

    per_round = []
    for r in rounds:
        vals = [b[r] for b in best.values() if r in b]
        per_round.append({
            "round": r, "agents": len(vals), "mean_best": statistics.mean(vals),
            "min_best": min(vals), "max_best": max(vals),
            "frac_at_tau": sum(v >= args.tau for v in vals) / len(vals),
        })
    per_agent = []
    for a in sorted(best):
        hit = [r for r in sorted(best[a]) if best[a][r] >= args.tau]
        per_agent.append({
            "agent": a, "rounds_logged": len(best[a]), "final_best": best[a][max(best[a])],
            "rounds_to_tau": hit[0] + 1 if hit else "",
        })
    for name, rows in (("per_round.csv", per_round), ("per_agent.csv", per_agent)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    reached = [p["rounds_to_tau"] for p in per_agent if p["rounds_to_tau"] != ""]
    print(f"\n=== {run}: {len(best)}/{n_expected} agents with logs, {len(rounds)} rounds, tau = {args.tau}")
    if len(best) < n_expected:
        print(f"  missing agents: {sorted(set(range(n_expected)) - set(best))}")
    print(f"  mean final best accuracy : {statistics.mean(p['final_best'] for p in per_agent):.4f}")
    print(f"  agents reaching tau      : {len(reached)}/{len(per_agent)}")
    if reached:
        print(f"  rounds to tau (reached)  : mean {statistics.mean(reached):.2f}, median {statistics.median(reached)}")
    print("  round  mean_best  min     max     frac>=tau")
    for p in per_round:
        print(f"  {p['round']:5d}  {p['mean_best']:.4f}     {p['min_best']:.4f}  {p['max_best']:.4f}  {p['frac_at_tau']:.2f}")
    print(f"  wrote {out}/per_round.csv and per_agent.csv")
    curves[run] = per_round

if args.plot:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for run, rows in curves.items():
        ax.plot([p["round"] + 1 for p in rows], [p["mean_best"] for p in rows], marker="o", ms=3, label=run)
    ax.axhline(args.tau, color="gray", ls="--", lw=1, label=f"tau = {args.tau}")
    ax.set_xlabel("round (training runs per agent)")
    ax.set_ylabel("mean best validation accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "runs" / "compare.png", dpi=150)
    print(f"\nwrote {HERE / 'runs' / 'compare.png'}")
