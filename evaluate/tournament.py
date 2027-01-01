import argparse
import itertools
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from hockey.hockey_env import BasicOpponent, HockeyEnv, Mode

from sac.train import ALGOS


def load_agent(run: str, checkpoint: str = "final"):
    with open(os.path.join(run, "config.json")) as f:
        cfg = json.load(f)["config"]
    agent_cls, config_cls = ALGOS[cfg["args"]["algo"]]
    agent = agent_cls(18, 4, config_cls(**cfg["agent"]))
    agent.load(os.path.join(run, "checkpoints", f"{checkpoint}.pt"))
    return lambda obs: agent.act(obs.astype(np.float32), deterministic=True)


def run_name(run: str) -> str:
    parts = os.path.normpath(run).split(os.sep)
    return f"{parts[-2]}_s{parts[-1].removeprefix('seed')}"


def play(env: HockeyEnv, left, right, one_starting: bool, seed: int) -> int:
    np.random.seed(seed)                      
    obs_left, _ = env.reset(one_starting=one_starting, seed=seed)
    while True:
        obs_right = env.obs_agent_two()      
        obs_left, _, done, _, info = env.step(np.hstack([left(obs_left), right(obs_right)]))
        if done:
            return info["winner"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=[], help="run folders with config.json and checkpoints/")
    p.add_argument("--checkpoint", default="final")
    p.add_argument("--basic", nargs="*", default=["weak", "strong"], choices=["weak", "strong"])
    p.add_argument("--games", type=int, default=100, help="games per pair (even number)")
    p.add_argument("--seed", type=int, default=50_000)
    p.add_argument("--out", default="plots/tournament.pdf", help="heatmap, the CSV goes next to it")
    args = p.parse_args()
    torch.set_num_threads(1)

    players = {run_name(r): load_agent(r, args.checkpoint) for r in args.runs}
    players.update({b: BasicOpponent(weak=(b == "weak")).act for b in args.basic})
    names = list(players)
    n = len(names)
    wins, draws = np.zeros((n, n)), np.zeros((n, n))   
    
    env = HockeyEnv(mode=Mode.NORMAL)
    start = time.time()
    for i, j in itertools.combinations(range(n), 2):
        for g in range(args.games):
            # first half: i on the left, second half: j on the left
            left, right = (i, j) if g < args.games // 2 else (j, i)
            w = play(env, players[names[left]], players[names[right]],
                     one_starting=(g % 2 == 0), seed=args.seed + g)
            if w == 0:
                draws[i, j] += 1
                draws[j, i] += 1
            else:
                winner = left if w == 1 else right
                loser = right if w == 1 else left
                wins[winner, loser] += 1
        print(f"{names[i]:>22} vs {names[j]:<22} {wins[i, j]:3.0f} : {wins[j, i]:3.0f}"
              f"  ({draws[i, j]:.0f} draws)   [{time.time() - start:.0f}s]", flush=True)
    env.close()

    win_rate = wins / args.games
    score = (wins + 0.5 * draws).sum(1) / (args.games * (n - 1))
    order = np.argsort(-score)

    print("\nranking (score = (wins + 0.5 draws) / games, averaged over all opponents)")
    for rank, k in enumerate(order, 1):
        print(f"{rank:2d}. {names[k]:<22} score {score[k]:.2f}   "
              f"wins {wins[k].sum():4.0f}  draws {draws[k].sum():4.0f}  losses {wins[:, k].sum():4.0f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    csv = os.path.splitext(args.out)[0] + ".csv"
    with open(csv, "w") as f:
        f.write("player,opponent,wins,draws,losses\n")
        for a, b in itertools.permutations(range(n), 2):
            f.write(f"{names[a]},{names[b]},{wins[a, b]:.0f},{draws[a, b]:.0f},{wins[b, a]:.0f}\n")

    # heatmap: cell (row, col) = win rate of the row player against the column player
    m = win_rate[np.ix_(order, order)]
    np.fill_diagonal(m, np.nan)
    labels = [names[k] for k in order]
    fig, ax = plt.subplots(figsize=(2.5 + 0.7 * n, 1.8 + 0.55 * n))
    im = ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=1)
    for r in range(n):
        for c in range(n):
            if r != c:
                ax.text(c, r, f"{m[r, c]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("opponent")
    ax.set_ylabel("player")
    ax.set_title("win rate of the player against the opponent", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(args.out)

if __name__ == "__main__":
    main()