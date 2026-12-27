import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_eval(run_root: str, env: str, experiment: str) -> list[pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(run_root, env, experiment, "seed*", "eval.csv")))
    return [pd.read_csv(f) for f in files]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True)
    p.add_argument("--experiments", nargs="+", help="default: all folders under runs/<env>/")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default=None, help="file to save (.pdf/.png); default: show")
    args = p.parse_args()

    experiments = args.experiments or sorted(os.listdir(os.path.join(args.runs, args.env)))
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for exp in experiments:
        runs = load_eval(args.runs, args.env, exp)
        if not runs:
            continue
        n = min(len(r) for r in runs)  
        steps = runs[0]["step"].to_numpy()[:n]
        returns = np.stack([r["return_mean"].to_numpy()[:n] for r in runs])
        mean, std = returns.mean(0), returns.std(0)
        ax.plot(steps, mean, label=f"{exp} ({len(runs)} seeds)")
        ax.fill_between(steps, mean - std, mean + std, alpha=0.25)

    ax.set_xlabel("environment steps")
    ax.set_ylabel("evaluation return")
    ax.set_title(args.env)
    ax.legend()
    fig.tight_layout()
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()