import argparse
import glob
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats

LABELS = {"return_mean": "evaluation return", "q_bias": r"Q bias  $\hat Q - G$",
          "q_bias_norm": "normalized Q bias", "q_pred": r"$\hat Q$", "q_true": "soft MC return"}


def ci95(x: np.ndarray, axis: int = 0) -> np.ndarray:
    n = x.shape[axis]
    if n < 2:
        return np.zeros(np.delete(x.shape, axis))
    return stats.t.ppf(0.975, df=n - 1) * stats.sem(x, axis=axis)

def band(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(vals) >= 3:
        half = ci95(vals)
        return vals.mean(0) - half, vals.mean(0) + half
    return vals.min(0), vals.max(0)


def load_runs(run_root: str, env: str, experiment: str) -> list[pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(run_root, env, experiment, "seed*", "eval.csv")))
    return [pd.read_csv(f) for f in files]


def stack(runs: list[pd.DataFrame], metric: str, from_step: int = 0) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(r) for r in runs)
    steps = runs[0]["step"].to_numpy()[:n]
    vals = np.stack([r[metric].to_numpy()[:n] for r in runs])
    keep = steps >= from_step
    return steps[keep], vals[:, keep]


def plot_curves(ax, data: dict[str, list[pd.DataFrame]], metric: str, labels: dict[str, str],
                seed_lines: bool = True, from_step: int = 0, smooth: int = 1) -> None:
    for i, (exp, runs) in enumerate(data.items()):
        if metric not in runs[0]:
            continue
        color = f"C{i}"
        steps, vals = stack(runs, metric, from_step)
        if smooth > 1:   
            vals = pd.DataFrame(vals.T).rolling(smooth, min_periods=1).mean().to_numpy().T
        mean = vals.mean(0)
        lo, hi = band(vals)
        if "_rate" in metric:
            lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
        ax.plot(steps, mean, color=color, label=f"{labels.get(exp, exp)} ({len(runs)} seeds)")
        ax.fill_between(steps, lo, hi, color=color, alpha=0.2, linewidth=0)
        if seed_lines:
            for v in vals:
                ax.plot(steps, v, color=color, alpha=0.3, linewidth=0.6)
    if metric.startswith("q_bias"):
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
    ax.set_xlabel("environment steps")
    ax.set_ylabel(LABELS.get(metric, metric))


def final_table(data: dict[str, list[pd.DataFrame]], metrics: list[str],
                labels: dict[str, str], last: int = 3) -> str:
    header = ["variant", "seeds"] + [f"{m} (final)" for m in metrics] + ["min / 100k steps"]
    rows = []
    for exp, runs in data.items():
        row = [labels.get(exp, exp), str(len(runs))]
        for m in metrics:
            if m not in runs[0]:
                row.append("-")
                continue
            final = np.array([r[m].to_numpy()[-last:].mean() for r in runs])
            fmt = ".2f" if "_rate" in m else ".1f"
            row.append(f"{final.mean():{fmt}} ± {float(ci95(final)):{fmt}}")
        minutes = np.array([r["time"].iloc[-1] / r["step"].iloc[-1] * 1e5 / 60 for r in runs])
        row.append(f"{minutes.mean():.0f}")
        rows.append(row)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True)
    p.add_argument("--experiments", nargs="+", help="default: all folders under runs/<env>/")
    p.add_argument("--labels", nargs="+", help="legend names, same order as --experiments")
    p.add_argument("--metrics", nargs="+", default=["return_mean"], help="one panel per column of eval.csv")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default=None, help="file to save (.pdf/.png); default: show")
    p.add_argument("--no-seed-lines", action="store_true")
    p.add_argument("--from-step", type=int, default=0,
                   help="plot only evaluations from this step on (e.g. to hide the huge Q bias "
                        "of the untrained critic at the start)")
    p.add_argument("--table", action="store_true", help="print the final-performance table (markdown)")
    p.add_argument("--last", type=int, default=3, help="evaluations averaged for the table")
    p.add_argument("--smooth", type=int, default=1, help="moving average over k evaluations")
    args = p.parse_args()

    experiments = args.experiments or sorted(
        e for e in os.listdir(os.path.join(args.runs, args.env)) if not e.startswith("_"))
    labels = dict(zip(experiments, args.labels)) if args.labels else {}
    data = {e: r for e in experiments if (r := load_runs(args.runs, args.env, e))}
    if not data:
        raise SystemExit(f"no eval.csv found under {args.runs}/{args.env}/")

    fig, axes = plt.subplots(1, len(args.metrics), figsize=(4.5 * len(args.metrics), 3.2), squeeze=False)
    for ax, metric in zip(axes[0], args.metrics):
        plot_curves(ax, data, metric, labels, seed_lines=not args.no_seed_lines,
                    from_step=args.from_step, smooth=args.smooth)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(args.env, fontsize=10)
    fig.tight_layout()

    if args.table:
        print(final_table(data, args.metrics, labels, args.last))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out)
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()