import csv
import json
import os
import socket
import subprocess
import time


class Logger:
    """Writes one run to  runs/<env>/<experiment>/seed<k>/ :

    config.json     all hyperparameters and host, git commit, start time
    metrics.csv     one row per training episode (return, length, mean losses)
    eval.csv        one row per evaluation (deterministic policy)
    checkpoints/    agent.save(...) files
    """

    def __init__(self, env_name: str, experiment: str, seed: int, config: dict,
                 root: str = "runs"):
        self.dir = os.path.join(root, env_name, experiment, f"seed{seed}")
        if os.path.exists(os.path.join(self.dir, "eval.csv")):
            raise FileExistsError(
                f"{self.dir} already contains a run. "
                f"Delete it (rm -rf {self.dir}) or use another --experiment.")
        self.checkpoint_dir = os.path.join(self.dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self._t0 = time.time()

        meta = {
            "config": config,
            "host": socket.gethostname(),
            "git_commit": _git_commit(),
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(meta, f, indent=2)

        self._train = _CsvFile(os.path.join(self.dir, "metrics.csv"))
        self._eval = _CsvFile(os.path.join(self.dir, "eval.csv"))

    def log_episode(self, **row) -> None:
        self._train.write({**row, "time": round(time.time() - self._t0, 1)})

    def log_eval(self, **row) -> None:
        self._eval.write({**row, "time": round(time.time() - self._t0, 1)})

    def checkpoint_path(self, tag) -> str:
        return os.path.join(self.checkpoint_dir, f"{tag}.pt")


class _CsvFile:
    """Appends dict rows to a CSV file and flushes after every row."""

    def __init__(self, path: str):
        self.path = path
        self.fields: list[str] = []

    def write(self, row: dict) -> None:
        new = [k for k in row if k not in self.fields]
        if new:
            old_rows = []
            if os.path.exists(self.path):
                with open(self.path, newline="") as f:
                    old_rows = list(csv.DictReader(f))
            self.fields += new
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, self.fields, restval="")
                w.writeheader()
                w.writerows(old_rows)
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fields, restval="").writerow(row)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"