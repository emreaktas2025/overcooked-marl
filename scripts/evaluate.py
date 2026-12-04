import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marl.evaluate import finished_runs, load_model, play

p = argparse.ArgumentParser()
p.add_argument("--runs-dir", default="runs")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--out", default="results/eval.csv")
args = p.parse_args()

torch.set_num_threads(1)
rows = []
for run_dir, cfg in finished_runs(args.runs_dir):
    model = load_model(run_dir)
    for policy in ("sampled", "greedy"):
        s = play(cfg["layout"], model, model, args.episodes, policy == "greedy", cfg["seed"])
        rows.append([cfg["method"], cfg["shaping"], cfg["layout"], cfg["seed"], policy,
                     f"{s.mean():.4f}", f"{s.std():.4f}"])
        print(*rows[-1], flush=True)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "shaping", "layout", "seed", "policy", "mean", "std"])
    w.writerows(rows)
