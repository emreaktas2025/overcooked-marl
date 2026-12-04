import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marl.evaluate import finished_runs, load_model, play

p = argparse.ArgumentParser()
p.add_argument("--runs-dir", default="runs")
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--out", default="results/crossplay.csv")
args = p.parse_args()

torch.set_num_threads(1)
groups = defaultdict(dict)
for run_dir, cfg in finished_runs(args.runs_dir):
    if cfg["shaping"] == "potential":
        groups[(cfg["method"], cfg["layout"])][cfg["seed"]] = load_model(run_dir)

rows = []
for (method, layout), models in sorted(groups.items()):
    for a in sorted(models):
        for b in sorted(models):
            mean = play(layout, models[a], models[b], args.episodes).mean()
            rows.append([method, layout, a, b, f"{mean:.4f}"])
            print(*rows[-1], flush=True)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "layout", "seed_a", "seed_b", "mean"])
    w.writerows(rows)
