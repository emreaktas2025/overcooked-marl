import argparse
import csv
import os
import shutil
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marl.config import load_config
from marl.env import LAYOUTS
from marl.train import train

CC = "counter_circuit_o_1order"
GRIDS = {
    "pilot": [("ippo", "gated", CC, 0), ("ippo", "gated", "cramped_room", 0),
              ("ippo", "env", CC, 0), ("ippo", "potential", "cramped_room", 0)],
    "main": [(m, "gated", l, s) for m in ("ippo", "mappo") for l in LAYOUTS for s in (0, 1, 2)],
    "ablation": [("ippo", "env", l, s) for l in ("cramped_room", CC) for s in (0, 1, 2)]
                + [("ippo", "potential", l, 0) for l in ("cramped_room", CC)],
}


def work(job):
    run_dir, overrides = job
    try:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        sys.stdout = sys.stderr = open(run_dir / "log.txt", "w", buffering=1)
        train(load_config(**overrides), run_dir)
        with open(run_dir / "episodes.csv") as f:
            soups = [float(r["soups"]) for r in csv.DictReader(f)][-100:]
        return run_dir, sum(soups) / len(soups)
    except Exception:
        traceback.print_exc()
        return run_dir, None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--grid", required=True, choices=GRIDS)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--episodes", type=int)
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args()

    jobs = []
    for method, shaping, layout, seed in GRIDS[args.grid]:
        d = Path(args.runs_dir) / f"{method}-{shaping}" / layout / f"seed{seed}"
        if (d / "model.pt").exists():
            print("skip", d)
            continue
        print("run ", d)
        jobs.append((d, dict(layout=layout, method=method, shaping=shaping, seed=seed,
                             episodes=args.episodes)))
    if args.dry_run:
        sys.exit()

    failed = 0
    with Pool(args.workers, maxtasksperchild=1) as pool:
        for d, soups in pool.imap_unordered(work, jobs):
            if soups is None:
                failed += 1
                print(f"FAIL {d}", flush=True)
            else:
                print(f"done {d} soups_sma100={soups:.2f}", flush=True)
    sys.exit(1 if failed else 0)
