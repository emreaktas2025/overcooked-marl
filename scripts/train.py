import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marl.config import load_config
from marl.env import LAYOUTS
from marl.train import train

p = argparse.ArgumentParser()
p.add_argument("--layout", required=True, choices=LAYOUTS)
p.add_argument("--method", choices=["ippo", "mappo"])
p.add_argument("--shaping", choices=["env", "gated", "potential"])
p.add_argument("--seed", type=int)
p.add_argument("--episodes", type=int)
p.add_argument("--run-dir")
args = p.parse_args()

cfg = load_config(layout=args.layout, method=args.method, shaping=args.shaping,
                  seed=args.seed, episodes=args.episodes)
run_dir = args.run_dir or f"runs/{cfg.method}-{cfg.shaping}/{cfg.layout}/seed{cfg.seed}"
train(cfg, Path(run_dir))
