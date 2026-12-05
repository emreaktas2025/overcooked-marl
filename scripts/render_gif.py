import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import imageio.v2 as imageio
import numpy as np
import pygame
import torch
import yaml
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marl.env import Overcooked
from marl.evaluate import load_model

p = argparse.ArgumentParser()
p.add_argument("--run-dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=200)
p.add_argument("--fps", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.set_num_threads(1)
torch.manual_seed(args.seed)
run_dir = Path(args.run_dir)
layout = yaml.safe_load((run_dir / "config.yaml").read_text())["layout"]
model = load_model(run_dir)
env = Overcooked(layout, seed=args.seed)
viz = StateVisualizer()


def frame(state):
    surf = viz.render_state(state, env.mdp.terrain_mtx)
    return np.ascontiguousarray(pygame.surfarray.array3d(surf).swapaxes(0, 1))


obs = env.reset()
frames = [frame(env.state)]
for _ in range(args.steps):
    obs, _, _, done, _ = env.step(model.act(obs)[0])
    frames.append(frame(env.state))
    if done:
        break

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
imageio.mimsave(args.out, frames, duration=1000 / args.fps, loop=0)
print(args.out, f"{len(frames)} frames, {Path(args.out).stat().st_size / 1e6:.2f} MB")
