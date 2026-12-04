from pathlib import Path

import numpy as np
import torch
import yaml

from marl.env import Overcooked
from marl.networks import ActorCritic


def load_model(run_dir):
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = ActorCritic(hidden=cfg["hidden"], centralized=cfg["method"] == "mappo")
    model.load_state_dict(torch.load(run_dir / "model.pt"))
    return model.eval()


def finished_runs(runs_dir):
    # {runs_dir}/{method}-{shaping}/{layout}/seed{k}; finished iff model.pt exists
    for model_path in sorted(Path(runs_dir).glob("*/*/seed*/model.pt")):
        yield model_path.parent, yaml.safe_load((model_path.parent / "config.yaml").read_text())


def play(layout, model_a, model_b, episodes=100, greedy=False, seed=0):
    torch.manual_seed(seed)
    env = Overcooked(layout, seed=seed)
    soups = np.zeros(episodes)
    for ep in range(episodes):
        obs, done, total = env.reset(), False, 0.0
        while not done:
            a = model_a.act(obs, greedy)[0][0]
            b = model_b.act(obs, greedy)[0][1]
            obs, sparse, _, done, _ = env.step([a, b])
            total += sparse
        soups[ep] = total / 20
    return soups
