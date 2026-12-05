from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    layout: str
    method: str = "ippo"  # ippo | mappo
    shaping: str = "gated"  # env | gated | potential
    seed: int = 0
    episodes: int = 8000
    anneal_fraction: float = 0.8
    batch_episodes: int = 10
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    epochs: int = 4
    minibatch: int = 400
    hidden: int = 256
    max_grad_norm: float = 0.5


DEFAULT = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path=DEFAULT, **overrides):
    raw = yaml.safe_load(Path(path).read_text())
    per_layout = raw.pop("episodes")
    layout = overrides["layout"]
    raw["episodes"] = per_layout[layout]
    raw.update({k: v for k, v in overrides.items() if v is not None})
    names = {f.name for f in fields(Config)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**raw)
