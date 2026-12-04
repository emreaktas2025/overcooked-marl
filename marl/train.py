import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from marl.env import Overcooked, cooking_starts
from marl.networks import ActorCritic
from marl.ppo import RolloutBuffer, ppo_update
from marl.shaping import agent_rewards, gate_env_shaping, potential, shaping_weight

EP_COLS = ["episode", "soups", "deliveries", "full_cooks", "partial_cooks", "onions_potted", "shaping_weight"]
UPDATE_COLS = ["episode", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"]


def train(cfg, run_dir):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    torch.set_num_threads(1)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    env = Overcooked(cfg.layout, seed=cfg.seed)
    model = ActorCritic(hidden=cfg.hidden, centralized=cfg.method == "mappo")
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    buffer = RolloutBuffer()
    anneal_episodes = max(1, int(cfg.anneal_fraction * cfg.episodes))
    soups_hist, partial_hist = [], []

    ep_file = open(run_dir / "episodes.csv", "w", newline="")
    up_file = open(run_dir / "updates.csv", "w", newline="")
    ep_csv, up_csv = csv.writer(ep_file), csv.writer(up_file)
    ep_csv.writerow(EP_COLS)
    up_csv.writerow(UPDATE_COLS)

    for ep in range(cfg.episodes):
        lr = cfg.lr * (1 - ep / cfg.episodes)
        for g in opt.param_groups:
            g["lr"] = lr
        w = shaping_weight(ep, anneal_episodes)

        obs = env.reset()
        phi = potential(env.state, env.mdp)
        sparse_total, full, partial, done = 0.0, 0, 0, False
        while not done:
            actions, logp, values = model.act(obs)
            prev_state = env.state
            next_obs, sparse, env_shaped, done, info = env.step(actions)
            if cfg.shaping == "gated":
                env_shaped = gate_env_shaping(prev_state, env.state, env_shaped, env.mdp, env.swapped)
            phi_next = potential(env.state, env.mdp)
            rewards = agent_rewards(cfg.shaping, sparse, env_shaped, phi, phi_next, w, cfg.gamma)
            critic_obs = model.critic_input(torch.as_tensor(obs)).numpy()
            buffer.add(np.array(obs), critic_obs, actions, logp, rewards, values)
            valid, invalid = cooking_starts(prev_state, env.state, env.mdp)
            full += valid
            partial += invalid
            sparse_total += sparse
            obs, phi = next_obs, phi_next
        # the horizon is a time limit, so bootstrap from the final obs
        buffer.end_episode(model.value(obs))

        stats = info["episode"]["ep_game_stats"]
        soups = sparse_total / 20
        soups_hist.append(soups)
        partial_hist.append(partial)
        ep_csv.writerow([ep + 1, soups, len(stats["soup_delivery"][0]) + len(stats["soup_delivery"][1]),
                         full, partial, len(stats["potting_onion"][0]) + len(stats["potting_onion"][1]),
                         f"{w:.4f}"])
        ep_file.flush()

        if (ep + 1) % cfg.batch_episodes == 0 or ep + 1 == cfg.episodes:
            up = ppo_update(model, opt, buffer.batch(cfg.gamma, cfg.lam), cfg.clip, cfg.vf_coef,
                            cfg.ent_coef, cfg.epochs, cfg.minibatch, cfg.max_grad_norm)
            buffer.clear()
            up_csv.writerow([ep + 1] + [up[k] for k in UPDATE_COLS[1:]])
            up_file.flush()

        if (ep + 1) % 100 == 0:
            print(f"ep {ep + 1}/{cfg.episodes} | soups {np.mean(soups_hist[-100:]):.2f} | "
                  f"partial_cooks {np.mean(partial_hist[-100:]):.2f} | w {w:.3f} | lr {lr:.2e}", flush=True)
        if (ep + 1) % 500 == 0:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "episode": ep + 1},
                       run_dir / "checkpoint.pt")

    ep_file.close()
    up_file.close()
    torch.save(model.state_dict(), run_dir / "model.pt")
