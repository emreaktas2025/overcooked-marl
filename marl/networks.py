import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def mlp(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=96, act_dim=6, hidden=256, centralized=False):
        super().__init__()
        self.centralized = centralized
        self.actor = mlp(obs_dim, hidden, act_dim)
        self.critic = mlp(obs_dim * (2 if centralized else 1), hidden, 1)

    def critic_input(self, obs):
        if not self.centralized:
            return obs
        return torch.cat([obs, obs.flip(-2)], dim=-1)  # row i = own obs, then partner's

    @torch.no_grad()
    def act(self, obs, greedy=False):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        actions = logits.argmax(-1) if greedy else dist.sample()
        values = self.critic(self.critic_input(obs)).squeeze(-1)
        return actions.numpy(), dist.log_prob(actions).numpy(), values.numpy()

    @torch.no_grad()
    def value(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        return self.critic(self.critic_input(obs)).squeeze(-1).numpy()

    def evaluate(self, obs, critic_obs, actions):
        dist = Categorical(logits=self.actor(obs))
        return dist.log_prob(actions), dist.entropy(), self.critic(critic_obs).squeeze(-1)
