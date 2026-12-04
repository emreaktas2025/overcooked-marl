import numpy as np
import torch

from marl.networks import ActorCritic
from marl.ppo import RolloutBuffer, compute_gae


def test_gae_bootstraps_at_truncation():
    r = np.array([1.0, 0.0, 2.0]); v = np.array([0.5, 0.4, 0.3])
    nv = np.array([0.4, 0.3, 0.9]); ends = np.array([0, 0, 1], bool)
    adv, ret = compute_gae(r, v, nv, ends, np.zeros(3, bool), gamma=0.9, lam=0.8)
    assert np.allclose(adv, [2.067584, 1.6772, 2.51])
    assert np.allclose(ret, [2.567584, 2.0772, 2.81])
    adv_t, _ = compute_gae(r, v, nv, ends, np.array([0, 0, 1], bool), 0.9, 0.8)
    assert np.isclose(adv_t[2], 1.7)  # true terminal: no bootstrap


def test_gae_does_not_leak_across_episodes():
    def fill(buf, rng, steps):
        for _ in range(steps):
            buf.add(rng.normal(size=(2, 4)), rng.normal(size=(2, 4)), rng.integers(6, size=2),
                    rng.normal(size=2), rng.normal(size=2), rng.normal(size=2))
        buf.end_episode(rng.normal(size=2))

    one, two = RolloutBuffer(), RolloutBuffer()
    fill(one, np.random.default_rng(0), 5)
    rng = np.random.default_rng(0)
    fill(two, rng, 5); fill(two, rng, 7)
    assert len(two) == 12
    a1 = one.batch(0.99, 0.95)["advantages"].reshape(2, -1)
    a2 = two.batch(0.99, 0.95)["advantages"].reshape(2, -1)
    assert torch.allclose(a1, a2[:, :5])


def test_centralized_critic_puts_own_obs_first():
    a, b = torch.ones(96), torch.zeros(96); obs = torch.stack([a, b])
    c = ActorCritic(centralized=True).critic_input(obs)
    assert torch.equal(c[0], torch.cat([a, b])) and torch.equal(c[1], torch.cat([b, a]))
    assert torch.equal(ActorCritic().critic_input(obs), obs)
