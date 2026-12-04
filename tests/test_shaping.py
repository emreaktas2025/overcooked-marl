import copy

import numpy as np
import pytest
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState

from marl.env import HORIZON, Overcooked, cooking_starts
from marl.shaping import agent_rewards, potential

GAMMA = 0.99


def pot_state(n_onions, cook):
    mdp = Overcooked("cramped_room").mdp
    state = mdp.get_standard_start_state()
    pos = mdp.get_pot_locations()[0]
    soup = SoupState.get_soup(pos, num_onions=n_onions)
    if cook:
        soup.begin_cooking()
    state.add_object(soup, pos)
    return mdp, state


@pytest.mark.parametrize("n_onions, expected_sign, starts", [(1, -1, (0, 1)), (3, +1, (1, 0))])
def test_starting_to_cook(n_onions, expected_sign, starts):
    # F = γΦ(after) − Φ(before) must be negative for a partial soup, positive for a full one
    mdp, before = pot_state(n_onions, cook=False)
    after = copy.deepcopy(before)
    after.get_object(mdp.get_pot_locations()[0]).begin_cooking()
    assert np.sign(GAMMA * potential(after, mdp) - potential(before, mdp)) == expected_sign
    assert cooking_starts(before, after, mdp) == starts


def test_extra_dishes_earn_nothing():
    mdp, state = pot_state(3, cook=True)
    one = copy.deepcopy(state)
    one.players[0].set_object(ObjectState("dish", one.players[0].position))
    two = copy.deepcopy(one)
    counter = mdp.get_counter_locations()[0]
    two.add_object(ObjectState("dish", counter), counter)
    assert potential(one, mdp) == potential(two, mdp)


def test_potential_shaping_telescopes():
    env = Overcooked("cramped_room", seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    phi0 = phi = potential(env.state, env.mdp)
    total = 0.0
    for t in range(HORIZON):
        _, sparse, shaped, _, _ = env.step(rng.integers(0, 6, size=2))
        phi_next = potential(env.state, env.mdp)
        r = agent_rewards("potential", sparse, shaped, phi, phi_next, 1.0, GAMMA)
        total += GAMMA**t * (r.sum() - sparse)
        phi = phi_next
    assert total == pytest.approx(GAMMA**HORIZON * phi - phi0, abs=1e-6)
