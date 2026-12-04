import numpy as np
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv

from marl.env import HORIZON, Overcooked


def test_swap_keeps_agent_order():
    # wrapper with swap=True must equal a raw OvercookedEnv with players reversed
    env = Overcooked("cramped_room", seed=0)
    obs = env.reset(swap=True)
    raw = OvercookedEnv.from_mdp(env.mdp, horizon=HORIZON, info_level=0)
    raw.reset()
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(HORIZON):
        a = rng.integers(0, 6, size=2)
        obs, r, shaped, done, _ = env.step(a)
        s, r_raw, _, info = raw.step((Action.INDEX_TO_ACTION[a[1]], Action.INDEX_TO_ACTION[a[0]]))
        p0, p1 = raw.featurize_state_mdp(s)
        assert np.allclose(obs[0], p1) and np.allclose(obs[1], p0)
        assert shaped[0] == info["shaped_r_by_agent"][1] and shaped[1] == info["shaped_r_by_agent"][0]
        assert r == r_raw
        total += abs(shaped).sum()
    assert done and total > 0  # random play must have produced some shaped reward
