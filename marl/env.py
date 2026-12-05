import numpy as np
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, Recipe

LAYOUTS = (
    "cramped_room",
    "asymmetric_advantages",
    "coordination_ring",
    "forced_coordination",
    "counter_circuit_o_1order",
)
HORIZON = 400
ENV_SHAPING = {"PLACEMENT_IN_POT_REW": 3, "DISH_PICKUP_REWARD": 3, "SOUP_PICKUP_REWARD": 5}


class Overcooked:
    # Agent 0/1 are randomly mapped to kitchen players 0/1 each episode, so the
    # policy can't rely on a fixed spawn side. Obs and rewards are returned in agent order.
    def __init__(self, layout, seed=None):
        self.mdp = OvercookedGridworld.from_layout_name(layout, rew_shaping_params=ENV_SHAPING)
        self.env = OvercookedEnv.from_mdp(self.mdp, horizon=HORIZON, info_level=0)
        self.rng = np.random.default_rng(seed)
        self.swapped = False

    @property
    def state(self):
        return self.env.state

    def _obs(self, state):
        o = self.env.featurize_state_mdp(state)
        return np.asarray(o[::-1] if self.swapped else o, dtype=np.float32)

    def reset(self, swap=None):
        self.env.reset(regen_mdp=False)
        self.swapped = bool(self.rng.integers(2)) if swap is None else bool(swap)
        return self._obs(self.env.state)

    def step(self, actions):
        a = [Action.INDEX_TO_ACTION[int(i)] for i in actions]
        state, reward, done, info = self.env.step(tuple(a[::-1] if self.swapped else a))
        shaped = np.asarray(info["shaped_r_by_agent"], dtype=np.float32)
        if self.swapped:
            shaped = shaped[::-1].copy()
        return self._obs(state), reward, shaped, done, info


def is_valid_soup(soup, state, mdp):
    return mdp.get_recipe_value(state, Recipe(soup.ingredients)) > 0


def cooking_starts(prev_state, state, mdp):
    valid = invalid = 0
    for pos in mdp.get_pot_locations():
        if not state.has_object(pos):
            continue
        soup = state.get_object(pos)
        if not soup.is_cooking:
            continue
        if prev_state.has_object(pos):
            prev = prev_state.get_object(pos)
            if prev.is_cooking or prev.is_ready:
                continue
        if is_valid_soup(soup, state, mdp):
            valid += 1
        else:
            invalid += 1
    return valid, invalid
