import numpy as np

from marl.env import ENV_SHAPING, is_valid_soup

# Potential Φ(s) for F = γΦ(s') − Φ(s) (Ng, Harada & Russell 1999). It counts progress toward
# a deliverable soup: onions, onions in a pot, a pot cooking, a dish matched to a cooking pot,
# a picked-up soup. A soup that is not worth anything on delivery (this overcooked_ai version
# lets a pot start cooking with fewer than 3 onions) gets 0 once it starts cooking, so
# starting one costs potential instead of paying out and partial soups can't be farmed.
PHI_ONION = 1.0
PHI_POT_ONION = 3.0
PHI_COOKING = 12.0
PHI_DISH = 3.0
PHI_SOUP = 17.0


def potential(state, mdp):
    pots = set(mdp.get_pot_locations())
    phi = 0.0
    dishes = ready_pots = 0
    objs = list(state.objects.values()) + [p.held_object for p in state.players if p.has_object()]
    for obj in objs:
        if obj.name == "onion":
            phi += PHI_ONION
        elif obj.name == "dish":
            dishes += 1
        elif obj.name == "soup":
            valid = is_valid_soup(obj, state, mdp)
            if obj.position in pots:
                if obj.is_cooking or obj.is_ready:
                    phi += PHI_COOKING if valid else 0.0
                    ready_pots += valid
                else:
                    phi += PHI_POT_ONION * len(obj.ingredients)
            elif valid:
                phi += PHI_SOUP
    return phi + PHI_DISH * min(dishes, ready_pots)


def shaping_weight(episode, anneal_episodes):
    return max(0.0, 1 - episode / anneal_episodes)


def gate_env_shaping(prev_state, state, env_shaped, mdp, swapped):
    # env shaping pays for picking up a soup/dish even when the soup is partial and delivers 0;
    # take those payments back so 1-onion soups aren't worth farming
    out = np.array(env_shaped, dtype=float)
    valid_cooking = any(
        state.has_object(pos) and (state.get_object(pos).is_cooking or state.get_object(pos).is_ready)
        and is_valid_soup(state.get_object(pos), state, mdp)
        for pos in mdp.get_pot_locations())
    for p in range(2):
        i = 1 - p if swapped else p
        before, now = prev_state.players[p].held_object, state.players[p].held_object
        if before is not None and before.name == "dish" and now is not None and now.name == "soup":
            if not is_valid_soup(now, state, mdp):
                out[i] -= ENV_SHAPING["SOUP_PICKUP_REWARD"]
        elif before is None and now is not None and now.name == "dish" and not valid_cooking:
            out[i] -= ENV_SHAPING["DISH_PICKUP_REWARD"]
    return np.maximum(out, 0.0)


def agent_rewards(mode, sparse, env_shaped, phi, phi_next, w, gamma):
    if mode in ("env", "gated"):
        return sparse / 2 + w * np.asarray(env_shaped)
    if mode == "potential":
        return np.full(2, sparse / 2 + w * (gamma * phi_next - phi) / 2)
    raise ValueError(f"unknown shaping mode: {mode}")
