import numpy as np
import torch
import torch.nn.functional as F


def compute_gae(rewards, values, next_values, ends, terminals, gamma, lam):
    T = len(rewards)
    adv = np.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * (1 - terminals[t]) * next_values[t] - values[t]
        last = adv[t] = delta + gamma * lam * (1 - ends[t]) * last
    return adv, adv + values


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.critic_obs, self.actions, self.log_probs = [], [], [], []
        self.rewards, self.values = [], []
        self.ends, self.terminals, self.last_values = [], [], []

    def __len__(self):
        return len(self.obs)

    def add(self, obs, critic_obs, actions, log_probs, rewards, values):
        self.obs.append(obs); self.critic_obs.append(critic_obs)
        self.actions.append(actions); self.log_probs.append(log_probs)
        self.rewards.append(np.broadcast_to(rewards, (2,))); self.values.append(values)
        self.ends.append(False); self.terminals.append(False)

    def end_episode(self, last_values, terminal=False):
        # a time limit is a truncation, not a real end: the caller passes V(final obs) and we bootstrap from it
        self.ends[-1] = True
        self.terminals[-1] = terminal
        self.last_values.append(np.asarray(last_values))

    def batch(self, gamma, lam):
        values = np.array(self.values)
        ends, terminals = np.array(self.ends), np.array(self.terminals)
        next_values = np.roll(values, -1, axis=0)
        next_values[ends] = np.array(self.last_values)
        rewards = np.array(self.rewards)
        adv, ret = zip(*(compute_gae(rewards[:, i], values[:, i], next_values[:, i], ends, terminals, gamma, lam)
                         for i in range(2)))

        def flat(x):  # (T, 2, ...) -> agent-major (2T, ...)
            x = np.asarray(x)
            return torch.as_tensor(x.swapaxes(0, 1).reshape(-1, *x.shape[2:]))

        return {
            "obs": flat(self.obs).float(), "critic_obs": flat(self.critic_obs).float(),
            "actions": flat(self.actions).long(), "log_probs": flat(self.log_probs).float(),
            "advantages": torch.as_tensor(np.concatenate(adv)).float(),
            "returns": torch.as_tensor(np.concatenate(ret)).float(),
        }


def ppo_update(model, optimizer, batch, clip, vf_coef, ent_coef, epochs, minibatch, max_grad_norm):
    adv = batch["advantages"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(adv)
    stats = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")}
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, minibatch):
            idx = perm[i:i + minibatch]
            logp, ent, v = model.evaluate(batch["obs"][idx], batch["critic_obs"][idx], batch["actions"][idx])
            old = batch["log_probs"][idx]
            ratio = (logp - old).exp()
            policy_loss = -torch.min(ratio * adv[idx], ratio.clamp(1 - clip, 1 + clip) * adv[idx]).mean()
            value_loss = F.mse_loss(v, batch["returns"][idx])
            loss = policy_loss + vf_coef * value_loss - ent_coef * ent.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            for k, x in zip(stats, (policy_loss, value_loss, ent.mean(), (old - logp).mean(),
                                    ((ratio - 1).abs() > clip).float().mean())):
                stats[k].append(x.item())
    return {k: float(np.mean(v)) for k, v in stats.items()}
