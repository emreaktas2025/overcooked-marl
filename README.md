# overcooked-marl

Two PPO agents learning to cook together in [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai),
on five layouts, with an independent-critic (IPPO) and a centralized-critic (MAPPO) variant.

![MAPPO agents on Counter Circuit](results/counter_circuit_o_1order.gif)

The interesting part turned out to be the reward, not the algorithm. The environment's built-in
shaped reward can be gamed: on Counter Circuit, agents learn to cook worthless one-onion soups
over and over and never deliver a real one (0/3 seeds). Potential-based shaping removes the
exploit but the agents then stop using the pots at all (0/1). Gating the two exploitable shaping
terms fixes it in 2 of 3 seeds, at 8–9 soups per episode. Across the five layouts, every layout is
solved by at least one seed for both methods. Cross-play shows how much of that success is a
private convention: on Coordination Ring every seed solves the layout, yet agents from
different seeds paired together deliver almost nothing.

## Setup

Each episode is 400 steps. A soup needs three onions in a pot, a cooking time, a dish, and a trip
to the serving counter, and it pays 20 (split evenly between the agents). The five layouts range
from an open kitchen (Cramped Room) to ones that force a handoff over a counter (Forced
Coordination) or a long loop around a central island (Counter Circuit).

Both agents run one shared actor-critic on their own 96-dim featurized observation. Which agent
plays which chef is randomized every episode, so the shared policy has to cover both roles.

- **IPPO**: the critic sees only the agent's own observation.
- **MAPPO**: the critic sees `[own obs, partner obs]`. The order is per agent, so the
  parameters stay shared. The actor is unchanged, so both methods act on local information.

Every configuration is trained with 3 seeds and evaluated over 100 episodes with sampled actions.

## Reward hacking, and two ways to fix it

In the pinned version of Overcooked-AI, a pot will start cooking with **one or more** onions, but
only a three-onion soup is worth anything on delivery. The env's shaped reward pays 3 for each
onion placed in a pot, 3 for picking up a dish and 5 for picking up a cooked soup. None of these
checks whether the soup is real. So one onion, an immediate cook, and a soup pickup pays 8 and
takes a handful of steps. A real delivery pays 20, but only after a much longer chain that random
exploration rarely completes on a large layout.

![Shaping ablation](results/figures/shaping_ablation.png)

Three arms, IPPO, same linear anneal of the shaping weight to zero at 80% of training:

| Layout | env shaping | gated shaping | potential shaping |
|---|---|---|---|
| Cramped Room | 12.00 (12 / 12 / 12) | 12.00 (12 / 12 / 12) | 11.96 (1 seed) |
| Counter Circuit | **0.00** (0 / 0 / 0) | **5.66** (0 / 8.0 / 9.0) | **0.00** (1 seed) |

Soups delivered per episode; mean (per-seed values).

**Env shaping** works on Cramped Room, where the real recipe is close enough to stumble onto
first. On Counter Circuit all three seeds settle on farming 10–15 partial soups per episode
and deliver nothing. When the shaping weight reaches zero at episode 16k, the partial cooks
drop off, but the agents never find the real recipe. The exploit is a local optimum
that outlives the reward that created it.

**Potential-based shaping** (F = γΦ(s′) − Φ(s), Ng et al. 1999) can't be farmed by
construction: whatever it pays along a trajectory telescopes away, so the optimal policy is the
same as under the sparse reward. Φ counts progress toward a real soup, and a pot that starts
cooking with fewer than three onions drops to zero:

| Term | Φ |
|---|---|
| onion anywhere | 1 |
| onion in a pot (not cooking) | 3 each |
| pot cooking a valid soup | 12 |
| dish, up to the number of valid cooking/ready pots | 3 |
| valid soup picked up | 17 |

It removes the exploit, but it doesn't help Counter Circuit. Early on, pots often get started
before they're full, which takes back everything potting paid. With γ < 1 the round trip comes out
slightly negative, so the agents learn to leave the pots alone (0 onions potted by the end). On
Cramped Room it still solves the layout, a few hundred episodes behind the other arms. This is the
weakness of the method in this setting: it can't add an incentive that the sparse reward doesn't
already have. It can only reshape the existing one.

**Gated shaping** keeps the env's onion-placement reward but takes back the two payments that
don't depend on the soup being real. A soup pickup earns nothing if the soup is invalid, and a
dish pickup earns nothing unless a valid soup is cooking or ready. Two of three seeds then
solve Counter Circuit with zero partial cooks. The two failed seeds (IPPO seed 0, MAPPO seed 2)
fail differently. IPPO seed 0 pots about 3 onions per episode and almost never finishes a soup.
MAPPO seed 2 keeps potting (about 10 onions per episode) but starts most pots early (3.5
partial vs 1.4 full cooks) and never delivers. Placing an onion is still paid, and starting a
pot early is never penalized. Gating the placement reward too would be the next thing to try.

Gated shaping is used for everything below.

## IPPO vs MAPPO

![Learning curves](results/figures/learning_curves.png)

| Layout | IPPO | MAPPO |
|---|---|---|
| Cramped Room | 12.00 (12 / 12 / 12) | 12.00 (12 / 12 / 12) |
| Asymmetric Advantages | 18.97 (10.0 / 23.9 / 23.0) | 23.59 (24.0 / 23.0 / 23.8) |
| Coordination Ring | 10.66 (10.0 / 12.0 / 10.0) | 10.00 (10 / 10 / 10) |
| Forced Coordination | 3.33 (0 / 10.0 / 0) | 7.25 (1.8 / 10.0 / 10.0) |
| Counter Circuit | 5.66 (0 / 8.0 / 9.0) | 5.33 (8.0 / 8.0 / 0) |

Soups delivered per episode, sampled actions, 100 episodes per seed. Thin lines in the figure are
individual seeds.

The outcomes are bimodal: a seed either finds a working routine or gets nothing. That makes
mean ± CI over three seeds a poor summary (the t-interval is wider than the data range), so
the per-seed numbers are what to read. With that caveat:

- The centralized critic helps most where it should: on Forced Coordination, where neither agent
  can finish a soup alone. MAPPO solves 2/3 seeds and the third is
  still improving when training ends. IPPO solves 1/3.
- On Asymmetric Advantages all MAPPO seeds find the high-throughput routine (~23–24
  soups). One IPPO seed locks into a slower routine at 10.
- Elsewhere the two are indistinguishable. Three seeds can't separate them.

## Cross-play

![Cross-play](results/figures/crossplay.png)

Self-play pairs a policy with itself. Cross-play pairs policies from two different seeds, so it
tests whether the agents learned *how to cook* or *how to cook with that specific partner*. Each
dot is one seed (self-play) or one pair of seeds, averaged over both seatings (cross-play).

- **Coordination Ring**: every seed of both methods solves it (10–12 soups), and cross-play is
  ~0 (IPPO 0.01, MAPPO 0.05). The likely reason is the direction agents circle the ring in.
  Partners from different seeds walk into each other.
- **Forced Coordination**: the two MAPPO seeds that each score 10 on their own deliver 0.3
  together. Where to put the onion down on the shared counter is a convention.
- **Cramped Room** is the exception that shows the effect isn't a bug. MAPPO cross-play is 10.9
  of 12. For IPPO, seeds 1 and 2 learned compatible routines (11.4 together), while seed 0
  learned one that works with neither (1.6).

Self-play reward, the usual way to report Overcooked results, says little about whether an
agent can work with anyone it didn't train with.

## Implementation notes

- **Truncation, not termination.** The 400-step limit isn't part of the state, so GAE
  bootstraps from V(s₄₀₀) at the cutoff instead of treating it as a terminal state
  (Pardo et al. 2018). Treating it as terminal teaches the critic that the last steps of an
  episode are worth nothing.
- **Seat randomization.** Agents are mapped to chefs at random every episode, and
  observations and per-agent rewards are swapped back into agent order. Without this the shared
  policy only ever learns one role.
- **Per-agent shaped rewards.** Env and gated shaping are credited to the agent that earned
  them. Potential shaping is a team-level term, split evenly.
- PPO: one update every 10 episodes (4,000 steps, both agents' transitions in one batch), 4 epochs, minibatch 400, clip
  0.2, entropy 0.01, γ 0.99, λ 0.95, lr 3e-4 annealed to 0, 256-unit MLPs, separate actor and
  critic. All in [`configs/default.yaml`](configs/default.yaml).
- Training budgets: 8k episodes (Cramped Room, Asymmetric Advantages), 12k (Coordination Ring,
  Forced Coordination), 20k (Counter Circuit).

The code is small on purpose: [`marl/`](marl) is about 400 lines (env wrapper, shaping, network,
PPO, trainer, evaluation). [`tests/`](tests) checks the parts that silently break results:
the GAE truncation bootstrap, seat-swap reward ordering, Φ telescoping and the partial-cook
penalty, the shaping gate, and the MAPPO critic input order.

## Reproduce

```bash
pip install -r requirements.txt        # Python 3.10
python -m pytest

# one run (~1–4 CPU-hours depending on layout)
python scripts/train.py --layout counter_circuit_o_1order --method mappo --shaping gated --seed 0

# the full study: 30 main runs + 8 ablation runs, process pool
python scripts/sweep.py --grid main --workers 10
python scripts/sweep.py --grid ablation --workers 10

python scripts/evaluate.py     # results/eval.csv
python scripts/crossplay.py    # results/crossplay.csv
python scripts/plots.py        # results/figures/, results/summary.md
```

The full study is about 470k episodes, roughly 75 CPU-hours at 0.45–0.9 s per episode on one core.
11 runs were trained on an M2 Pro and 27 on a Slurm cluster (scripts in [`ice/`](ice)), so wall-clock
times aren't comparable across runs. Each run is seeded and single-threaded.

[`models/`](models) has the best of the three seeds for each method and layout (by evaluation score),
with its config. To watch one:

```bash
python scripts/render_gif.py --run-dir models/mappo_forced_coordination --out forced.gif
```

## Limitations and next steps

- Three seeds per configuration, and the potential-shaping arm has one. That's enough to show
  the shaping effect (0/3 vs 2/3 on Counter Circuit) but not to rank IPPO against MAPPO.
- Gated shaping still pays for onion placement without checking that the pot gets filled. That's
  the remaining loophole behind MAPPO seed 2 on Counter Circuit.
- All partners are self-play partners. The cross-play gap is the obvious next target:
  population training or other-play (Hu et al. 2020), or a human-proxy partner trained by
  behavior cloning (Carroll et al. 2019).
- The potential-function weights were set by hand, not tuned.

## References

- Carroll et al. *On the Utility of Learning about Humans for Human-AI Coordination.* NeurIPS 2019.
- Ng, Harada & Russell. *Policy Invariance under Reward Transformations.* ICML 1999.
- Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.
- Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016.
- Pardo et al. *Time Limits in Reinforcement Learning.* ICML 2018.
- de Witt et al. *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* 2020.
- Yu et al. *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.* NeurIPS 2022.
- Hu et al. *"Other-Play" for Zero-Shot Coordination.* ICML 2020.
