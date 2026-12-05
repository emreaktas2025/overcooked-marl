# overcooked-marl

Two PPO agents learning to cook together in [Overcooked-AI](https://github.com/HumanCompatibleAI/overcooked_ai),
on five layouts, trained with a shared policy and evaluated in self-play and cross-play.

![MAPPO agents on Counter Circuit](results/counter_circuit_o_1order.gif)

Most of the work ended up in the reward, not the algorithm. The environment's built-in shaped
reward can be gamed: on Counter Circuit, agents learn to cook worthless one-onion soups over and
over and never deliver a real one (0/3 seeds). Potential-based shaping removes that exploit, but
the agents then stop using the pots at all (0/1). Gating the two shaping terms that ignore whether
a soup is real gets 2 of 3 seeds to 8–9 soups per episode, and the two failures point at the next
loophole. Cross-play shows how much of the agents' skill is a private convention: on Coordination
Ring every seed delivers 10–12 soups with itself and almost nothing with a partner from another
seed.

## Setup

Each episode is 400 steps. A soup needs three onions in a pot, 20 ticks of cooking, a dish to
carry it, and a trip to the serving counter. It pays 20, split evenly between the two agents.
The five layouts range from a small shared kitchen (Cramped Room) to ones that force a handoff
over a counter (Forced Coordination) or a long loop around a central island (Counter Circuit).

Both chefs are driven by one shared actor-critic, each from its own 96-dim featurized
observation, with no agent ID, so the policy learns both roles. Two variants:

- **IPPO** (de Witt et al. 2020): the critic sees the agent's own observation.
- **MAPPO** (Yu et al. 2022): the critic sees `[own obs, partner obs]`. Each agent lists its own
  observation first, so one critic serves both. The actor is the same as IPPO's.

Every configuration is trained with 3 seeds and evaluated over 100 episodes with sampled
actions. "Solved" below means a seed delivers at least 8 soups per episode in evaluation.

## Reward hacking, and two attempted fixes

In the pinned version of Overcooked-AI, a pot will start cooking with **one or more** onions,
but only a three-onion soup is worth anything on delivery. The env's shaped reward pays 3 for
each onion placed in a pot, 3 for picking up a dish while a pot is in use, and 5 for picking up a
cooked soup. None of these checks whether the soup is real. One onion, an immediate cook, a dish
and a soup pickup pays up to 11. It cooks just as long as a real soup, but it skips two onion
trips and never needs a delivery.

![Shaping ablation](results/figures/shaping_ablation.png)

Three arms, all IPPO, all with the shaping weight annealed linearly to zero at 80% of training:

| Layout | env shaping | gated shaping | potential shaping |
|---|---|---|---|
| Cramped Room | 12.0 (12.0 / 12.0 / 12.0) | 12.0 (12.0 / 12.0 / 12.0) | 12.0 (1 seed) |
| Counter Circuit | **0.0** (0.0 / 0.0 / 0.0) | **5.7** (0.0 / 8.0 / 9.0) | **0.0** (1 seed) |

Soups delivered per episode; mean (per-seed values).

**Env shaping** works on Cramped Room, where the real recipe is cheap enough to find first. On
Counter Circuit all three seeds settle on 10–15 partial cooks per episode and deliver nothing.
After the weight reaches zero at episode 16k, partial cooks fall to 4–9 per episode but don't go
away, and no seed finds the real recipe.

**Potential-based shaping** (F = γΦ(s′) − Φ(s), Ng et al. 1999) can't be farmed by
construction. Its discounted sum over any stretch of an episode is γᵀΦ(s_T) − Φ(s₀), so it
can't change which policy is optimal, only how early credit arrives. Φ counts progress toward a
real soup, and a pot that starts cooking with fewer than three onions drops to zero:

| Term | Φ |
|---|---|
| loose onion (held or on a counter) | 1 |
| onion in a pot that isn't cooking | 3 each |
| pot cooking a valid soup | 12 |
| dish, up to the number of valid cooking or ready pots | 3 |
| valid soup picked up | 17 |

It removes the exploit, but it doesn't help Counter Circuit. Any sequence that ends in an
early-started pot nets exactly zero shaping, and the onion that went in is lost. So potting pays
nothing unless a full soup follows, and one never did: all 26 pots started in the first 1,000
episodes were started early, and potting stopped by about episode 500. On Cramped Room the
same arm solves the layout, about 300 episodes behind env shaping and level with gated shaping.
Potential shaping can't make anything worth more than the sparse reward already makes it. It
only moves credit earlier, and here that credit was cancelled every time a pot started early.

**Gated shaping** keeps the env's onion-placement reward but removes the two payments that
don't depend on the soup being real. A soup pickup pays nothing if the soup is invalid, and a
dish pickup pays nothing unless a valid soup is cooking or ready. Two of three seeds then solve
Counter Circuit, with no partial cooks.

The two failed seeds (IPPO seed 0, MAPPO seed 2) fail the same way. Between episodes 12k and
16k each cooked about 10 full three-onion soups per episode and delivered none. A soup has to be
picked up to free the pot, and a valid soup pickup still pays 5, so cook-and-pick-up was worth
farming while the shaping lasted. Where those soups were set down isn't logged. When the weight
reached zero, the cooking fell apart too. The next step would be to pay for the pickup only once
the soup is delivered.

Gated shaping is used for everything below.

## IPPO vs MAPPO, and why it's not much of a comparison here

![Learning curves](results/figures/learning_curves.png)

| Layout | IPPO | MAPPO |
|---|---|---|
| Cramped Room | 12.0 (12.0 / 12.0 / 12.0) | 12.0 (12.0 / 12.0 / 12.0) |
| Asymmetric Advantages | 19.0 (10.0 / 23.9 / 23.0) | 23.6 (24.0 / 23.0 / 23.8) |
| Coordination Ring | 10.7 (10.0 / 12.0 / 10.0) | 10.0 (10.0 / 10.0 / 10.0) |
| Forced Coordination | 3.3 (0.0 / 10.0 / 0.0) | 7.3 (1.8 / 10.0 / 10.0) |
| Counter Circuit | 5.7 (0.0 / 8.0 / 9.0) | 5.3 (8.0 / 8.0 / 0.0) |

Soups delivered per episode, sampled actions, 100 episodes per seed. Thin lines in the figure are
individual seeds.

Overcooked-AI's standard featurization already includes the partner. Each agent's 96 features
are its own 46, the partner's 46, their relative position and its own absolute position. The
partner's observation is a rearrangement of the same numbers, which I checked step by step. So
the "centralized" critic gets no information the independent one lacks, and the two columns
above are effectively six seeds of one algorithm.

Read that way, the table is a measure of seed variance. Outcomes are bimodal: a seed either finds
a working routine or delivers almost nothing. That's why the figures show individual seeds
rather than a mean ± CI band, which with three seeds is wider than the data range. The MAPPO
column wins on Forced Coordination (2/3 vs 1/3 solved) and on Asymmetric Advantages (3/3 seeds on
the ~23-soup routine vs 2/3). Neither is a meaningful difference at this sample size, and with no
information advantage there's no reason to expect one. A real test would give the critic the
full grid state (the env's lossless state encoding).

## Cross-play

![Cross-play](results/figures/crossplay.png)

Self-play pairs a policy with itself. Cross-play pairs policies from two different seeds, which
tests whether the agents learned *how to cook* or *how to cook with that particular partner*.
Each pair is evaluated for 100 episodes (50 per model ordering, chef assignment randomized each
episode). Each dot is one seed (self-play) or one pair of seeds (cross-play).

- **Coordination Ring**: every seed of both variants scores 10–12 with itself, and cross-play
  is about 0 (IPPO 0.01, MAPPO 0.05). It's probably the direction the agents circle the ring,
  so partners from different seeds block each other. I haven't checked that in rollouts.
- **Forced Coordination**: the two MAPPO seeds that each score 10 on their own deliver 0.3
  together. My guess is they disagree on where to hand onions and dishes across the counter.
- **Counter Circuit**: cross-play is under 1 for both variants.

Cross-play isn't uniformly low. MAPPO pairs on Cramped Room reach 10.9 of 12. On Asymmetric
Advantages, IPPO seeds 1 and 2 score 23.5 together and MAPPO seeds 0 and 2 score 22.5. IPPO on
Cramped Room splits: seeds 1 and 2 work together (11.4), while seed 0 works with neither (1.6).
Where two seeds happened to land on the same conventions, the evaluation shows it. Where they
didn't, a self-play score of 10–12 says nothing about working with a new partner, the gap
Carroll et al. (2019) point out for human partners.

## Implementation notes

- **Truncation.** Time isn't in the observation, so cutting returns off at step 400 would give
  the critic targets it can't predict from what it sees. GAE (Schulman et al. 2016) bootstraps
  from V(s₄₀₀) at the cutoff instead, which is partial-episode bootstrapping in Pardo et al.
  (2018). So the critic estimates an infinite-horizon discounted value; with γ = 0.99 the
  effective horizon is about 100 steps.
- **Per-agent shaped rewards.** Env and gated shaping are credited to the agent that earned
  them. Potential shaping is a team-level term, split evenly. The sparse delivery reward is
  always split evenly.
- **PPO** (Schulman et al. 2017): each update uses 10 episodes (4,000 env steps, 8,000 agent
  transitions), 4 epochs of 20 minibatches of 400. Clip 0.2, entropy 0.01, γ 0.99, λ 0.95, lr 3e-4
  annealed to 0, separate 256-unit actor and critic MLPs. All in
  [`configs/default.yaml`](configs/default.yaml).
- **Training budgets**: 8k episodes (Cramped Room, Asymmetric Advantages), 12k (Coordination
  Ring, Forced Coordination), 20k (Counter Circuit).

The code is small on purpose: [`marl/`](marl) is about 400 lines (env wrapper, shaping, network,
PPO, trainer, evaluation). [`tests/`](tests) covers the parts that silently break results: the
GAE truncation bootstrap and episode boundaries, agent-order reward mapping, Φ telescoping and
the partial-cook penalty, the shaping gate, and the MAPPO critic input order.

## Reproduce

```bash
pip install -r requirements.txt        # Python 3.10
python -m pytest

# one run: 1–5 hours on one core depending on layout
python scripts/train.py --layout counter_circuit_o_1order --method mappo --shaping gated --seed 0

# the full study: 30 main runs + 8 ablation runs, process pool
python scripts/sweep.py --grid main --workers 10
python scripts/sweep.py --grid ablation --workers 10

python scripts/evaluate.py     # results/eval.csv
python scripts/crossplay.py    # results/crossplay.csv
python scripts/plots.py        # results/figures/, results/summary.md
```

The full study is about 470k episodes, roughly 75 CPU-hours at 0.45–0.9 s per episode. 11 runs
were trained on an M2 Pro and 27 on a Slurm cluster (scripts in [`ice/`](ice)), so wall-clock
times differ between runs. Each run is seeded and single-threaded.

[`models/`](models) has the best of the three seeds for each variant and layout, by evaluation
score, together with its config. To watch one:

```bash
python scripts/render_gif.py --run-dir models/mappo_forced_coordination --out forced.gif
```

## Limitations and next steps

- Three seeds per configuration, and one for the potential-shaping arm. The env-shaping failure
  is consistent (all three seeds farm partial cooks and deliver nothing), but 0/3 vs 2/3
  solved is not a statistically meaningful difference on its own. The case for gating rests on
  the mechanism visible in the logs.
- Gated shaping still pays for picking up a valid soup that never gets delivered. That's what
  the two failed Counter Circuit seeds farmed.
- The MAPPO critic here has no extra information (see above). A proper comparison needs a
  critic on the full state.
- All partners are self-play partners. The cross-play gap is the obvious next target:
  other-play (Hu et al. 2020), population training, or a behavior-cloned human-proxy partner
  (Carroll et al. 2019).
- The potential-function weights were set by hand, not tuned.

## References

- Carroll et al. *On the Utility of Learning about Humans for Human-AI Coordination.* NeurIPS 2019.
- de Witt et al. *Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?* 2020.
- Hu et al. *"Other-Play" for Zero-Shot Coordination.* ICML 2020.
- Ng, Harada & Russell. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping.* ICML 1999.
- Pardo et al. *Time Limits in Reinforcement Learning.* ICML 2018.
- Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016.
- Schulman et al. *Proximal Policy Optimization Algorithms.* 2017.
- Yu et al. *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games.* NeurIPS 2022 (Datasets and Benchmarks).
