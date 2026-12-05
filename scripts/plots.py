import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from marl.env import LAYOUTS

p = argparse.ArgumentParser()
p.add_argument("--runs-dir", default="runs")
p.add_argument("--results-dir", default="results")
args = p.parse_args()
runs_dir, res_dir = Path(args.runs_dir), Path(args.results_dir)
fig_dir = res_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

COLORS = {"ippo": "#257de0", "mappo": "#f47230", "gated": "#257de0", "env": "#f47230", "potential": "#00b894"}
NAMES = {"cramped_room": "Cramped Room", "asymmetric_advantages": "Asymmetric Advantages",
         "coordination_ring": "Coordination Ring", "forced_coordination": "Forced Coordination",
         "counter_circuit_o_1order": "Counter Circuit"}
INK, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "lines.linewidth": 2, "font.size": 10})


def ci95(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


W = 100


def sma(x, w=W):
    c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0))
    n = np.arange(1, len(x) + 1)
    return (c[1:] - c[np.maximum(n - w, 0)]) / np.minimum(n, w)


def load_runs():
    # {(method, shaping, layout): [column dict per seed]}
    out = {}
    for ep in sorted(runs_dir.glob("*/*/seed*/episodes.csv")):
        cfg_path = ep.parent / "config.yaml"
        if not cfg_path.exists() or not (ep.parent / "model.pt").exists():
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        with open(ep) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        out.setdefault((cfg["method"], cfg["shaping"], cfg["layout"]), []).append(cols)
    return out


def curve(seeds, key):
    # start at episode w: earlier points average over fewer than w episodes
    # seeds with fewer episodes end early; each point averages the seeds that reach it
    n = max(len(s[key]) for s in seeds)
    y = [sma(s[key])[W - 1:] for s in seeds]
    m = np.array([np.mean([v[i] for v in y if i < len(v)]) for i in range(max(n - W + 1, 0))])
    return np.arange(W, n + 1), m, y


def draw(ax, seeds, key, color, label=None):
    x, m, y = curve(seeds, key)
    if not len(x):
        return None
    if len(seeds) > 1:
        for v in y:
            ax.plot(x[:len(v)], v, color=color, lw=0.8, alpha=0.35)
    ax.plot(x, m, color=color, label=label)
    return x[-1], m[-1]


def finish(ax, labels, top_min=0.5):
    # floor the y range so flat zero lines sit above the axis spine
    top = max([top_min] + [l.get_ydata().max() for l in ax.get_lines()])
    ax.set_ylim(-0.04 * top, top * 1.08)
    ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
    ax.margins(x=0.02)
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0, x1 + 0.1 * (x1 - x0))
    # spread end labels vertically so overlapping lines stay readable
    gap, last = 0.07 * top, -np.inf
    for x, y, text in sorted(labels, key=lambda l: l[1]):
        last = max(y, last + gap)
        ax.annotate(text, (x, last), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK, annotation_clip=False)


def learning_curves(runs):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.ravel()
    for ax, layout in zip(axes, LAYOUTS):
        ax.set_title(NAMES[layout])
        ax.set_xlabel("Episode")
        ax.set_ylabel("Soups / episode (100-ep avg)")
        any_run, labels = False, []
        for method in ("ippo", "mappo"):
            seeds = runs.get((method, "gated", layout))
            if not seeds:
                print(f"learning_curves: no {method}-gated runs for {layout}, skipping")
                continue
            pt = draw(ax, seeds, "soups", COLORS[method])
            if pt is None:
                print(f"learning_curves: {method} {layout} has < {W} episodes, skipping")
                continue
            x, y = pt
            labels.append((x, y, method.upper()))
            any_run = True
        if any_run:
            finish(ax, labels)
        else:
            ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes, ha="center", color=INK)
            ax.axis("off")
    axes[-1].axis("off")
    handles = [plt.Line2D([], [], color=COLORS[m], lw=2, label=m.upper()) for m in ("ippo", "mappo")]
    handles.append(plt.Line2D([], [], color="#888888", lw=0.8, alpha=0.6, label="individual seeds"))
    axes[-1].legend(handles=handles, loc="center", frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def shaping_ablation(runs):
    layouts = ("counter_circuit_o_1order", "cramped_room")
    metrics = (("soups", "Soups / episode (100-ep avg)"), ("partial_cooks", "Partial cooks / episode (100-ep avg)"))
    arms = (("ippo", "gated"), ("ippo", "env"), ("ippo", "potential"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    seen = {}
    for i, layout in enumerate(layouts):
        for j, (key, ylabel) in enumerate(metrics):
            ax = axes[i, j]
            ax.set_title(f"{NAMES[layout]}: {key.replace('_', ' ')}")
            ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Episode")
            labels = []
            for method, shaping in arms:
                seeds = runs.get((method, shaping, layout))
                if not seeds:
                    print(f"shaping_ablation: no {method}-{shaping} runs for {layout}, skipping")
                    continue
                label = shaping + (" (1 seed)" if len(seeds) == 1 else "")
                pt = draw(ax, seeds, key, COLORS[shaping], label)
                if pt is None:
                    print(f"shaping_ablation: {method}-{shaping} {layout} has < {W} episodes, skipping")
                    continue
                x, y = pt
                labels.append((x, y, shaping))
                seen[shaping] = label
            if ax.get_lines():
                finish(ax, labels, 1.0 if key == "soups" else 0.5)
    handles = [plt.Line2D([], [], color=COLORS[s], lw=2, label=seen[s]) for _, s in arms if s in seen]
    handles.append(plt.Line2D([], [], color="#888888", lw=0.8, alpha=0.6, label="individual seeds"))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.savefig(fig_dir / "shaping_ablation.png", dpi=150)
    plt.close(fig)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        print(f"{path} missing, skipping")
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def crossplay_stats():
    # {(method, layout): (self_values, cross_values)}
    out, pairs = {}, {}
    for r in read_csv(res_dir / "crossplay.csv"):
        key = (r["method"], r["layout"])
        s, c = out.setdefault(key, ([], []))
        if r["seed_a"] == r["seed_b"]:
            s.append(float(r["mean"]))
        else:
            pairs.setdefault(key, {}).setdefault(frozenset((r["seed_a"], r["seed_b"])), []).append(float(r["mean"]))
    for key, d in pairs.items():
        out[key][1].extend(np.mean(v) for v in d.values())
    return out


def crossplay(cp):
    fig, ax = plt.subplots(figsize=(10, 4))
    w, top = 0.19, 0.5
    rng = np.random.default_rng(0)
    for i, layout in enumerate(LAYOUTS):
        for k, method in enumerate(("ippo", "mappo")):
            vals = cp.get((method, layout))
            if not vals:
                continue
            for h, v in enumerate(vals):
                if not v:
                    continue
                x = i + (2 * k + h - 1.5) * w
                ax.bar(x, np.mean(v), w * 0.92, color=COLORS[method], edgecolor="white" if h == 0 else INK,
                       hatch="//" if h else None, linewidth=0.8)
                ax.scatter(x + rng.uniform(-0.3, 0.3, len(v)) * w, v, s=10, color="black", zorder=3, linewidths=0)
                top = max(top, max(v))
    ax.set_xticks(range(len(LAYOUTS)), [NAMES[l].replace(" ", "\n", 1) for l in LAYOUTS])
    ax.set_ylabel("Soups / episode")
    ax.set_ylim(0, top * 1.12)
    handles = [Patch(color=COLORS[m], label=m.upper()) for m in ("ippo", "mappo")]
    handles += [Patch(facecolor="white", edgecolor=INK, label="self-play"),
                Patch(facecolor="white", edgecolor=INK, hatch="//", label="cross-play")]
    ax.legend(handles=handles, frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "crossplay.png", dpi=150)
    plt.close(fig)


def fmt(v):
    return "—" if not len(v) else f"{np.mean(v):.2f} ± {ci95(v):.2f}"


def seed_cell(ev, **kw):
    r = sorted((r for r in ev if all(r[k] == v for k, v in kw.items())), key=lambda r: int(r["seed"]))
    v = [float(x["mean"]) for x in r]
    return "—" if not v else f"{np.mean(v):.2f} ({' / '.join(f'{x:.2f}' for x in v)})"


def summary(cp):
    allev = [r for r in read_csv(res_dir / "eval.csv") if r["policy"] == "sampled"]
    ev = [r for r in allev if r["shaping"] == "gated"]
    head = ["Layout", "IPPO", "MAPPO"]
    if cp:
        head += ["IPPO self-play", "IPPO cross-play", "MAPPO self-play", "MAPPO cross-play"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for layout in LAYOUTS:
        row = [NAMES[layout]]
        for m in ("ippo", "mappo"):
            row.append(seed_cell(ev, method=m, layout=layout))
        if cp:
            for m in ("ippo", "mappo"):
                s, c = cp.get((m, layout), ([], []))
                row += [fmt(s), fmt(c)]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "| Layout (IPPO) | env | gated | potential |", "|---|---|---|---|"]
    for layout in ("cramped_room", "counter_circuit_o_1order"):
        lines.append("| " + " | ".join([NAMES[layout]] + [seed_cell(allev, method="ippo", layout=layout, shaping=a)
                                                         for a in ("env", "gated", "potential")]) + " |")
    (res_dir / "summary.md").write_text("\n".join(lines) + "\n")


runs = load_runs()
learning_curves(runs)
shaping_ablation(runs)
cp = crossplay_stats()
if cp:
    crossplay(cp)
else:
    print("no crossplay data, skipping crossplay.png")
summary(cp)
print("wrote", fig_dir, res_dir / "summary.md")
