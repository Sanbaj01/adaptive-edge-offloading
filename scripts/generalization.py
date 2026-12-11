"""Adaptability test: train/tune once, then test frozen under changed conditions.

Two training regimes are compared, each with PPO (several seeds) and the probe
rule tuned on the same training distribution:
    medium      fixed network settings with medium hidden bandwidth drops
    randomized  network settings drawn at random every training episode

Test conditions start from the medium settings and change one thing. The last
conditions lie outside the randomized training ranges. For reference we report
the probe rule re-tuned on each test condition (hand recalibration) and the oracle.

    python scripts/generalization.py

Writes generalization.csv / .md / .png into runs/generalization/.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from offload import ROOT, load_config
from offload.baselines import Oracle, always_onboard
from offload.evaluation import PPOPolicy, run_episodes, tune_probe_rule

GROUPS = {
    "medium": ["drops_medium", "drops_medium_s1", "drops_medium_s2"],
    "randomized": ["randomized_s0", "randomized_s1", "randomized_s2"],
    "randomized_mem": ["randomized_mem_s0", "randomized_mem_s1", "randomized_mem_s2"],
}
RULE_GROUPS = ["medium", "randomized"]  # randomized_mem trains on the same settings as randomized
CONDITIONS = [
    ("As trained (medium)", []),
    ("No drops", ["congestion.p_start=0"]),
    ("More frequent drops", ["congestion.p_start=0.05"]),
    ("Longer drops (~3 s)", ["congestion.p_end=0.033"]),
    ("Shorter drops (~0.3 s)", ["congestion.p_end=0.3"]),
    ("Harsher drops (x0.15 bw)", ["congestion.bandwidth_factor=0.15"]),
    ("Milder drops (x0.5 bw)", ["congestion.bandwidth_factor=0.5"]),
    ("Drops visible in ping (+4 ms)", ["congestion.ping_extra_ms=4"]),
    ("Slower WiFi (3 Mbps max)", ["link.bandwidth_max_mbps=3.0"]),
    ("Faster WiFi (6 Mbps max)", ["link.bandwidth_max_mbps=6.0"]),
    ("Higher base ping (8 ms)", ["link.rtt_min_ms=8"]),
    ("Lower base ping (2 ms)", ["link.rtt_min_ms=2"]),
    ("Base ping 12 ms (outside range)", ["link.rtt_min_ms=12"]),
    ("WiFi 2 Mbps max (outside range)", ["link.bandwidth_max_mbps=2.0"]),
]
N_OUTSIDE = 2
SCENARIOS = ["good", "degrading", "intermittent"]
EPISODES = 30  # per scenario, per condition
SEED = 2000    # disjoint from training, tuning and the main evaluation

BLUE, PINK, AQUA, INK = "#2a78d6", "#e87ba4", "#1baf7a", "#52514e"


def test_cfg(overrides):
    cfg = load_config(ROOT / "runs" / GROUPS["medium"][0] / "config.yaml", overrides)
    cfg["randomize"] = {}  # test conditions are fixed, never randomized
    return cfg


def evaluate_condition(args):
    name, cfg, policies = args
    import torch
    torch.set_num_threads(1)

    policies = dict(policies)
    for group, runs in GROUPS.items():
        for i, run in enumerate(runs):
            policies[f"ppo_{group}_s{i}"] = PPOPolicy(ROOT / "runs" / run)
    policies["oracle"] = Oracle(cfg)

    rows = []
    for method, pol in policies.items():
        for s in SCENARIOS:
            df = run_episodes(cfg, pol, EPISODES, SEED, scenario=s)
            ep = df.groupby("episode")["reward"].mean()
            rows += [{"condition": name, "method": method, "scenario": s, "episode": e, "reward": r}
                     for e, r in ep.items()]
    print(f"  done: {name}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "generalization"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with Pool() as pool:
        frozen = {}
        for group in RULE_GROUPS:
            print(f"tuning probe rule on '{group}' training settings:")
            frozen[f"probe_{group}"] = tune_probe_rule(load_config(ROOT / "runs" / GROUPS[group][0] / "config.yaml"), pool)
        jobs = []
        for name, overrides in CONDITIONS:
            cfg = test_cfg(overrides)
            retuned = tune_probe_rule(cfg, pool, verbose=False)
            jobs.append((name, cfg, {"always_onboard": always_onboard, **frozen, "probe_retuned": retuned}))
        print("evaluating conditions...")
        rows = sum(pool.map(evaluate_condition, jobs), [])

    df = pd.DataFrame(rows)
    df.to_csv(out / "generalization_episodes.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "generalization.csv", index=False)
    table = summary.to_markdown(index=False, floatfmt=".3f")
    (out / "generalization.md").write_text(table + "\n")
    print(table)
    plot(summary, out / "generalization.png")
    print(f"\nwrote {out / 'generalization.png'}")


def ci(d):
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), half


def summarize(df):
    wide = df.pivot_table(index=["condition", "scenario", "episode"], columns="method", values="reward")
    for group, runs in GROUPS.items():
        wide[f"ppo_{group}"] = wide[[f"ppo_{group}_s{i}" for i in range(len(runs))]].mean(axis=1)
    rows = []
    for name, _ in CONDITIONS:
        w = wide.loc[name]
        row = {"condition": name}
        for m in ["always_onboard", "probe_medium", "probe_randomized", "probe_retuned",
                  "ppo_medium", "ppo_randomized", "ppo_randomized_mem", "oracle"]:
            row[m] = w[m].mean()
        for group, runs in GROUPS.items():
            seed_means = w[[f"ppo_{group}_s{i}" for i in range(len(runs))]].mean()
            row[f"ppo_{group}_min"], row[f"ppo_{group}_max"] = seed_means.min(), seed_means.max()
        for g in ["randomized", "randomized_mem"]:
            for ref in ["probe_randomized", "probe_retuned"]:
                m, h = ci(w[f"ppo_{g}"] - w[ref])
                row[f"{g}_minus_{ref}"], row[f"ci_{g}_{ref}"] = m, h
        rows.append(row)
    return pd.DataFrame(rows)


def plot(s, path):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True, constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(s))[::-1].astype(float)
    y[-N_OUTSIDE:] -= 0.6  # visual gap before the out-of-range conditions

    ax.scatter(s.oracle, y, marker="|", s=250, color=INK, lw=2, label="Oracle", zorder=3)
    ax.scatter(s.always_onboard, y, s=45, color=AQUA, label="Always onboard", zorder=3)
    ax.scatter(s.probe_medium, y, s=45, color=PINK, label="Probe rule, tuned on medium", zorder=3)
    ax.scatter(s.probe_randomized, y, s=55, marker="s", color=PINK, label="Probe rule, tuned on randomized", zorder=3)
    ax.scatter(s.probe_retuned, y, s=55, color=PINK, facecolors="none", lw=1.8,
               label="Probe rule, re-tuned per condition", zorder=3)
    for g, marker, face, label in [("medium", "D", "white", "PPO trained on medium"),
                                   ("randomized", "D", BLUE, "PPO trained on randomized"),
                                   ("randomized_mem", "^", "#0d366b", "PPO randomized + memory")]:
        ax.errorbar(s[f"ppo_{g}"], y, xerr=[s[f"ppo_{g}"] - s[f"ppo_{g}_min"], s[f"ppo_{g}_max"] - s[f"ppo_{g}"]],
                    fmt=marker, ms=7, color=BLUE, mfc=face, mec=BLUE, mew=1.5, elinewidth=2, capsize=0,
                    label=label + " (3 seeds)", zorder=4)
    ax.set_yticks(y, s.condition)
    ax.set_xlabel("Mean reward per tick (higher is better)")
    ax.set_title("All methods frozen after training/tuning", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3)

    for g, marker, face, off, label in [("randomized_mem", "^", "#0d366b", 0.15, "PPO randomized + memory"),
                                        ("randomized", "D", BLUE, -0.15, "PPO randomized, no memory")]:
        ax2.errorbar(s[f"{g}_minus_probe_retuned"], y + off, xerr=s[f"ci_{g}_probe_retuned"], fmt=marker, ms=6,
                     color=BLUE, mfc=face, mec=BLUE, mew=1.5, elinewidth=2, capsize=0, label=label)
    ax2.axvline(0, color="#898781", lw=1)
    ax2.set_xlabel("PPO minus rule re-tuned per condition (95% CI)")
    ax2.set_title("Positive = PPO beats hand recalibration", loc="left", fontsize=10)
    ax2.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08))

    for a in (ax, ax2):
        a.grid(axis="x", color="#e4e3df", lw=0.8)
        a.tick_params(colors="#52514e")
        a.axhline(y[-N_OUTSIDE] + 0.8, color="#c3c2b7", lw=0.8, ls="--")
    fig.suptitle("Adaptability: can one PPO policy replace per-network recalibration?",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
