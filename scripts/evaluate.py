"""Evaluate the PPO policy against the baselines.

Produces, in the run directory:
    sweep.csv / sweep.png   metrics vs. link quality (held roughly constant per episode)
    scenarios.csv / .md     metrics per named scenario (good, degrading, intermittent)

    python scripts/evaluate.py [--run runs/ppo]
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
from offload.baselines import Oracle, always_offload, always_onboard
from offload.evaluation import PPOPolicy, metrics, paired_diff, run_episodes, tune_probe_rule, tune_threshold

# Categorical slots 1-5 of the reference palette, in fixed order.
COLORS = {"ppo": "#2a78d6", "always_offload": "#eb6834", "always_onboard": "#1baf7a",
          "threshold": "#eda100", "probe_rule": "#e87ba4"}
LABELS = {"ppo": "PPO policy", "always_offload": "Always offload", "always_onboard": "Always onboard",
          "threshold": "Ping-threshold rule", "probe_rule": "Ping + probe rule"}
REF = "#898781"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "ppo"))
    args = ap.parse_args()
    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    ec = cfg["eval"]

    with Pool() as pool:
        threshold = tune_threshold(cfg, pool)
        probe = tune_probe_rule(cfg, pool)

    policies = {
        "ppo": PPOPolicy(run),
        "always_offload": always_offload,
        "always_onboard": always_onboard,
        "threshold": threshold,
        "probe_rule": probe,
        "oracle": Oracle(cfg),
    }

    # Upper bound from the notes: always offload with no deadline = edge accuracy.
    upper = cfg["edge"]["accuracy"]

    sweep = []
    for q in np.linspace(0.05, 1.0, ec["q_levels"]):
        for name, pol in policies.items():
            df = run_episodes(cfg, pol, ec["episodes_per_point"], ec["seed"], scenario="constant", q_level=q)
            sweep.append({"method": name, "q": q, **metrics(df)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(run / "sweep.csv", index=False)

    scen, raw = [], {}
    for s in ["good", "degrading", "intermittent"]:
        for name, pol in policies.items():
            df = run_episodes(cfg, pol, ec["episodes_per_scenario"], ec["seed"], scenario=s)
            raw[s, name] = df
            scen.append({"scenario": s, "method": name, **metrics(df)})
    scen = pd.DataFrame(scen)
    scen.to_csv(run / "scenarios.csv", index=False)
    table = scen.to_markdown(index=False, floatfmt=".3f")
    (run / "scenarios.md").write_text(table + "\n")
    print(table)

    plot_sweep(sweep, cfg, upper, run / "sweep.png")
    print(f"\nwrote {run / 'sweep.png'}")

    order = ["always_onboard", "always_offload", "threshold", "probe_rule", "ppo", "oracle"]
    print("\nMean reward per tick (higher is better):")
    print(scen.pivot(index="scenario", columns="method", values="mean_reward")[order].round(3).to_markdown())

    print(f"\nPPO minus best rule, per-episode reward, 95% CI over {ec['episodes_per_scenario']} paired episodes:")
    for s in ["good", "degrading", "intermittent"]:
        best = max(["threshold", "probe_rule"], key=lambda n: raw[s, n]["reward"].mean())
        m, h = paired_diff(raw[s, "ppo"], raw[s, best])
        verdict = "PPO better" if m - h > 0 else "rule better" if m + h < 0 else "no clear difference"
        print(f"  {s:13s} vs {best:10s}: {m:+.3f} ± {h:.3f}  -> {verdict}")

    ppo = scen[scen.method == "ppo"].set_index("scenario")
    oracle = scen[scen.method == "oracle"].set_index("scenario")
    print(f"\nPPO vs. targets. Original: success among hits >= {upper - 0.10:.2f}. "
          f"Proposed: on-time success >= 90% of oracle.")
    for s, r in ppo.iterrows():
        ratio = r.on_time_success / oracle.loc[s, "on_time_success"]
        print(f"  {s:13s} hit={r.deadline_hit_rate:.3f} [{'PASS' if r.deadline_hit_rate > 0.9 else 'FAIL'}]  "
              f"original={r.success_among_hits:.3f} [{'PASS' if r.success_among_hits >= upper - 0.10 else 'FAIL'}]  "
              f"vs-oracle={ratio:.1%} [{'PASS' if ratio >= 0.9 else 'FAIL'}]")


def plot_sweep(sweep, cfg, upper, path):
    panels = [
        ("deadline_hit_rate", "Deadline-hit rate", 0.9, "90% target"),
        ("on_time_success", "On-time task success\n(correct and within deadline)", upper, "Edge accuracy (no deadline)"),
        ("offload_rate", "Offload rate", None, None),
    ]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, (col, title, ref, ref_label) in zip(axes, panels):
        d = sweep[sweep.method == "oracle"]
        ax.plot(d.q, d[col], color="#52514e", lw=1.5, ls="--", label="Oracle (knows true WiFi)")
        for name in COLORS:
            d = sweep[sweep.method == name]
            ax.plot(d.q, d[col], color=COLORS[name], lw=2, marker="o", ms=4, label=LABELS[name])
        if ref is not None:
            ax.axhline(ref, color=REF, lw=1, ls=":")
            ax.text(0.02, ref + 0.02, ref_label, color="#52514e", fontsize=8, transform=ax.get_yaxis_transform())
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Link quality q")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(axis="y", color="#e4e3df", lw=0.8)
        ax.tick_params(colors="#52514e")
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    c = cfg["congestion"]
    drops = "no hidden bandwidth drops" if c["p_start"] <= 0 else \
        f"hidden bandwidth drops: start p={c['p_start']}, bandwidth x{c['bandwidth_factor']}"
    fig.suptitle(f"Offload policy vs. baselines ({cfg['episode']['deadline_ms']} ms deadline, {drops})",
                 x=0.01, ha="left", fontsize=11)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
