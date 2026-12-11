"""Figures and numbers for the project report, read straight from the result files.

Run from anywhere with the `mrs` conda env (reads ../runs, writes next to this file):
    python make_figures.py
Writes figures/*.pdf, figures/*.png and numbers.json next to this file.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = Path(__file__).resolve().parent.parent  # the repository root
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJ))
ISAAC = PROJ / "runs" / "isaac"

BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "pdf.fonttype": 42,
})


def res(name):
    return json.load(open(ISAAC / name / "results.json"))


def ppo_margins(name, prefix):
    """PPO minus the eval's reference rule, per seed (deterministic policies only)."""
    j = res(name)
    out = []
    for k, v in j["results"].items():
        if k.startswith(prefix) and not k.endswith("_sampled"):
            if "diff_vs_ref" in v:
                out.append((v["diff_vs_ref"], v["ci95"]))
            else:
                out.append((v["minus_best"], v["ci95_best"]))
    assert len(out) == 3, (name, prefix, out)
    return out


def trace_rows(path, section, prefix):
    """Parse a scripts/trace_replay.py result table: method -> (reward, diff, ci)."""
    rows, on = [], False
    for line in open(path):
        if line.startswith("==="):
            on = section in line
            continue
        if on and line.startswith(prefix):
            parts = line.split()
            diff, ci = float(parts[-3]), float(parts[-1])
            rows.append((diff, ci))
    assert len(rows) == 3, (path, section, prefix, rows)
    return rows


numbers = {}

# ---------------------------------------------------------------- 1. ESP32 map
from offload.traces import map_pools, flight_loops, spots  # noqa: E402

pools, xy = map_pools(), spots()
nice = {
    "desk": "Desk (laptop)", "center_bed": "Bed", "door_corner": "Bedroom door", "closet_corner": "Closet",
    "window_corner": "Window", "outside_door": "Hall", "outside_tv_table": "TV table",
    "outside_main_door": "Main door", "outside_island": "Kitchen island", "outside_pantry_corner": "Pantry",
    "outside_sofa": "Sofa", "outside_door_stive": "Stove", "Outside_patio": "Patio",
}
spot_rows = []
for k, v in pools.items():
    spot_rows.append({
        "spot": nice[k], "key": k, "n": int(len(v["xfer"])), "dist_m": round(math.dist((0, 0), xy[k]), 2),
        "ping_med": round(float(np.median(v["ping"])), 2), "xfer_med": round(float(np.median(v["xfer"])), 1),
        "xfer_over50": round(float(np.mean(v["xfer"] > 50)), 2), "rssi_med": int(np.median(v["rssi"])),
    })
spot_rows.sort(key=lambda r: r["xfer_med"])
numbers["spots"] = spot_rows
loops = flight_loops()
fx = np.concatenate([l["xfer"] for l in loops])
fs = np.concatenate([l["spot"] for l in loops])
big = fx > 100
numbers["flight"] = {
    "rows_in_loops": int(len(fx)), "loops": len(loops),
    "loop_medians": [round(float(np.median(l["xfer"])), 1) for l in loops],
    "max_xfer_ms": round(float(fx.max()), 0), "n_over_100": int(big.sum()),
    "share_over_100_sofa_patio": round(float(np.isin(fs[big], ["outside_sofa", "Outside_patio"]).mean()), 2),
}

fig, ax = plt.subplots(figsize=(6.3, 3.4))
y = np.arange(len(spot_rows))
ax.hlines(y, [r["ping_med"] for r in spot_rows], [r["xfer_med"] for r in spot_rows], color=GRID, lw=2)
ax.scatter([r["ping_med"] for r in spot_rows], y, s=28, color=GREY, zorder=3, label="Ping round trip (median)")
ax.scatter([r["xfer_med"] for r in spot_rows], y, s=28, color=BLUE, zorder=3, label="12 KB transfer (median)")
for i, r in enumerate(spot_rows):
    ax.text(r["xfer_med"] + 2, i, f'{r["xfer_med"]:.0f} ms, {r["rssi_med"]} dBm', va="center", fontsize=7.5, color=INK2)
ax.set_yticks(y, [r["spot"] for r in spot_rows])
ax.set_xlabel("Milliseconds")
ax.set_xlim(0, 95)
ax.tick_params(axis="y", length=0)
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "esp32_map.pdf", metadata={"CreationDate": None})
fig.savefig(FIG / "esp32_map.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 2. summary of PPO margins
T = PROJ / "runs" / "trace"
summary = [
    # label, real walk?, list of (diff, ci)
    ("Replay, PPO trained on the apartment map (60 ms)", True,
     trace_rows(T / "eval_d60.txt", "deadline 60 ms: flight", "PPO link_rssi s")),
    ("Replay, PPO trained on generated worlds (60 ms)", True,
     trace_rows(T / "eval_random_d60.txt", "flight replay", "PPO link_rssi s")),
    ("Replay, generated worlds, held-out worlds (60 ms)", False,
     trace_rows(T / "eval_random_d60.txt", "held-out generated worlds", "PPO link_rssi s")),
    ("Isaac arena, Fourier position, vs zone-map rule", False, ppo_margins("check_fullmap_nodrop", "ppo_enc")),
    ("Isaac arena, Fourier position, vs full-map rule", False, None),
    ("Isaac apartment PPO on the walk (60 ms)", True, ppo_margins("flight_d60", "ppo_apt_link_rssi_s")),
    ("Isaac generated-world PPO on the walk (60 ms)", True, ppo_margins("flight_d60", "ppo_synth_link_rssi_s")),
    ("Team of 3, one edge server, walk (100 ms)", True, ppo_margins("flight_team3_d100", "ppo_link_rssi_team")),
    ("Team of 3, one edge server, walk (60 ms)", True, ppo_margins("flight_team3_d60", "ppo_link_rssi_team")),
    ("Team of 3, measured accuracy (hard), walk (60 ms)", True,
     ppo_margins("flight_team3m_camera_hard_d60", "ppo_link_rssi_team")),
    ("Team of 5, one edge server, walk (100 ms)", True, ppo_margins("flight_team5_d100", "ppo_link_rssi_team")),
    ("Team of 5, one edge server, walk (60 ms)", True, ppo_margins("flight_team5_d60", "ppo_link_rssi_team")),
    ("Team of 5, two fixed stations (100 ms)", False, ppo_margins("eval_st2_t5_d100", "ppo_link_rssi_team")),
    ("Team of 5, PPO-driven mobile station (100 ms)", False, None),
]
# arena: margin vs zone-map rule is minus_best_nomap in check_fullmap_nodrop; vs full map is minus_best
j = res("check_fullmap_nodrop")["results"]
enc = [v for k, v in j.items() if k.startswith("ppo_enc") and not k.endswith("_sampled")]
summary[3] = (summary[3][0], False, [(v["minus_best_nomap"], v["ci95_best_nomap"]) for v in enc])
summary[4] = (summary[4][0], False, [(v["minus_best"], v["ci95_best"]) for v in enc])
mob = []
for s in range(3):
    r = res(f"eval_mapt_stppo_t5_s{s}")["results"][f"ppo_route_s{s}"]
    mob.append((r["minus_best"], r["ci95_best"]))
summary[13] = (summary[13][0], False, mob)

numbers["summary"] = [
    {"label": l, "real_walk": w, "seeds": [round(d, 4) for d, c in m], "ci_max": round(max(c for d, c in m), 4)}
    for l, w, m in summary
]

fig, ax = plt.subplots(figsize=(6.3, 4.6))
for i, (label, walk, m) in enumerate(summary[::-1]):
    d = [x for x, _ in m]
    ax.hlines(i, min(d), max(d), color=BLUE if walk else GREY, lw=2)
    ax.scatter(d, [i] * 3, s=26, zorder=3, facecolor=BLUE if walk else "white",
               edgecolor=BLUE if walk else GREY, linewidth=1.4)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(summary)), [s[0] for s in summary[::-1]], fontsize=7.8)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("PPO reward minus the best tuned rule\n(one dot per training seed)")
ax.scatter([], [], s=26, color=BLUE, label="Tested on the recorded walk")
ax.scatter([], [], s=26, facecolor="white", edgecolor=GREY, label="Tested in simulation only")
fig.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.8)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(FIG / "summary_margins.pdf", metadata={"CreationDate": None})
fig.savefig(FIG / "summary_margins.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 3. stations
st = []
for t in (5, 3):
    for n in (1, 2, 3):
        j = res(f"eval_st{n}_t{t}_d100")
        r = j["results"]
        p = [v["mean_reward"] for k, v in r.items() if k.startswith("ppo") and not k.endswith("_sampled")]
        st.append({"team": t, "stations": n, "best_rule": j["best_rule"], "rule": round(r[j["best_rule"]]["mean_reward"], 4),
                   "ppo_min": round(min(p), 4), "ppo_max": round(max(p), 4), "oracle": round(r["oracle"]["mean_reward"], 4)})
numbers["stations_d100"] = st
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
for ax, t in zip(axes, (5, 3)):
    rows = [r for r in st if r["team"] == t]
    x = [r["stations"] for r in rows]
    ax.plot(x, [r["oracle"] for r in rows], color=ORANGE, lw=1.5, marker="o", ms=4, label="Hindsight oracle")
    ax.plot(x, [r["ppo_max"] for r in rows], color=BLUE, lw=2, marker="o", ms=4, label="PPO with teammate input")
    ax.plot(x, [r["rule"] for r in rows], color=GREY, lw=2, marker="o", ms=4, label="Best tuned rule")
    ax.axhline(0.75, color=GRID, lw=1)
    ax.text(3, 0.752, "always onboard", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Fixed stations")
    ax.set_title(f"Swarm of {t}, 100 ms deadline", fontsize=9, color=INK)
axes[0].set_ylabel("Mean reward per tick")
axes[0].set_ylim(0.73, 0.97)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7.5, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "stations.pdf", metadata={"CreationDate": None})
fig.savefig(FIG / "stations.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 4. latency model
import yaml  # noqa: E402
from offload.link import LinkModel  # noqa: E402

cfg = yaml.safe_load(open(PROJ / "config" / "default.yaml"))
lm = LinkModel(cfg["link"], cfg["edge"])
rng = np.random.default_rng(0)
qs = np.linspace(0.3, 1.0, 29)
med, miss = [], []
for q in qs:
    x = np.array([lm.offload_latency(q, rng) for _ in range(4000)], dtype=float)
    med.append(float(np.median(x[np.isfinite(x)])))
    miss.append(float(np.mean(~np.isfinite(x) | (x > 100))))
numbers["latency_model"] = {"q": [round(q, 3) for q in qs], "median_ms": [round(m, 1) for m in med],
                            "miss_100": [round(m, 3) for m in miss]}
fig, ax = plt.subplots(figsize=(6.3, 2.4))
ax.plot(qs, med, color=BLUE, lw=2, label="Offload, median")
ax.axhline(35, color=GREY, lw=2, label="Onboard, mean")
ax.axhline(100, color=INK, lw=0.8)
ax.text(0.31, 102, "100 ms deadline", fontsize=7.5, color=INK2, va="bottom")
ax.set_xlabel("Link quality q (hidden from the policy)")
ax.set_ylabel("Latency (ms)")
ax.set_ylim(0, 260)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "latency_model.pdf", metadata={"CreationDate": None})
fig.savefig(FIG / "latency_model.png", dpi=200)
plt.close(fig)

json.dump(numbers, open(OUT / "numbers.json", "w"), indent=1)
print(json.dumps(numbers["summary"], indent=1))
print(json.dumps(numbers["flight"]))
print(json.dumps(numbers["stations_d100"]))
